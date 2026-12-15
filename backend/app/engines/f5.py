"""F5-TTS family: zero-shot voice cloning from a short reference clip.

Covers the original F5-TTS checkpoints (English/Chinese), IndicF5 (Bangla, Hindi
and 9 more Indian languages) and community fine-tunes such as F5-Hindi. The
architecture size is read from the checkpoint, so any F5 DiT checkpoint with a
vocab.txt can be used.

The model copies the speaking style of the reference clip. That is how emotion
works here: a whisper sample gives whispered speech, an angry sample gives angry
speech.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np

from .. import audio_utils
from ..config import MODELS_DIR
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

SR = 24000
HOP = 256
MAX_TOTAL_SECONDS = 28.0
BLOCK_RE = re.compile(r"(?:^|\.)transformer\.transformer_blocks\.(\d+)\.")
TEXT_BLOCK_RE = re.compile(r"^transformer\.text_embed\.text_blocks\.(\d+)\.")
CLAUSE_RE = re.compile(r"(?<=[,;:.!?।॥])\s+")


VIRAMA = {"\u094d", "\u09cd"}  # Devanagari and Bengali virama join consonants into one syllable
LATIN_VOWELS = re.compile(r"[aeiouy]+", re.I)


def _units(text: str) -> float:
    """Approximate syllable count, comparable across Latin, Devanagari and Bengali scripts.

    Speaking rate in syllables per second is similar across languages, while
    letters or UTF-8 bytes per second are not. That lets an English reference
    clip set the pace for Bangla text and the other way round.
    """
    units = 0.0
    for word in text.split():
        latin = "".join(ch for ch in word if ch.isascii() and ch.isalpha())
        if latin:
            groups = len(LATIN_VOWELS.findall(latin))
            if groups > 1 and latin.lower().endswith("e") and not latin.lower().endswith(("le", "ee")):
                groups -= 1  # silent final e
            units += max(1, groups)
        units += _indic_units(word)
        units += 2.5 * sum(1 for ch in word if unicodedata.category(ch) == "Nd")
    return units


def _indic_units(word: str) -> float:
    """Count aksharas: a consonant joined by a virama adds nothing; a bare word-final
    consonant (its vowel is usually dropped in speech) counts half."""
    chars = [ch for ch in word if not ch.isascii() and unicodedata.category(ch) in ("Lo", "Mn", "Mc")]
    units = 0.0
    for i, ch in enumerate(chars):
        if unicodedata.category(ch) != "Lo":
            continue
        nxt = chars[i + 1] if i + 1 < len(chars) else None
        if nxt in VIRAMA:
            continue
        last_letter = all(unicodedata.category(c) != "Lo" for c in chars[i + 1:])
        has_vowel_sign = nxt is not None and unicodedata.category(nxt) in ("Mn", "Mc") and nxt not in VIRAMA
        units += 0.5 if (last_letter and not has_vowel_sign and i > 0) else 1.0
    return units


_VOCAB_CACHE: dict[str, set[str]] = {}


def vocab_chars(model: ModelInfo) -> set[str] | None:
    """Characters the model can read, from its vocab.txt (cached)."""
    rel = model.config.get("vocab")
    path = model.path / rel if rel else next(iter(sorted(model.path.rglob("vocab.txt"))), None)
    if path is None or not path.exists():
        return None
    key = str(path)
    if key not in _VOCAB_CACHE:
        _VOCAB_CACHE[key] = {line.rstrip("\n") for line in path.open(encoding="utf-8")}
    return _VOCAB_CACHE[key]


def _load_raw_state(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    import torch

    # weights_only=True refuses arbitrary pickled objects.
    return torch.load(str(path), map_location="cpu", weights_only=True)


def normalize_state_dict(raw: dict, use_ema: bool = True) -> dict:
    """Return DiT weights keyed as 'transformer.*', whatever wrapper the checkpoint used.

    Training checkpoints hold both EMA and raw weights. EMA is the usual choice;
    some models (SPRING_F5) are meant to use the raw weights instead.
    """
    order = ("ema_model_state_dict", "model_state_dict", "state_dict")
    if not use_ema:
        order = ("model_state_dict", "state_dict", "ema_model_state_dict")
    for key in order:
        if key in raw and isinstance(raw[key], dict):
            raw = raw[key]
            break
    groups: dict[str, dict] = {}
    for k, v in raw.items():
        if not hasattr(v, "shape"):
            continue
        i = k.find("transformer.")
        if i < 0 or (i > 0 and k[i - 1] != "."):
            continue
        groups.setdefault(k[:i], {})[k[i:]] = v
    if not groups:
        raise EngineError("No F5 transformer weights found in the checkpoint.")
    preferred = [p for p in groups if ("ema" in p) == use_ema]
    pool = preferred or list(groups)
    prefix = max(pool, key=lambda p: len(groups[p]))
    return groups[prefix]


def slim_checkpoint(model_dir: Path, ckpt_rel: str, use_ema: bool = True, delete_source: bool = True) -> str:
    """Convert a pickle training checkpoint to a weights-only safetensors file.

    Training checkpoints also hold optimizer state, often 4x the model size. The
    file is memory-mapped, so it is never fully loaded into RAM. Returns the new
    path relative to model_dir.
    """
    src = model_dir / ckpt_rel
    if src.suffix == ".safetensors":
        return ckpt_rel
    import torch
    from safetensors.torch import save_file

    raw = torch.load(str(src), map_location="cpu", weights_only=True, mmap=True)
    sd = {k: v.detach().clone().contiguous() for k, v in normalize_state_dict(raw, use_ema).items()}
    del raw
    dst = src.with_name(src.stem + ".weights.safetensors")
    save_file(sd, str(dst))
    del sd
    if delete_source:
        src.unlink()
    return str(dst.relative_to(model_dir))


def infer_arch(sd: dict, v1: bool) -> dict:
    """Read DiT hyper-parameters from weight shapes."""
    try:
        depth = 1 + max(int(m.group(1)) for k in sd if (m := BLOCK_RE.search(k)))
        dim = sd["transformer.proj_out.weight"].shape[1]
        text_dim = sd["transformer.text_embed.text_embed.weight"].shape[1]
        heads = sd["transformer.transformer_blocks.0.attn.to_q.weight"].shape[0] // 64
        ff_key = next(k for k in sd if k.startswith("transformer.transformer_blocks.0.ff.") and k.endswith("weight"))
        ff_mult = sd[ff_key].shape[0] // dim
    except (KeyError, StopIteration, ValueError) as exc:
        raise EngineError(f"Checkpoint does not look like an F5 DiT model ({exc}).") from exc
    conv_ids = {int(m.group(1)) for k in sd if (m := TEXT_BLOCK_RE.match(k))}
    return dict(
        dim=dim, depth=depth, heads=heads, ff_mult=ff_mult, text_dim=text_dim,
        conv_layers=(max(conv_ids) + 1) if conv_ids else 0,
        long_skip_connection="transformer.long_skip_connection.weight" in sd,
        qk_norm="rms_norm" if any(".attn.q_norm." in k for k in sd) else None,
        text_mask_padding=v1,
        pe_attn_head=None if v1 else 1,
    )


class F5Engine(TTSEngine):
    family = "f5"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.cfm = None
        self.vocoder = None

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=True, emotion_mode="ref_audio",
                            sample_rate=SR, native_speed=True)

    def unknown_chars(self, text: str) -> set[str]:
        vocab = vocab_chars(self.model)
        if not vocab:
            return set()
        return {ch for ch in text if ch not in vocab and (ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc"))
                and ch.lower() not in vocab}

    def _file(self, key: str, patterns: list[str]) -> Path:
        rel = self.model.config.get(key)
        if rel:
            p = self.model.path / rel
            if p.exists():
                return p
        for pattern in patterns:
            found = sorted(self.model.path.rglob(pattern))
            if found:
                return found[-1]
        raise EngineError(f"Missing {key} file in {self.model.path}.")

    def load(self, device: str) -> None:
        try:
            import torch
            from f5_tts.infer.utils_infer import load_vocoder
            from f5_tts.model import CFM, DiT
            from f5_tts.model.utils import get_tokenizer
        except ImportError as exc:
            raise EngineError("F5 engine needs the 'engines' extra: uv sync --extra engines") from exc

        ckpt = self._file("ckpt", ["*.safetensors", "model_*.pt", "*.pt"])
        vocab = self._file("vocab", ["vocab.txt"])
        sd = normalize_state_dict(_load_raw_state(ckpt), use_ema=bool(self.model.config.get("use_ema", True)))
        arch = infer_arch(sd, v1=bool(self.model.config.get("v1", False)))
        vocab_map, vocab_size = get_tokenizer(str(vocab), "custom")
        rows = sd["transformer.text_embed.text_embed.weight"].shape[0]
        if rows != vocab_size + 1:
            raise EngineError(f"vocab.txt has {vocab_size} entries but the model expects {rows - 1}.")
        cfm = CFM(
            transformer=DiT(**arch, text_num_embeds=vocab_size, mel_dim=100),
            mel_spec_kwargs=dict(n_fft=1024, hop_length=HOP, win_length=1024, n_mel_channels=100,
                                 target_sample_rate=SR, mel_spec_type="vocos"),
            odeint_kwargs=dict(method="euler"),
            vocab_char_map=vocab_map,
        )
        missing, unexpected = cfm.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("mel_spec.")]
        if missing or unexpected:
            raise EngineError(f"Checkpoint mismatch: missing {missing[:3]}, unexpected {unexpected[:3]}.")
        del sd
        self.cfm = cfm.to(device=device, dtype=torch.float32).eval()
        voc_dir = MODELS_DIR / "charactr__vocos-mel-24khz"
        self.vocoder = load_vocoder("vocos", is_local=voc_dir.exists(), local_path=str(voc_dir), device=device)
        self.device = device
        self.arch = arch

    def _chunks(self, text: str, max_units: int) -> list[str]:
        if _units(text) <= max_units:
            return [text]
        chunks, cur = [], ""
        for clause in CLAUSE_RE.split(text):
            if cur and _units(cur) + _units(clause) > max_units:
                chunks.append(cur.strip())
                cur = ""
            cur += clause + " "
        if cur.strip():
            chunks.append(cur.strip())
        return chunks

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.cfm is None:
            raise EngineError("Model is not loaded.")
        if req.voice is None:
            raise EngineError("This engine clones a voice. Pick a voice profile with at least one sample.")
        import torch
        from f5_tts.infer.utils_infer import infer_batch_process

        ref, _ = audio_utils.read_wav(req.voice.path)
        if _ != SR:
            ref = audio_utils.resample(ref, _, SR)
        ref = audio_utils.trim_silence(ref, SR)
        speech_sec = len(ref) / SR
        # Trailing silence keeps the first generated syllable out of the reference region.
        ref = np.concatenate([ref, np.zeros(int(0.35 * SR), dtype=np.float32)])
        ref_sec = len(ref) / SR
        ref_text = " ".join(req.voice.transcript.split())
        if not ref_text:
            raise EngineError("The voice sample has no transcript.")
        ref_text += " "
        rate = min(8.0, max(2.5, _units(ref_text) / max(speech_sec, 0.5)))  # syllables per second
        speed = max(0.5, min(2.0, req.speed))
        max_units = max(8, int((MAX_TOTAL_SECONDS - ref_sec) * rate * speed * 0.9))
        ref_tensor = torch.from_numpy(ref).unsqueeze(0)

        seed = int(hashlib.sha256(req.text.encode()).hexdigest()[:8], 16)
        waves = []
        for chunk in self._chunks(" ".join(req.text.split()), max_units):
            gen_sec = max(0.7, _units(chunk) / rate / speed + 0.2)
            torch.manual_seed(seed)
            wave, _sr, _spec = next(infer_batch_process(
                (ref_tensor, SR), ref_text, [chunk], self.cfm, self.vocoder,
                mel_spec_type="vocos", progress=None, nfe_step=req.quality_steps,
                fix_duration=ref_sec + gen_sec, device=self.device,
            ))
            if wave is not None:
                waves.append(np.asarray(wave, dtype=np.float32))
        audio = audio_utils.concat([(w, 0.08) for w in waves], SR) if waves else np.zeros(0, np.float32)
        return SynthResult(audio=audio, sample_rate=SR, emotion_applied=req.voice.emotion == req.emotion)

    def unload(self) -> None:
        self.cfm = None
        self.vocoder = None
