"""Chatterbox (Resemble AI, MIT): expressive voice cloning. Two models share this engine:

- Chatterbox Multilingual V3 reads English and Hindi.
- BanglaBox (EMTIAZZ, MIT) reads Bangla. It is a LoRA fine-tune of the first, English Chatterbox.

A 0.5B Llama model writes speech tokens from the text, and a flow decoder (S3Gen) turns them into
audio in the voice of the sample. The sample's transcript is not needed.

Moods: the model copies the mood of the sample and has one dial, "exaggeration", for how
intensely it speaks. The app sets the dial from the mood tag.

Every result carries Resemble's inaudible Perth watermark, which marks the audio as generated.

The model code is vendored in backend/vendor/chatterbox (see VENDORED.md there).
"""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

from .. import audio_utils
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine
from .mio import _split

SR = 24000
VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor"
T3_FILE = "t3_mtl23ls_v3.safetensors"
DECODER_FILE = "s3gen_v3.safetensors"
ENCODER_FILE = "ve.safetensors"
VOCAB_FILE = "grapheme_mtl_merged_expanded_v1.json"
MODEL_FILES = [T3_FILE, DECODER_FILE, ENCODER_FILE, VOCAB_FILE, "README.md"]
MULTILINGUAL = {"t3": T3_FILE, "decoder": DECODER_FILE, "encoder": ENCODER_FILE, "vocab": VOCAB_FILE}

# BanglaBox: the base model and the LoRA adapter arrive separately and are merged after the download.
BANGLA_BASE = "pretrained_models/t3_cfg.safetensors"
BANGLA_ADAPTER = "checkpoint/adapter/adapter_model.safetensors"
BANGLA_ADAPTER_CONFIG = "checkpoint/adapter/adapter_config.json"
BANGLA_MERGED = "t3_banglabox.safetensors"
BANGLA = {"t3": BANGLA_MERGED, "decoder": "pretrained_models/s3gen.safetensors",
          "encoder": "pretrained_models/ve.safetensors", "vocab": "pretrained_models/tokenizer.json"}
BANGLA_FILES = [BANGLA_BASE, BANGLA_ADAPTER, BANGLA_ADAPTER_CONFIG, BANGLA["decoder"], BANGLA["encoder"],
                BANGLA["vocab"], "README.md"]

TOKENS_PER_SECOND = 25
MAX_VOICES = 8
MAX_TAKES = 3
# Resemble suggests 0 when the sample is in another language, to pass on less of its accent. With Bangla
# samples on this Mac, 0.5 was read back by Whisper at least as well in English and Hindi.
GUIDANCE = 0.5
MIN_LETTERS_PER_S = 5.0     # slower than this, the model kept talking after the text
MAX_LETTERS_PER_S = 30.0    # faster than this, it stopped early
EXAGGERATION = {"neutral": 0.5, "narration": 0.5, "happy": 0.65, "sad": 0.4, "angry": 0.8, "fear": 0.65,
                "surprise": 0.75, "whisper": 0.35, "shout": 0.9, "excited": 0.8}

PUNCTUATION = [("...", ", "), ("…", ", "), (":", ","), (" - ", ", "), (";", ", "), ("—", "-"), ("–", "-"),
               ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'"), ("॥", "।")]
SENTENCE_ENDS = tuple(".!?-,।")
# Sampling: (temperature, repetition penalty). BanglaBox's authors fixed theirs with a listening benchmark.
SAMPLING = {"multilingual": (0.8, 1.2), "bangla": (0.5, 1.5)}
# BanglaBox's vocabulary has these letters as one character; NFC text splits them in two.
NUKTA_LETTERS = [("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df")]


def clean_text(text: str) -> str:
    """The punctuation clean-up the model expects, as in the official package."""
    for old, new in PUNCTUATION:
        text = text.replace(old, new)
    text = " ".join(text.split()).replace(" ,", ",")
    return text if text.endswith(SENTENCE_ENDS) else text + "."


def _normal(text: str) -> str:
    return unicodedata.normalize("NFKD", text.lower())


def clean_bangla(text: str) -> str:
    """The text form BanglaBox was trained on: whole letters, no commas, and a full stop after the danda."""
    text = unicodedata.normalize("NFC", text).replace(",", "")
    for split, whole in NUKTA_LETTERS:
        text = text.replace(split, whole)
    text = clean_text(text)
    return text + "." if text.endswith("।") else text


def merge_bangla(folder: Path) -> None:
    """Merge BanglaBox's LoRA adapter into its base model and save it in half precision.

    The base (2.1 GB) and the adapter are deleted afterwards; the merged file is 1.1 GB.
    """
    merged = folder / BANGLA_MERGED
    base_file, adapter_file = folder / BANGLA_BASE, folder / BANGLA_ADAPTER
    if merged.exists() and not base_file.exists():
        return
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = json.loads((folder / BANGLA_ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if config.get("use_dora") or config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("BanglaBox's adapter is of a kind this version of the app cannot merge.")
    scale = config["lora_alpha"] / config["r"]
    out, used = {}, set()
    with safe_open(str(base_file), "pt") as base, safe_open(str(adapter_file), "pt") as adapter:
        names = {k.removeprefix("base_model.model."): k for k in adapter.keys()}
        for key in base.keys():
            down, up = (f"{key.removesuffix('.weight')}.lora_{side}.weight" for side in "AB")
            if key in names:                      # replaced whole: the text embedding and head, with Bangla letters
                weight = adapter.get_tensor(names[key])
                used.add(key)
            else:
                weight = base.get_tensor(key).float()
                if down in names and up in names:
                    weight += scale * (adapter.get_tensor(names[up]).float() @ adapter.get_tensor(names[down]).float())
                    used |= {down, up}
            out[key] = weight.to(torch.float16).contiguous()
    if not used or used != set(names):
        raise ValueError("BanglaBox's adapter does not fit its base model.")
    part = merged.with_suffix(".incomplete")
    save_file(out, str(part))
    part.replace(merged)
    base_file.unlink()
    adapter_file.unlink()


class ChatterboxEngine(TTSEngine):
    family = "chatterbox"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.t3 = None
        self.decoder = None
        self.encoder = None
        self.tokenizer = None
        self.watermark = None
        self._voices: dict[tuple[str, float], tuple] = {}

    @property
    def bangla(self) -> bool:
        return self.model.config.get("variant") == "bangla"

    @property
    def files(self) -> dict[str, str]:
        return BANGLA if self.bangla else MULTILINGUAL

    def _prepare(self, text: str) -> str:
        return clean_bangla(text) if self.bangla else _normal(clean_text(text))

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=True, emotion_mode="ref_audio", sample_rate=SR,
                            reads_transcript=False)

    def unknown_chars(self, text: str) -> set[str]:
        path = self.model.path / self.files["vocab"]
        if not path.exists():
            return set()
        vocab = json.loads(path.read_text(encoding="utf-8"))["model"]["vocab"]
        if self.bangla:
            return {ch for ch in clean_bangla(text) if ch != " " and ch not in vocab}
        return {ch for ch in clean_text(text) if ch != " " and any(c not in vocab for c in _normal(ch))}

    # -- loading -------------------------------------------------------------
    def load(self, device: str) -> None:
        if str(VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_DIR))
        try:
            import torch
            from perth.perth_net.perth_net_implicit.perth_watermarker import PerthImplicitWatermarker
            from safetensors.torch import load_file
            from tokenizers import Tokenizer

            from chatterbox.s3gen import S3Gen
            from chatterbox.t3 import T3, T3Config
            from chatterbox.voice_encoder import VoiceEncoder
        except ImportError as exc:
            raise EngineError(f"Chatterbox could not be loaded ({exc}). Run: uv sync --extra engines") from exc

        def build(make, file: str, dtype, may_miss=()):
            # Cast before filling, so the full-precision language model never sits in memory.
            net = make().to(dtype=dtype)
            result = net.load_state_dict(load_file(str(self.model.path / file)), strict=False)
            missing = set(result.missing_keys) - set(may_miss)
            if missing or result.unexpected_keys:
                raise EngineError(f"{file} does not fit this version of the app. Install the model again.")
            return net.to(device).eval()

        self.device = device
        # The language model runs in half precision on the GPU, which saves 1 GB. The decoder stays in float32.
        self.tokenizer = Tokenizer.from_file(str(self.model.path / self.files["vocab"]))
        config = T3Config(self.tokenizer.get_vocab_size()) if self.bangla else T3Config.multilingual()
        self.t3 = build(lambda: T3(config), self.files["t3"],
                        torch.float32 if device == "cpu" else torch.float16)
        self.decoder = build(S3Gen, self.files["decoder"], torch.float32, S3Gen.ignore_state_dict_missing)
        self.encoder = build(VoiceEncoder, self.files["encoder"], torch.float32)
        self.watermark = PerthImplicitWatermarker()

    def unload(self) -> None:
        super().unload()
        self._voices = {}

    # -- synthesis -----------------------------------------------------------
    def _voice(self, path: Path):
        """(speaker embedding, prompt tokens, decoder reference) of a sample, cached per file version."""
        import torch

        key = (str(path), path.stat().st_mtime)
        if key not in self._voices:
            if len(self._voices) >= MAX_VOICES:
                self._voices.pop(next(iter(self._voices)))
            wav = audio_utils.trim_silence(audio_utils.decode(path, SR), SR)
            wav16 = audio_utils.resample(wav, SR, 16000)
            wav = np.ascontiguousarray(wav[: 10 * SR], dtype=np.float32)
            with torch.inference_mode():
                reference = self.decoder.embed_ref(wav, SR, device=self.device)
                tokens, _ = self.decoder.tokenizer([np.ascontiguousarray(wav16[: 6 * 16000], dtype=np.float32)],
                                                   max_len=self.t3.hp.speech_cond_prompt_len)
                speaker = torch.from_numpy(self.encoder.embeds_from_wavs([wav16], sample_rate=16000))
            self._voices[key] = (speaker.mean(axis=0, keepdim=True), torch.atleast_2d(tokens), reference)
        return self._voices[key]

    def _tokens(self, text: str, cond, seed: int):
        """Speech tokens for one piece of text. A take that ran on or stopped early is made again."""
        import torch

        hp = self.t3.hp
        letters = max(sum(1 for ch in text if ch.isalnum() or unicodedata.category(ch).startswith("M")), 4)
        lo = int(TOKENS_PER_SECOND * letters / MAX_LETTERS_PER_S)
        hi = int(TOKENS_PER_SECOND * letters / MIN_LETTERS_PER_S) + 50
        ids = [hp.start_text_token, *self.tokenizer.encode(text.replace(" ", "[SPACE]")).ids, hp.stop_text_token]
        ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        temperature, penalty = SAMPLING["bangla" if self.bangla else "multilingual"]
        best = None
        for take in range(MAX_TAKES):
            torch.manual_seed(seed + take)
            tokens, stopped = self.t3.inference(t3_cond=cond, text_tokens=ids, max_new_tokens=hi, cfg_weight=GUIDANCE,
                                                temperature=temperature, repetition_penalty=penalty)
            tokens = tokens[tokens < hp.start_speech_token]
            if stopped and len(tokens) >= lo:
                return tokens
            if best is None or len(tokens) < len(best) and len(tokens) >= lo:
                best = tokens
        return best

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.t3 is None or self.decoder is None:
            raise EngineError("Model is not loaded.")
        if req.voice is None:
            raise EngineError("This engine clones a voice. Pick a voice profile with at least one sample.")
        if not any(ch.isalnum() for ch in req.text):
            raise EngineError("Chatterbox cannot read any character of this text.")
        import torch
        from chatterbox.t3 import T3Cond

        speaker, prompt, reference = self._voice(req.voice.path)
        dtype = self.t3.speech_head.weight.dtype
        exaggeration = EXAGGERATION.get(req.emotion, 0.5)
        cond = T3Cond(speaker_emb=speaker.to(self.device, dtype), cond_prompt_speech_tokens=prompt.to(self.device),
                      emotion_adv=torch.full((1, 1, 1), exaggeration, device=self.device, dtype=dtype))
        seed = int(hashlib.sha256(f"{req.text}|{req.emotion}".encode()).hexdigest()[:8], 16)
        waves = []
        for piece in _split(" ".join(req.text.split())):
            tokens = self._tokens(f"[{req.lang}]" + self._prepare(piece), cond, seed)
            if len(tokens) < 3:
                raise EngineError("Chatterbox produced no speech for this sentence. Try rewording it.")
            with torch.inference_mode():
                wave, _ = self.decoder.inference(speech_tokens=tokens, ref_dict=dict(reference))
            # The last token is made just before the stop and sounds like a short noise.
            wave = wave.squeeze(0).float().cpu().numpy()[: (len(tokens) - 1) * SR // TOKENS_PER_SECOND]
            waves.append(self.watermark.apply_watermark(wave, sample_rate=SR).astype(np.float32))
        audio = audio_utils.concat([(w, 0.08) for w in waves], SR)
        return SynthResult(audio=audio, sample_rate=SR, emotion_applied=req.voice.emotion == req.emotion)
