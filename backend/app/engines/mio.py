"""Indic-Mio family: a small language model writes speech tokens, MioCodec turns them into audio.

Indic-Mio (SPRINGLab, Apache-2.0) is a 0.6B Qwen3 model fine-tuned from MioTTS. It
reads 22 Indian languages and English. Two things come from different places:

- The voice comes from MioCodec's "global embedding" of a short sample clip. The
  codec needs only the audio, not a transcript, so a sample in any language works.
- The mood comes from a tag at the end of the sentence, such as <happy>. Moods
  without a tag (whisper in Bangla or Hindi, for example) fall back to the effect.

The codec source is vendored in backend/vendor/miocodec (see VENDORED.md there).
"""

from __future__ import annotations

import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

from .. import audio_utils
from ..config import MODELS_DIR
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

CODEC_REPO = "Aratako/MioCodec-25Hz-44.1kHz-v2"
CODEC_DIR = "Aratako__MioCodec-25Hz-44.1kHz-v2"
VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor"
SPEECH_OFFSET = 151669      # token id of <|s_0|>
SPEECH_CODES = 12800        # MioCodec vocabulary
TOKENS_PER_SECOND = 25
MAX_REF_SECONDS = 20.0
MAX_CHUNK_CHARS = 220       # about 15 s of speech; longer text is split at clause marks
# Plausible speaking rates, in letters (including vowel signs) per second. Outside them a take
# is treated as a failure: the model kept talking, or stopped early.
MIN_LETTERS_PER_S = 6.0
TYPICAL_LETTERS_PER_S = 9.5
MAX_LETTERS_PER_S = 30.0
MAX_TAKES = 3
TEMPERATURE = 0.5           # lower than MioTTS's 0.8: clearer Bangla in tests on this Mac
ENGINE_REV = 3              # bump when output changes, so cached sentences are made again
CLAUSE_RE = re.compile(r"(?<=[,;:.!?।॥])\s+")

# Tags the model was trained with (model card): Indian languages and English differ.
INDIC_TAGS = {"happy": "happy", "excited": "happy", "sad": "sad", "angry": "angry", "shout": "angry",
              "fear": "fear", "surprise": "surprise"}
ENGLISH_TAGS = {"happy": "happy", "excited": "happy", "sad": "sad", "angry": "angry", "shout": "angry",
                "whisper": "whisper"}


def emotion_tag(emotion: str, lang: str) -> str | None:
    """The model's own tag for a mood in a language, or None when it has none."""
    return (ENGLISH_TAGS if lang == "en" else INDIC_TAGS).get(emotion)


def _check_codec_config(path: Path) -> None:
    """The codec config names Python classes to build. Allow only MioCodec's own classes."""
    for name in re.findall(r"class_path:\s*([\w.]+)", path.read_text(encoding="utf-8")):
        if not name.startswith("miocodec."):
            raise EngineError(f"Unexpected class in the codec config: {name}.")


def _split(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    chunks, cur = [], ""
    for clause in CLAUSE_RE.split(text):
        if cur and len(cur) + len(clause) > MAX_CHUNK_CHARS:
            chunks.append(cur.strip())
            cur = ""
        cur += clause + " "
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


class MioEngine(TTSEngine):
    family = "mio"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.lm = None
        self.tokenizer = None
        self.codec = None
        self._speakers: dict[tuple[str, float], object] = {}

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=True, emotion_mode="tags",
                            sample_rate=44100, native_speed=False, reads_transcript=False)

    def emotion_tag(self, emotion: str, lang: str) -> str | None:
        return emotion_tag(emotion, lang)

    def unknown_chars(self, text: str) -> set[str]:
        return set()  # byte-level tokenizer: every character can be read

    # -- loading -------------------------------------------------------------
    def load(self, device: str) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise EngineError("Indic-Mio needs the 'engines' extra: uv sync --extra engines") from exc
        codec_dir = MODELS_DIR / CODEC_DIR
        if not (codec_dir / "model.safetensors").exists():
            from huggingface_hub import snapshot_download

            snapshot_download(CODEC_REPO, local_dir=str(codec_dir), allow_patterns=["config.yaml", "model.safetensors"])
        _check_codec_config(codec_dir / "config.yaml")
        if str(VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_DIR))
        try:
            from miocodec import MioCodecModel
        except ImportError as exc:
            raise EngineError(f"MioCodec could not be loaded ({exc}). Run: uv sync --extra engines") from exc

        self.device = device
        # float16, not bfloat16: on this Mac bfloat16 (fewer precision bits) turned some
        # sentences into babble, while float16 was as clear as float32 at half the memory.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model.path))
        self.lm = AutoModelForCausalLM.from_pretrained(str(self.model.path), dtype=dtype).to(device).eval()
        # Building the codec fetches WavLM base+ through torchaudio once (about 360 MB, cached).
        self.codec = MioCodecModel.from_pretrained(
            config_path=str(codec_dir / "config.yaml"), weights_path=str(codec_dir / "model.safetensors"),
        ).eval().to(device)
        self.sample_rate = int(self.codec.config.sample_rate)

    def unload(self) -> None:
        self.lm = None
        self.tokenizer = None
        self.codec = None
        self._speakers = {}

    # -- synthesis -----------------------------------------------------------
    def _speaker(self, path: Path):
        """Global embedding of a voice sample (cached per file version)."""
        import torch

        key = (str(path), path.stat().st_mtime)
        if key not in self._speakers:
            x = audio_utils.decode(path, self.sample_rate)
            x = audio_utils.trim_silence(x, self.sample_rate)[: int(MAX_REF_SECONDS * self.sample_rate)]
            wave = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
            with torch.inference_mode():
                self._speakers[key] = self.codec.encode(wave, return_content=False, return_global=True).global_embedding
        return self._speakers[key]

    def _tokens(self, prompt_text: str, letters: int, seed: int) -> list[int]:
        """Speech tokens for one chunk. A take that is far too long (the model kept talking)
        or far too short is generated again with another seed, up to MAX_TAKES times."""
        import torch

        messages = [{"role": "user", "content": prompt_text}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        # Speech runs at about 5 (drawn-out moods) to 14 letters per second; the codec at 25 tokens
        # per second. A take that stops early at a normal pace cannot be told apart by length.
        lo = int(TOKENS_PER_SECOND * letters / MAX_LETTERS_PER_S)
        hi = int(TOKENS_PER_SECOND * letters / MIN_LETTERS_PER_S) + 40  # 1.6 s spare for drawn-out moods
        expected = TOKENS_PER_SECOND * letters / TYPICAL_LETTERS_PER_S
        best: list[int] = []
        for take in range(MAX_TAKES):
            torch.manual_seed(seed + take)
            with torch.inference_mode():
                out = self.lm.generate(**inputs, max_new_tokens=hi + 1, do_sample=True, temperature=TEMPERATURE, top_p=1.0,
                                       pad_token_id=self.tokenizer.eos_token_id)
            generated = out[0][inputs["input_ids"].shape[1]:].tolist()
            codes = [t - SPEECH_OFFSET for t in generated if SPEECH_OFFSET <= t < SPEECH_OFFSET + SPEECH_CODES]
            if not best or abs(len(codes) - expected) < abs(len(best) - expected):
                best = codes
            if lo <= len(codes) <= hi:
                break
        return best[:hi]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.lm is None or self.codec is None:
            raise EngineError("Model is not loaded.")
        if req.voice is None:
            raise EngineError("This engine clones a voice. Pick a voice profile with at least one sample.")
        import torch

        speaker = self._speaker(req.voice.path)
        tag = emotion_tag(req.emotion, req.lang)
        text = unicodedata.normalize("NFC", " ".join(req.text.split()))
        seed = int(hashlib.sha256(f"{text}|{tag}".encode()).hexdigest()[:8], 16)
        waves = []
        for chunk in _split(text):
            prompt = f"{chunk} <{tag}>" if tag else chunk
            letters = sum(1 for ch in chunk if ch.isalnum() or unicodedata.category(ch).startswith("M"))
            codes = self._tokens(prompt, max(letters, 4), seed)
            if not codes:
                raise EngineError("Indic-Mio produced no speech for this sentence. Try rewording it.")
            with torch.inference_mode():
                wave = self.codec.decode(global_embedding=speaker,
                                         content_token_indices=torch.tensor(codes, dtype=torch.long, device=self.device))
            waves.append(wave.float().cpu().numpy().reshape(-1))
        audio = audio_utils.concat([(w, 0.08) for w in waves], self.sample_rate)
        return SynthResult(audio=audio, sample_rate=self.sample_rate, emotion_applied=tag is not None)
