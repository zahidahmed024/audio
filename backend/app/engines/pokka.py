"""Pokka (Ben Gubler, Apache-2.0): a small, very fast voice-cloning model for Bangla, Hindi and English.

It needs only a few seconds of the sample, not its transcript. It has no mood tags; it copies the
tone and pace of the sample.

The model runs in the package's own Rust runtime: on the GPU (Metal) on a Mac, else on the processor.
Only the 25-language model works here, because Pokka Mini has no Bangla.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from .. import audio_utils
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

SR = 24000
FOLDER = "pokka-q8"
MODEL_FILES = [f"{FOLDER}/*", "README.md", "LICENSE"]
SAMPLE_SECONDS = 5.0    # the model was trained on voice prompts of this length
MAX_VOICES = 8
MAX_TAKES = 3


class PokkaEngine(TTSEngine):
    family = "pokka"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.net = None
        self._voices: dict[tuple[str, float], np.ndarray] = {}

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=True, emotion_mode="ref_audio", sample_rate=SR,
                            reads_transcript=False)

    def load(self, device: str) -> None:
        try:
            from pokka import PokkaTTS
        except ImportError as exc:
            raise EngineError("Pokka needs Python 3.12 and the 'engines' extra: uv sync --extra engines") from exc
        folder = self.model.path / FOLDER
        # The package would look for a missing folder on Hugging Face; the Models page controls downloads.
        if not (folder / "config.json").is_file():
            raise EngineError("Pokka's files are missing. Install it again on the Models page.")
        self.net = PokkaTTS.from_pretrained(folder, backend="metal" if device == "mps" else "cpu")
        self.device = device if device == "mps" else "cpu"

    def unload(self) -> None:
        super().unload()
        self._voices = {}

    def _voice(self, path: Path) -> np.ndarray:
        key = (str(path), path.stat().st_mtime)
        if key not in self._voices:
            if len(self._voices) >= MAX_VOICES:
                self._voices.pop(next(iter(self._voices)))
            wav = audio_utils.trim_silence(audio_utils.decode(path, SR), SR)
            self._voices[key] = self.net.encode_voice(np.ascontiguousarray(wav, dtype=np.float32),
                                                      max_seconds=SAMPLE_SECONDS, sample_rate=SR)
        return self._voices[key]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.net is None:
            raise EngineError("Model is not loaded.")
        if req.voice is None:
            raise EngineError("This engine clones a voice. Pick a voice profile with at least one sample.")
        if not re.search(r"\w", req.text):
            raise EngineError("Pokka cannot read any character of this text.")
        voice = self._voice(Path(req.voice.path))
        seed = int(hashlib.sha256(req.text.encode()).hexdigest()[:7], 16)
        for take in range(MAX_TAKES):
            wave, info = self.net.generate(req.text, req.lang, voice=voice, seed=seed + take)
            # hit_cap: the model kept talking until its length limit.
            if not any(c.get("hit_cap") for c in info.get("chunks") or []):
                break
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        if not wave.size:
            raise EngineError("Pokka produced no speech for this sentence. Try rewording it.")
        return SynthResult(audio=wave, sample_rate=SR, emotion_applied=req.voice.emotion == req.emotion)
