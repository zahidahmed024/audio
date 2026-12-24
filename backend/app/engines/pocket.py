"""Pocket TTS (Kyutai): a small English model that runs faster than real time on the CPU.

It comes as two downloads that share this engine:

- kyutai/pocket-tts (gated) clones a voice, with its tone and pace, from a sample. It needs only the
  audio, not the transcript.
- kyutai/pocket-tts-without-voice-cloning (open) has ready-made voices only.

Neither has mood tags. The package normally fetches its files from Hugging Face by itself; here its
config is pointed at the model folder, so the Models page stays in control of downloads.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

SR = 24000
FOLDER = "languages/english"
MAX_STATES = 8          # prepared voices kept in memory, about 6 MB each

# Storyteller name -> (voice file, gender). Left out on purpose: "cosette" (Expresso) and "jean"
# (EARS) come from CC BY-NC recordings, and the other languages' voices do not suit English.
# The rest are CC BY 4.0 (VCTK, Alba MacKenna) or CC0 (LibriVox, Kyutai voice donations).
# Alba is a character voice with a low pitch, so it carries no gender label.
VOICES: dict[str, tuple[str, str | None]] = {
    "Alba": ("alba", None), "Marius": ("marius", "male"), "Javert": ("javert", "male"),
    "Anna": ("anna", "female"), "Charles": ("charles", "male"), "Fantine": ("fantine", "female"),
    "Paul": ("paul", "male"), "Vera": ("vera", "female"), "George": ("george", "male"),
    "Eponine": ("eponine", "female"), "Michael": ("michael", "male"), "Azelma": ("azelma", "female"),
    "Jane": ("jane", "female"), "Mary": ("mary", "female"), "Eve": ("eve", "female"),
    "Bill": ("bill_boerst", "male"), "Peter": ("peter_yearsley", "male"), "Stuart": ("stuart_bell", "male"),
    "Caro": ("caro_davy", "female"),
}
SPEAKERS = {"en": list(VOICES)}
MODEL_FILES = [f"{FOLDER}/model.safetensors", f"{FOLDER}/tokenizer.json", "README.md"]
VOICE_FILES = [f"{FOLDER}/embeddings/{voice}.safetensors" for voice, _ in VOICES.values()]


def local_config(packaged: str, folder: Path) -> str:
    """The package's own config text, with every Hugging Face path replaced by the file in `folder`."""
    out = re.sub(r"hf://\S+/([^/\s@]+)@\w+", lambda m: f'"{(folder / m.group(1)).as_posix()}"', packaged)
    if "hf://" in out:
        raise EngineError("This version of the pocket-tts package has a config the app does not know.")
    return out


class PocketEngine(TTSEngine):
    family = "pocket"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.net = None
        self._states: dict[tuple[str, float], object] = {}

    @property
    def clones(self) -> bool:
        return bool(self.model.config.get("cloning"))

    def storytellers(self) -> dict[str, list[dict]]:
        return {} if self.clones else {"en": [{"name": n, "gender": g} for n, (_, g) in VOICES.items()]}

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=self.clones,
                            emotion_mode="ref_audio" if self.clones else "none", sample_rate=SR,
                            reads_transcript=False, speakers=[] if self.clones else list(VOICES))

    def load(self, device: str) -> None:
        try:
            import pocket_tts
            from pocket_tts import TTSModel
        except ImportError as exc:
            raise EngineError("Pocket TTS needs the 'engines' extra: uv sync --extra engines") from exc
        packaged = Path(pocket_tts.__file__).parent / "config" / "english.yaml"
        config = self.model.path / "voicestudio.yaml"
        config.write_text(local_config(packaged.read_text(encoding="utf-8"), self.model.path / FOLDER),
                          encoding="utf-8")
        # CPU on purpose: Kyutai measured no gain from Apple GPUs for a model this small.
        self.net = TTSModel.load_model(config=config)
        self.device = "cpu"

    def _state(self, path: Path):
        key = (str(path), path.stat().st_mtime)
        if key not in self._states:
            if len(self._states) >= MAX_STATES:
                self._states.pop(next(iter(self._states)))
            self._states[key] = self.net.get_state_for_audio_prompt(path, truncate=True)
        return self._states[key]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.net is None:
            raise EngineError("Model is not loaded.")
        import torch

        if not re.search(r"\w", req.text):
            raise EngineError("Pocket TTS cannot read any character of this text.")
        if self.clones:
            if req.voice is None:
                raise EngineError("This engine clones a voice. Pick a voice profile with at least one sample.")
            path = req.voice.path
        else:
            voice, _ = VOICES.get(req.speaker or "") or next(iter(VOICES.values()))
            path = self.model.path / FOLDER / "embeddings" / f"{voice}.safetensors"
        state = self._state(Path(path))
        torch.manual_seed(int(hashlib.sha256(req.text.encode()).hexdigest()[:8], 16))
        wave = self.net.generate_audio(state, req.text).cpu().numpy().reshape(-1)
        applied = self.clones and req.voice.emotion == req.emotion
        return SynthResult(audio=wave.astype(np.float32), sample_rate=self.net.sample_rate, emotion_applied=applied)
