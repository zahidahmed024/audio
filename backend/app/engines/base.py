"""Common interface for all text-to-speech engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

EmotionMode = Literal["ref_audio", "description", "tags", "none"]


class EngineError(RuntimeError):
    """An engine cannot load or cannot synthesize. The message is shown to the user."""


@dataclass
class Capabilities:
    languages: list[str]
    cloning: bool
    emotion_mode: EmotionMode
    sample_rate: int
    native_speed: bool = False           # engine accepts a speed parameter
    speakers: list[str] = field(default_factory=list)  # preset speakers
    reads_transcript: bool = True        # cloning needs the sample's transcript, in a language the model reads


@dataclass
class VoiceRef:
    """A reference sample chosen from the user's voice profile."""

    path: Path
    transcript: str
    lang: str
    emotion: str


@dataclass
class SynthRequest:
    text: str
    lang: str
    emotion: str
    voice: VoiceRef | None = None
    speaker: str | None = None
    speed: float = 1.0
    quality_steps: int = 32


@dataclass
class SynthResult:
    audio: np.ndarray
    sample_rate: int
    emotion_applied: bool          # True when the engine itself expressed the emotion


@dataclass
class ModelInfo:
    """What an engine needs to know about one installed model."""

    id: str
    family: str
    path: Path
    languages: list[str]
    config: dict


class TTSEngine(ABC):
    family: str = ""

    def __init__(self, model: ModelInfo):
        self.model = model
        self.device = "cpu"

    @property
    @abstractmethod
    def caps(self) -> Capabilities: ...

    @abstractmethod
    def load(self, device: str) -> None: ...

    @abstractmethod
    def synthesize(self, req: SynthRequest) -> SynthResult: ...

    def emotion_tag(self, emotion: str, lang: str) -> str | None:
        """For emotion_mode "tags": the model's own tag for a mood, or None. Works without loading."""
        return None

    def unknown_chars(self, text: str) -> set[str]:
        """Letters in text that the model cannot read. Works without loading the model."""
        return set()

    def unload(self) -> None:
        for name in list(vars(self)):
            if name not in ("model", "device"):
                setattr(self, name, None)
