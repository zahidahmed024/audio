"""Paths and persisted user settings."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, Field

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("VOICESTUDIO_DATA", ROOT / "data"))
MODELS_DIR = DATA / "models"
VOICES_DIR = DATA / "voices"
LIBRARY_DIR = DATA / "voice_library"
OUTPUTS_DIR = DATA / "outputs"
CACHE_DIR = DATA / "cache"
SETTINGS_FILE = DATA / "settings.json"
FRONTEND_DIST = ROOT / "frontend" / "dist"

OUTPUT_SR = 24000

for _d in (MODELS_DIR, VOICES_DIR, LIBRARY_DIR, OUTPUTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


class ProsodyOverride(BaseModel):
    speed: float = 1.0
    pitch: float = 0.0
    gain_db: float = 0.0
    whisper: bool = False


class Settings(BaseModel):
    # Installed model id used for each language.
    default_engine: dict[str, str] = Field(default_factory=dict)
    device: str = "auto"                 # auto | mps | cpu
    output_format: str = "mp3"           # wav | mp3
    sentence_pause: float = 0.25
    paragraph_pause: float = 0.6
    default_emotion: str = "neutral"
    nfe_step: int = 16                   # F5 diffusion steps: 16 = fast, 32 = best quality (2x slower)
    prosody_fallback: bool = True        # DSP emotion effect when the engine cannot express it
    prosody: dict[str, ProsodyOverride] = Field(default_factory=dict)
    # Clean and smooth step (audio_utils.SMOOTH_CHAIN): off, Indic-Mio only, or every engine.
    voice_cleanup: Literal["off", "mio", "all"] = "mio"
    # Volume of the finished audio, applied after the cache, so changing it renders nothing again.
    output_gain_db: float = Field(default=-4.0, ge=-12.0, le=0.0)
    # Refuse voices and models whose licence does not allow commercial use (licences.py).
    commercial_only: bool = True


_lock = threading.Lock()


def load_settings() -> Settings:
    with _lock:
        if SETTINGS_FILE.exists():
            try:
                return Settings.model_validate_json(SETTINGS_FILE.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return Settings()


def save_settings(settings: Settings) -> Settings:
    with _lock:
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(SETTINGS_FILE)
    return settings


def resolve_device(choice: str) -> str:
    if choice in ("cpu", "mps", "cuda"):
        return choice
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
