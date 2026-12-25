"""Engine families and the manager that keeps one model in memory at a time."""

from __future__ import annotations

import gc
import threading
from typing import Callable

from .base import EngineError, ModelInfo, TTSEngine
from .chatterbox import ChatterboxEngine
from .f5 import F5Engine
from .hf_pipeline import HFPipelineEngine
from .kokoro import KokoroEngine
from .mio import MioEngine
from .parler import ParlerEngine
from .pocket import PocketEngine
from .pokka import PokkaEngine
from .qwentts import QwenTTSEngine

FAMILIES: dict[str, type[TTSEngine]] = {
    F5Engine.family: F5Engine,
    ParlerEngine.family: ParlerEngine,
    HFPipelineEngine.family: HFPipelineEngine,
    MioEngine.family: MioEngine,
    KokoroEngine.family: KokoroEngine,
    PocketEngine.family: PocketEngine,
    ChatterboxEngine.family: ChatterboxEngine,
    PokkaEngine.family: PokkaEngine,
    QwenTTSEngine.family: QwenTTSEngine,
}


def create_engine(model: ModelInfo) -> TTSEngine:
    cls = FAMILIES.get(model.family)
    if cls is None:
        raise EngineError(f"No adapter for model family '{model.family}'.")
    return cls(model)


class EngineManager:
    """Loads engines on demand. Only one model stays loaded, because RAM is limited.

    Use it as `with manager.use(model) as engine:` so that loading and
    synthesis never run at the same time from two threads.
    """

    def __init__(self, device_resolver):
        self._lock = threading.RLock()
        self._engine: TTSEngine | None = None
        self._device_resolver = device_resolver

    @property
    def loaded_id(self) -> str | None:
        return self._engine.model.id if self._engine else None

    def unload(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.unload()
                self._engine = None
            gc.collect()
            try:
                import torch

                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except ImportError:
                pass

    def use(self, model: ModelInfo, factory: Callable[[ModelInfo], object] | None = None) -> "_Lease":
        """Lease a loaded model. `factory` builds non-TTS models (speech-to-text) under the same one-model rule."""
        return _Lease(self, model, factory)

    def _acquire(self, model: ModelInfo, factory=None) -> TTSEngine:
        self._lock.acquire()
        try:
            if self._engine is None or self._engine.model.id != model.id or self._engine.model.path != model.path:
                self.unload()
                engine = (factory or create_engine)(model)
                engine.load(self._device_resolver())
                self._engine = engine
            return self._engine
        except BaseException:
            self._lock.release()
            raise


class _Lease:
    def __init__(self, manager: EngineManager, model: ModelInfo, factory=None):
        self.manager = manager
        self.model = model
        self.factory = factory

    def __enter__(self) -> TTSEngine:
        return self.manager._acquire(self.model, self.factory)

    def __exit__(self, *exc) -> None:
        self.manager._lock.release()
