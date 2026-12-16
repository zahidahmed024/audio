"""Helper models for the voice creator. They do not speak.

- Separator: Demucs htdemucs (MIT) splits a recording into the voice and the background music.
  The code is vendored in backend/vendor/demucs. Its checkpoint is a torch pickle; it is loaded
  with weights_only=True and an allowlist of the few types it contains, so no code runs.
- SpeakerEncoder: WeSpeaker ResNet34 (CC BY 4.0), an ONNX model that turns a clip into a
  256-number voice print. Clips from the same person have similar prints.

Both follow the load/unload interface of EngineManager, so they never share memory with a
speech model or Whisper.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio_utils
from .engines.base import EngineError, ModelInfo

VENDOR_DIR = Path(__file__).resolve().parents[1] / "vendor"
DEMUCS_SR = 44100
BLOCK_S = 60.0          # separate in blocks, so a 30-minute file never sits in memory four times over
OVERLAP_S = 2.0
SPEAKER_SR = 16000


class Separator:
    def __init__(self, model: ModelInfo):
        self.model = model
        self._net = None
        self._device = "cpu"

    def load(self, device: str) -> None:
        import fractions

        import numpy.dtypes as npdt
        import torch

        if str(VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_DIR))
        from demucs.htdemucs import HTDemucs

        path = Path(self.model.path) / self.model.config.get("file", "")
        if not path.is_file():
            raise EngineError("The Demucs model file is missing. Install it again on the Models page.")
        allowed = [HTDemucs, fractions.Fraction, np.dtype,
                   (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                   *[getattr(npdt, n) for n in dir(npdt) if n.endswith("DType")]]
        with torch.serialization.safe_globals(allowed):
            pkg = torch.load(path, map_location="cpu", weights_only=True)
        if pkg.get("klass") is not HTDemucs:
            raise EngineError("Unexpected Demucs checkpoint.")
        net = HTDemucs(*pkg["args"], **pkg["kwargs"])
        net.load_state_dict(pkg["state"])
        # On this Mac the GPU gave the same result as the CPU, twice as fast.
        self._device = device if device in ("mps", "cuda") else "cpu"
        self._net = net.eval().to(self._device)

    def unload(self) -> None:
        self._net = None

    def separate(self, x: np.ndarray, sr: int, progress: Callable[[float], None] | None = None,
                 cancelled: Callable[[], bool] = lambda: False) -> np.ndarray:
        """The voice part of a mono recording, at sample rate sr."""
        import torch

        if str(VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_DIR))
        from demucs.apply import apply_model

        if self._net is None:
            raise EngineError("Demucs is not loaded.")
        mix = audio_utils.resample(x.astype(np.float32), sr, DEMUCS_SR)
        mean, std = float(mix.mean()), float(mix.std()) or 1.0
        block, overlap = int(BLOCK_S * DEMUCS_SR), int(OVERLAP_S * DEMUCS_SR)
        out = np.zeros_like(mix)
        weight = np.zeros_like(mix)
        vocals = self._net.sources.index("vocals")
        starts = list(range(0, max(len(mix) - overlap, 1), block - overlap))
        for n, a in enumerate(starts):
            if cancelled():
                raise EngineError("Cancelled.")
            b = min(len(mix), a + block)
            chunk = (mix[a:b] - mean) / std
            wav = torch.from_numpy(np.stack([chunk, chunk]))[None]
            with torch.inference_mode():
                est = apply_model(self._net, wav, split=True, overlap=0.25, device=self._device, progress=False)
            voice = est[0, vocals].mean(0).float().cpu().numpy() * std + mean
            # Linear crossfade over the overlap between blocks.
            w = np.ones(b - a, dtype=np.float32)
            if a > 0:
                w[:overlap] = np.linspace(0, 1, overlap, dtype=np.float32)
            if b < len(mix):
                w[-overlap:] = np.minimum(w[-overlap:], np.linspace(1, 0, overlap, dtype=np.float32))
            out[a:b] += voice * w
            weight[a:b] += w
            if progress:
                progress((n + 1) / len(starts))
        out /= np.maximum(weight, 1e-6)
        return audio_utils.resample(out, DEMUCS_SR, sr)


class SpeakerEncoder:
    def __init__(self, model: ModelInfo):
        self.model = model
        self._session = None

    def load(self, device: str) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise EngineError("Speaker grouping needs the 'engines' extra: uv sync --extra engines") from exc
        path = Path(self.model.path) / self.model.config.get("onnx", "")
        if not path.is_file():
            raise EngineError("The speaker model file is missing. Install it again on the Models page.")
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def unload(self) -> None:
        self._session = None

    def embed(self, x16: np.ndarray) -> np.ndarray:
        """Unit-length voice print of a 16 kHz clip."""
        import torch
        import torchaudio.compliance.kaldi as kaldi

        if self._session is None:
            raise EngineError("Speaker model is not loaded.")
        wave = torch.from_numpy(np.ascontiguousarray(x16, dtype=np.float32))[None] * (1 << 15)
        feats = kaldi.fbank(wave, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                            sample_frequency=SPEAKER_SR, window_type="hamming")
        feats = feats - feats.mean(0, keepdim=True)
        name = self._session.get_inputs()[0].name
        e = self._session.run(None, {name: feats[None].numpy().astype(np.float32)})[0][0]
        return e / (np.linalg.norm(e) or 1.0)


def cluster_speakers(embs: np.ndarray, threshold: float = 0.4) -> list[int]:
    """Group voice prints: average-linkage clustering on cosine similarity. Two groups merge while
    their average similarity is above threshold (0.4 separated same from different speakers in
    tests on acted Bangla clips). Returns a group number per print."""
    n = len(embs)
    if n == 0:
        return []
    sim = embs @ embs.T
    groups: list[list[int]] = [[i] for i in range(n)]
    while len(groups) > 1:
        best, pair = -2.0, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                s = float(sim[np.ix_(groups[i], groups[j])].mean())
                if s > best:
                    best, pair = s, (i, j)
        if best < threshold or pair is None:
            break
        i, j = pair
        groups[i] = groups[i] + groups[j]
        del groups[j]
    label = [0] * n
    for g, members in enumerate(groups):
        for m in members:
            label[m] = g
    return label
