"""Kokoro-82M: a very small, fast model with preset voices for English and Hindi.

It does not clone a voice and has no mood control, so moods use the app's approximate effect.
English is turned into phonemes by misaki (American or British, following the voice). Hindi goes
through espeak-ng. Everything is read from the model folder; nothing is fetched while speaking.
"""

from __future__ import annotations

import hashlib
import re
import textwrap

import numpy as np

from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

REPO = "hexgrad/Kokoro-82M"
SR = 24000
# The model reads at most 510 phonemes at once and the kokoro package cuts off the rest. For Hindi
# the package does not split by phoneme count, so split well below that limit here.
MAX_HINDI_CHARS = 220

# Storyteller name -> (voice file, gender), best first by the grades in the model's VOICES.md.
# The file's first letter is the accent: a American, b British, h Hindi. Names must not contain a
# comma or colon: those separate storytellers in a request ("en:Heart,hi:Alpha").
VOICES: dict[str, dict[str, tuple[str, str]]] = {
    "en": {
        "Heart": ("af_heart", "female"), "Bella": ("af_bella", "female"), "Nicole": ("af_nicole", "female"),
        "Emma (British)": ("bf_emma", "female"),
        "Michael": ("am_michael", "male"), "Fenrir": ("am_fenrir", "male"), "Puck": ("am_puck", "male"),
        "Aoede": ("af_aoede", "female"), "Kore": ("af_kore", "female"), "Sarah": ("af_sarah", "female"),
        "George (British)": ("bm_george", "male"), "Fable (British)": ("bm_fable", "male"),
        "Isabella (British)": ("bf_isabella", "female"), "Alloy": ("af_alloy", "female"),
        "Nova": ("af_nova", "female"), "Sky": ("af_sky", "female"), "Lewis (British)": ("bm_lewis", "male"),
        "Jessica": ("af_jessica", "female"), "River": ("af_river", "female"), "Echo": ("am_echo", "male"),
        "Eric": ("am_eric", "male"), "Liam": ("am_liam", "male"), "Onyx": ("am_onyx", "male"),
        "Alice (British)": ("bf_alice", "female"), "Lily (British)": ("bf_lily", "female"),
        "Daniel (British)": ("bm_daniel", "male"), "Santa": ("am_santa", "male"), "Adam": ("am_adam", "male"),
    },
    "hi": {
        "Alpha": ("hf_alpha", "female"), "Beta": ("hf_beta", "female"),
        "Omega": ("hm_omega", "male"), "Psi": ("hm_psi", "male"),
    },
}
SPEAKERS = {lang: list(names) for lang, names in VOICES.items()}


def split_hindi(text: str, limit: int = MAX_HINDI_CHARS) -> list[str]:
    """Pieces of at most `limit` characters, cut after punctuation when possible, else between words."""
    pieces: list[str] = []
    for clause in re.split(r"(?<=[,;:.!?—])\s+", text.replace("॥", ".").replace("।", ".").strip()):
        for part in textwrap.wrap(clause, limit):
            if pieces and len(pieces[-1]) + 1 + len(part) <= limit:
                pieces[-1] += " " + part
            else:
                pieces.append(part)
    return pieces


class KokoroEngine(TTSEngine):
    family = "kokoro"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.net = None
        self._pipelines: dict[str, object] = {}

    def storytellers(self) -> dict[str, list[dict]]:
        return {lang: [{"name": n, "gender": g} for n, (_, g) in VOICES[lang].items()]
                for lang in self.model.languages if lang in VOICES}

    @property
    def caps(self) -> Capabilities:
        names = [n for lang in self.model.languages for n in SPEAKERS.get(lang, [])]
        return Capabilities(languages=self.model.languages, cloning=False, emotion_mode="none",
                            sample_rate=SR, native_speed=True, speakers=names)

    def load(self, device: str) -> None:
        try:
            from kokoro import KModel
        except ImportError as exc:
            raise EngineError("Kokoro needs the 'engines' extra: uv sync --extra engines") from exc
        path = self.model.path
        # CPU on purpose: the model is tiny, and some of its operations do not run on Apple GPUs.
        self.net = KModel(repo_id=REPO, config=str(path / "config.json"),
                          model=str(path / self.model.config["ckpt"])).eval()
        self.device = "cpu"

    def _pipeline(self, code: str):
        if code not in self._pipelines:
            from kokoro import KPipeline

            self._pipelines[code] = KPipeline(lang_code=code, repo_id=REPO, model=self.net)
        return self._pipelines[code]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.net is None:
            raise EngineError("Model is not loaded.")
        import torch

        names = VOICES.get(req.lang)
        if not names:
            raise EngineError(f"Kokoro has no voice for '{req.lang}'.")
        voice, _ = names.get(req.speaker or "") or next(iter(names.values()))
        pack = str(self.model.path / "voices" / f"{voice}.pt")
        pieces = split_hindi(req.text) if req.lang == "hi" else [req.text]
        torch.manual_seed(int(hashlib.sha256(req.text.encode()).hexdigest()[:8], 16))
        waves = [r.audio.cpu().numpy() for piece in pieces
                 for r in self._pipeline(voice[0])(piece, voice=pack, speed=req.speed) if r.audio is not None]
        if not waves:
            raise EngineError("Kokoro cannot read any character of this text.")
        return SynthResult(audio=np.concatenate(waves).astype(np.float32), sample_rate=SR, emotion_applied=False)
