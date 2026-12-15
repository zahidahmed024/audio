"""Smoke test: synthesize a short sentence with every ready model and report speed.

Usage: uv run --extra engines python scripts/smoke.py [model_id ...]
Uses the F5 package's English example clip as the reference voice for cloning models.
"""

import sys
import time
from importlib.resources import files
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app import audio_utils  # noqa: E402
from app.config import OUTPUTS_DIR, load_settings, resolve_device  # noqa: E402
from app.engines import EngineManager  # noqa: E402
from app.engines.base import SynthRequest, VoiceRef  # noqa: E402
from app.models_registry import Registry  # noqa: E402

TEXT = {
    "en": "Hello! This is a short test of the voice studio.",
    "bn": "নমস্কার! এটি ভয়েস স্টুডিওর একটি ছোট পরীক্ষা।",
    "hi": "नमस्ते! यह वॉइस स्टूडियो का एक छोटा परीक्षण है।",
}
REF = VoiceRef(path=Path(str(files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav"))),
               transcript="Some call me nature, others call me mother nature.", lang="en", emotion="neutral")


def main(ids: list[str]) -> int:
    registry = Registry()
    manager = EngineManager(lambda: resolve_device(load_settings().device))
    models = [m for m in registry.list() if m.status == "ready" and (not ids or m.id in ids)]
    failures = 0
    for m in models:
        t0 = time.time()
        with manager.use(m.info()) as engine:
            load_s = time.time() - t0
            for lang in m.languages:
                t1 = time.time()
                res = engine.synthesize(SynthRequest(text=TEXT[lang], lang=lang, emotion="neutral",
                                                     voice=REF if engine.caps.cloning else None,
                                                     quality_steps=load_settings().nfe_step))
                gen_s = time.time() - t1
                dur = len(res.audio) / res.sample_rate
                level = audio_utils.rms_db(res.audio)
                ok = dur > 0.5 and level > -45 and np.isfinite(res.audio).all()
                failures += not ok
                out = OUTPUTS_DIR / f"smoke_{m.id}_{lang}.wav"
                audio_utils.write(res.audio, res.sample_rate, out)
                print(f"{'OK  ' if ok else 'FAIL'} {m.id:<22} {lang} load {load_s:5.1f}s gen {gen_s:5.1f}s "
                      f"audio {dur:4.1f}s RTF {gen_s / max(dur, 0.01):4.2f} level {level:5.1f} dB -> {out.name}")
                load_s = 0.0
    manager.unload()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
