"""End-to-end API test: voice profile, samples, mixed-language story render, cache re-render.

Usage: uv run --extra engines python scripts/e2e.py
Needs these models installed: mms-hin, mms-eng (to make test samples) and at least one
model per language. Test samples are synthetic (MMS voices), so this checks the
pipeline, not voice similarity. Writes the result to data/outputs/e2e_story.<fmt>.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import audio_utils  # noqa: E402
from app.config import OUTPUTS_DIR  # noqa: E402
from app.engines.base import SynthRequest  # noqa: E402
from app.main import app, manager, registry  # noqa: E402
from app.voices import SCRIPTS  # noqa: E402

STORY = (
    "[narration] Once upon a time there was a lonely king.\n\n"
    "[whisper] राजा ने धीरे से कहा, सब सो रहे हैं।\n"
    "मैं तुमसे बहुत नाराज़ हूँ! (गुस्सा)\n\n"
    "[normal] আজ আকাশ খুব সুন্দর।"
)


def make_sample(model_id: str, text: str, lang: str, whisper: bool = False) -> Path:
    with manager.use(registry.get(model_id).info()) as engine:
        res = engine.synthesize(SynthRequest(text=text, lang=lang, emotion="neutral"))
    audio = audio_utils.resample(res.audio, res.sample_rate, 24000)
    if whisper:
        audio = audio_utils.whisperize(audio, 24000)
    path = Path(tempfile.mkdtemp()) / f"{model_id}.wav"
    audio_utils.write(audio, 24000, path)
    return path


def wait(client: TestClient, job_id: str) -> dict:
    while True:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(1)


def main() -> int:
    client = TestClient(app)
    voice = client.post("/api/voices", json={"name": "E2E test voice", "consent": True}).json()
    vid = voice["id"]
    try:
        for model_id, lang, emotion, whisper in [("mms-hin", "hi", "neutral", False),
                                                 ("mms-eng", "en", "neutral", False),
                                                 ("mms-hin", "hi", "whisper", True)]:
            text = SCRIPTS[lang][emotion]
            path = make_sample(model_id, text, lang, whisper)
            with path.open("rb") as f:
                r = client.post(f"/api/voices/{vid}/samples", files={"file": ("s.wav", f, "audio/wav")},
                                data={"emotion": emotion, "lang": lang, "transcript": text})
            shutil.rmtree(path.parent, ignore_errors=True)
            assert r.status_code == 200, r.text
            print("sample", emotion, lang, r.json()["duration"], "s", r.json()["warnings"])

        plan = client.post("/api/parse", json={"text": STORY, "voice_id": vid}).json()["segments"]
        for s in plan:
            print(f"  [{s['index']}] {s['lang']} {s['emotion']:<9} {s['strategy']:<11} {s['model_id']} "
                  f"sample={s['sample']} warn={s['warnings']} | {s['text']}")
        expect = [("en", "narration"), ("hi", "whisper"), ("hi", "angry"), ("bn", "neutral")]
        assert [(s["lang"], s["emotion"]) for s in plan] == expect, plan
        assert plan[1]["strategy"] == "sample" and plan[1]["sample"] == "whisper/hi"

        t0 = time.time()
        job = wait(client, client.post("/api/render", json={"text": STORY, "voice_id": vid}).json()["id"])
        first = time.time() - t0
        assert job["status"] == "done", job
        print(f"render 1: {first:.1f}s, audio {job['duration']}s, cached {[s['cached'] for s in job['segments']]}")

        t0 = time.time()
        job2 = wait(client, client.post("/api/render", json={"text": STORY, "voice_id": vid}).json()["id"])
        second = time.time() - t0
        assert job2["status"] == "done"
        assert all(s["cached"] for s in job2["segments"]), "second render should hit the cache"
        print(f"render 2: {second:.1f}s (all cached)")

        audio = client.get(f"/api/jobs/{job['id']}/audio")
        assert audio.status_code == 200 and len(audio.content) > 10_000
        out = OUTPUTS_DIR / f"e2e_story{Path(job['output']).suffix}"
        out.write_bytes(audio.content)
        print("wrote", out)
        return 0
    finally:
        client.delete(f"/api/voices/{vid}")
        manager.unload()


if __name__ == "__main__":
    raise SystemExit(main())
