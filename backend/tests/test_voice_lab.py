"""Voice creator: clip finding and scoring, speaker grouping, the lab store, sample editing,
export and import, and trying an unsaved clip. No models are loaded."""

import io
import zipfile

import numpy as np
import pytest

from app import audio_utils
from app.lab_models import cluster_speakers
from app.voice_lab import (FPS, LAB_SR, Candidate, LabError, LabStore, clip_candidates, frame_db, pick_clips,
                           speech_runs, transcript_penalty)
from app.voices import SAMPLE_SR, SlotTaken, VoiceError, VoiceStore

RNG = np.random.default_rng(7)


def _speech(seconds: float, sr: int = LAB_SR, level: float = 0.2) -> np.ndarray:
    """Speech-like signal: a harmonic tone with a syllable-rate (4 Hz) loudness wobble."""
    t = np.arange(int(seconds * sr)) / sr
    tone = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 8))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t) ** 2
    return (level * tone * env / np.max(np.abs(tone))).astype(np.float32)


def _gap(seconds: float, sr: int = LAB_SR, noise: float = 0.0) -> np.ndarray:
    return (RNG.normal(0, noise, int(seconds * sr)) if noise else np.zeros(int(seconds * sr))).astype(np.float32)


def _recording(parts, noise: float = 1e-4) -> np.ndarray:
    x = np.concatenate([_speech(d) if kind == "s" else _gap(d) for kind, d in parts])
    return (x + RNG.normal(0, noise, len(x))).astype(np.float32)


# -- clip finding -------------------------------------------------------------------
def test_speech_runs_follow_pauses_and_bridge_short_ones():
    x = _recording([("g", 1), ("s", 3), ("g", 0.1), ("s", 2), ("g", 1.0), ("s", 4), ("g", 1)])
    runs, soft = speech_runs(frame_db(x, LAB_SR))
    assert len(runs) == 2 and not soft                     # the 0.1 s pause is bridged
    assert runs[0][0] / FPS == pytest.approx(1.0, abs=0.05)
    assert runs[0][1] / FPS == pytest.approx(6.1, abs=0.05)
    assert runs[1][0] / FPS == pytest.approx(7.1, abs=0.05)


def test_long_speech_is_split_softly_and_flagged():
    x = _recording([("g", 0.5), ("s", 20), ("g", 0.5)])
    db = frame_db(x, LAB_SR)
    runs, soft = speech_runs(db)
    assert len(runs) >= 2 and soft
    assert all((b - a) / FPS <= 12 for a, b in runs)
    cands = clip_candidates(runs, soft, db, len(db))
    assert cands and all("May cut a word" in c.reasons for c in cands)


def test_candidates_stay_in_range_and_pick_best_without_overlap():
    x = _recording([("g", 1), ("s", 2.5), ("g", 0.4), ("s", 3), ("g", 0.5), ("s", 2.5), ("g", 1.5),
                    ("s", 7), ("g", 1)])
    db = frame_db(x, LAB_SR)
    runs, soft = speech_runs(db)
    cands = clip_candidates(runs, soft, db, len(db))
    assert all(3.5 <= c.end - c.start <= 12 for c in cands)
    picked = pick_clips(cands)
    for a, b in zip(picked, picked[1:]):
        assert a.end <= b.start + 0.05
    best = max(picked, key=lambda c: c.score)
    assert best.score >= 90 and best.reasons == []


def test_score_reasons_fire():
    clean = _recording([("g", 1), ("s", 8), ("g", 1)])
    noisy = clean + RNG.normal(0, 0.03, len(clean)).astype(np.float32)
    short = _recording([("g", 1), ("s", 4), ("g", 1)])
    gappy = _recording([("g", 1), ("s", 3), ("g", 0.75), ("s", 3), ("g", 1)])

    def best(x, **kw):
        db = frame_db(x, LAB_SR)
        runs, soft = speech_runs(db)
        return max(clip_candidates(runs, soft, db, len(db), **kw), key=lambda c: c.score)

    assert best(clean).reasons == []
    assert "Background noise" in best(noisy).reasons
    assert "Short: under 5 s" in best(short).reasons
    assert "Long pause inside" in best(gappy).reasons
    db = frame_db(clean, LAB_SR)
    clipped = np.zeros(len(db))
    clipped[300] = 5
    assert "Distorted (clipped)" in best(clean, clipped=clipped).reasons
    voice_e = np.ones(len(db))
    assert "Music behind the voice" in best(clean, accompaniment=voice_e * 0.5, voice_energy=voice_e).reasons


def test_transcript_penalty():
    assert transcript_penalty("", -0.1) == (40, "No words heard")
    assert transcript_penalty("ঠিক আছে", -0.1) == (0, None)
    pts, reason = transcript_penalty("কিছু", -1.0)
    assert pts == 16 and reason.startswith("Unclear")


def test_cluster_speakers_two_groups_and_threshold():
    base = RNG.normal(size=(2, 64))
    embs = np.concatenate([base[0] + 0.3 * RNG.normal(size=(5, 64)), base[1] + 0.3 * RNG.normal(size=(4, 64))])
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    labels = cluster_speakers(embs)
    assert len(set(labels[:5])) == 1 and len(set(labels[5:])) == 1 and labels[0] != labels[5]
    assert len(set(cluster_speakers(embs, threshold=-1.0))) == 1   # everything merges
    assert cluster_speakers(np.zeros((0, 64))) == []


# -- lab store ------------------------------------------------------------------------
def _wav(tmp_path, x, sr=LAB_SR, name="in.wav"):
    p = tmp_path / name
    audio_utils.write(x, sr, p)
    return p


def test_lab_store_lifecycle_and_limits(tmp_path):
    store = LabStore(tmp_path / "lab")
    x = _recording([("g", 1), ("s", 8), ("g", 1)])
    src = store.create(_wav(tmp_path, x), "../../evil name.wav")
    assert src.name == "evil name.wav" and src.duration == pytest.approx(10, abs=0.05)
    assert store.list()[0].id == src.id
    peaks = store.peaks(src.id, "original", 0, 10, 200)
    assert len(peaks) == 200 and max(p[1] for p in peaks) > 0.1
    zoomed = store.peaks(src.id, "original", 2.0, 2.5, 400)          # finer than the stored 10 ms peaks
    assert len(zoomed) == 400
    assert len(store.region(src.id, "original", 1, 3)) == 2 * LAB_SR
    with pytest.raises(LabError):
        store.track_path(src.id, "voice")                              # no voice-only track yet
    with pytest.raises(LabError):
        store.clip_audio(src.id, 0, 20, "original", False)             # past the end
    with pytest.raises(LabError):
        store.get("../../etc")
    with pytest.raises(LabError):
        store.create(_wav(tmp_path, _speech(1.0), name="short.wav"), "short.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    with pytest.raises(LabError):
        store.create(bad, "bad.wav")
    store.delete(src.id)
    assert store.list() == []


# -- sample editing, export and import ------------------------------------------------
def _voice_with_sample(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    v = store.create("Test", consent=True)
    s = store.add_sample_audio(v.id, _recording([("g", 0.5), ("s", 8), ("g", 0.5)])[::1], "neutral", "bn", "এক দুই তিন")
    return store, v, s


def test_trim_clean_reset_and_move(tmp_path):
    store, v, s = _voice_with_sample(tmp_path)
    trimmed = store.trim_sample(v.id, s.id, 1.0, 6.0)
    assert trimmed.duration == pytest.approx(5.0, abs=0.1) and trimmed.edited and trimmed.sha256 != s.sha256
    cleaned = store.clean_sample(v.id, s.id)
    assert cleaned.sha256 != trimmed.sha256
    reset = store.reset_sample(v.id, s.id)
    assert reset.sha256 == s.sha256 and not reset.edited
    with pytest.raises(VoiceError):
        store.reset_sample(v.id, s.id)
    retext = store.update_sample(v.id, s.id, transcript="এক দুই")
    assert retext.sha256 != s.sha256
    other = store.add_sample_audio(v.id, _speech(6), "happy", "bn", "হাসি")
    with pytest.raises(SlotTaken):
        store.update_sample(v.id, s.id, emotion="happy")
    moved = store.update_sample(v.id, s.id, emotion="happy", replace=True)
    assert moved.file == "happy_bn.wav"
    samples = store.get(v.id).samples
    assert [x.id for x in samples] == [s.id] and other.id not in [x.id for x in samples]
    assert (tmp_path / "voices" / v.id / "samples" / "happy_bn.wav").exists()
    assert not (tmp_path / "voices" / v.id / "samples" / "neutral_bn.wav").exists()


def test_export_import_round_trip(tmp_path):
    store, v, s = _voice_with_sample(tmp_path)
    store.update_voice(v.id, source="  Recorded at home  ", license="My own voice")
    data = store.export_zip(v.id)
    p = tmp_path / "v.voice.zip"
    p.write_bytes(data)
    with pytest.raises(VoiceError):
        store.import_zip(p, consent=False)
    copy = store.import_zip(p, consent=True)
    assert copy.id != v.id and copy.name == "Test (imported)"
    assert [(x.emotion, x.lang, x.transcript) for x in copy.samples] == [("neutral", "bn", "এক দুই তিন")]
    assert (copy.source, copy.license) == ("Recorded at home", "My own voice")
    # An empty string clears a detail; None keeps it.
    cleared = store.update_voice(copy.id, license="")
    assert cleared.license is None and cleared.source == "Recorded at home"


def _zip(tmp_path, entries: dict[str, bytes], name="z.zip"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in entries.items():
            z.writestr(k, v)
    p = tmp_path / name
    p.write_bytes(buf.getvalue())
    return p


def test_import_rejects_bad_files(tmp_path):
    store, v, s = _voice_with_sample(tmp_path)
    manifest = b'{"name": "X", "samples": [{"emotion": "neutral", "lang": "bn", "transcript": "a", "file": "samples/a.wav"}]}'
    for entries in ({"voice.json": manifest, "../evil.wav": b"x"},            # escapes the folder
                    {"voice.json": manifest, "samples/run.sh": b"x"},         # not a wav name
                    {"voice.json": b"{not json"},                             # bad manifest
                    {"voice.json": manifest, "samples/a.wav": b"not audio"}):  # not audio
        before = len(store.list())
        with pytest.raises(VoiceError):
            store.import_zip(_zip(tmp_path, entries), consent=True)
        assert len(store.list()) == before                                   # nothing half-made is left
    big = _zip(tmp_path, {"voice.json": manifest, **{f"samples/s{i}.wav": b"x" for i in range(45)}})
    with pytest.raises(VoiceError, match="too large"):
        store.import_zip(big, consent=True)
    not_zip = tmp_path / "x.zip"
    not_zip.write_bytes(b"hello")
    with pytest.raises(VoiceError):
        store.import_zip(not_zip, consent=True)


# -- trying an unsaved clip ---------------------------------------------------------
def test_renderer_uses_reference_clip(tmp_path, monkeypatch):
    from app.engines.base import VoiceRef
    from app.models_registry import InstalledModel
    from app.render import Renderer, RenderOptions
    from app.script_parser import parse

    model = InstalledModel(id="mio-test", repo="x/y", name="Mio", family="mio", languages=["bn", "hi", "en"],
                           path="x", status="ready")

    class FakeRegistry:
        def engine_for(self, lang, override=None):
            return model

    store = VoiceStore(tmp_path / "voices")
    clip = _wav(tmp_path, _speech(6, SAMPLE_SR), SAMPLE_SR, "clip.wav")
    r = Renderer(FakeRegistry(), manager=None, voices=store)
    opts = RenderOptions(reference=VoiceRef(path=clip, transcript="", lang="bn", emotion="neutral"),
                         reference_sha="abc123")
    segs = [s for s in parse("[bn] আজ ভালো দিন।") if s.kind == "speech"]
    work = r._plan_one(segs[0], opts, __import__("app.config", fromlist=["Settings"]).Settings())
    assert work.plan.error is None and work.voice.path == clip and work.sample_sha == "abc123"
    assert RenderOptions().reference is None
    assert Candidate(start=0, end=1, score=1, reasons=[]).score == 1
