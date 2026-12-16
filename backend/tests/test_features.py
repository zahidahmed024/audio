"""Voice sound DSP, listening comparison, saved renders, the shared Studio draft, and the MCP tools."""

import asyncio
import json

import httpx
import numpy as np
import pytest

from app import audio_utils
from app.listen import compare, normalize, to_script
from app.renders import RenderNotFound, RenderStore
from app.studio_draft import DraftConflict, DraftStore, DraftUpdate
from app.voices import VoiceSound

SR = 24000


def _harmonic(f0: float, seconds: float = 1.5) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    return (0.2 * x / np.max(np.abs(x))).astype(np.float32)


def _f0(x: np.ndarray) -> float:
    x = x[len(x) // 4: 3 * len(x) // 4]
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = SR // 400, SR // 60
    return SR / (lo + int(np.argmax(ac[lo:hi])))


def _band_energy(x: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[(freqs >= lo) & (freqs < hi)].sum())


def test_voice_sound_pitch_up_four_semitones():
    y = audio_utils.apply_voice_sound(_harmonic(150), SR, VoiceSound(pitch=4))
    assert _f0(y) == pytest.approx(150 * 2 ** (4 / 12), rel=0.04)


def test_voice_sound_bass_boost_and_flat_is_noop():
    noise = np.random.default_rng(0).normal(0, 0.05, SR * 2).astype(np.float32)
    boosted = audio_utils.apply_voice_sound(noise, SR, VoiceSound(bass=9))
    assert _band_energy(boosted, 40, 150) > 3 * _band_energy(noise, 40, 150)
    assert _band_energy(boosted, 3000, 6000) == pytest.approx(_band_energy(noise, 3000, 6000), rel=0.3)
    assert audio_utils.apply_voice_sound(noise, SR, VoiceSound()) is noise
    assert VoiceSound().is_flat() and not VoiceSound(mid=2).is_flat()


def test_smooth_voice_quiets_pauses_and_keeps_speech():
    rng = np.random.default_rng(1)
    voiced = _harmonic(180, 1.0)
    voiced = voiced * 10 ** ((-20 - audio_utils.rms_db(voiced)) / 20)
    floor = rng.normal(0, 10 ** (-50 / 20), SR).astype(np.float32)   # hiss at -50 dB, like the codec's pauses
    x = np.concatenate([voiced + floor, floor * 1.0, voiced + floor[::-1], floor[::-1].copy()]).astype(np.float32)
    y = audio_utils.smooth_voice(x, SR)
    assert abs(len(y) - len(x)) < SR // 100
    pause = slice(int(1.3 * SR), int(1.9 * SR))
    assert audio_utils.rms_db(y[pause]) < audio_utils.rms_db(x[pause]) - 8
    speech = slice(int(0.2 * SR), int(0.8 * SR))
    assert audio_utils.rms_db(y[speech]) == pytest.approx(audio_utils.rms_db(x[speech]), abs=3)


def test_smooth_setting_picks_engines():
    from types import SimpleNamespace

    from app.config import Settings
    from app.render import Renderer

    mio, f5 = (SimpleNamespace(model=SimpleNamespace(family=f)) for f in ("mio", "f5"))
    assert Renderer._smooths(mio, Settings()) and not Renderer._smooths(f5, Settings())
    assert Renderer._smooths(f5, Settings(voice_cleanup="all"))
    assert not Renderer._smooths(mio, Settings(voice_cleanup="off"))
    assert Settings().output_gain_db == -4.0


def test_listen_compare_ignores_punctuation():
    assert normalize("একদিন এক রাজা ছিল। সে খুব একা ছিল।") == "একদিন এক রাজা ছিল সে খুব একা ছিল"
    same = compare("Once upon a time, there was a king.", "once upon a time there was a king")
    assert same["score"] == 1.0 and not same["flagged"] and same["missing"] == []
    off = compare("আজ আমি বাজারে যাব", "আজ আমি বাজার যাবো")
    assert off["missing"] == ["বাজারে", "যাব"] and off["heard_instead"] == ["বাজার", "যাবো"]
    bad = compare("एक दिन एक राजा था", "कुछ और ही सुनाई दिया")
    assert bad["flagged"]


def test_heard_text_moves_to_expected_script():
    assert to_script("एक दिन एक राजा छीलो।", "bn") == "এক দিন এক রাজা ছীলো।"
    assert to_script("আমি বাজারে যাব", "hi") == "आमि बाजारे याब"
    assert to_script("सेवा", "bn") == "সেবা"
    assert to_script("hello एक", "en") == "hello एक"
    assert compare("একদিন এক রাজা ছিল।", to_script("एक दिन एक राजा छीलो।", "bn"))["score"] > 0.8


def test_render_store(tmp_path):
    store = RenderStore(tmp_path)
    (tmp_path / "aaaaaaaaaaaa.mp3").write_bytes(b"x")
    store.save({"id": "aaaaaaaaaaaa", "title": "t", "created": 2.0, "duration": 1.0, "file": "aaaaaaaaaaaa.mp3",
                "segments": [{"kind": "speech"}, {"kind": "pause"}]})
    (tmp_path / "bbbbbbbbbbbb.wav").write_bytes(b"x")
    store.save({"id": "bbbbbbbbbbbb", "title": "u", "created": 3.0, "duration": 1.0, "file": "bbbbbbbbbbbb.wav"})
    listed = store.list()
    assert [r["id"] for r in listed] == ["bbbbbbbbbbbb", "aaaaaaaaaaaa"]
    assert listed[1]["sentences"] == 1 and "segments" not in listed[1]
    store.delete("aaaaaaaaaaaa")
    assert not (tmp_path / "aaaaaaaaaaaa.mp3").exists()
    with pytest.raises(RenderNotFound):
        store.get("aaaaaaaaaaaa")
    with pytest.raises(RenderNotFound):
        store.get("../settings")


def test_studio_draft_versions_and_conflicts(tmp_path):
    drafts = DraftStore(tmp_path / "studio.json")
    assert drafts.get().version == 0
    d1 = drafts.put(DraftUpdate(text="one", voice_id="abc", by="user", base_version=0))
    assert (d1.version, d1.voice_id, d1.updated_by) == (1, "abc", "user")
    d2 = drafts.put(DraftUpdate(text="two", by="claude"))
    assert (d2.version, d2.voice_id, d2.updated_by) == (2, "abc", "claude")   # voice kept when not sent
    with pytest.raises(DraftConflict) as exc:
        drafts.put(DraftUpdate(text="stale", base_version=1))
    assert exc.value.current.text == "two"


# -- MCP tools, in process, against the app over ASGI ---------------------------
def _call(coro):
    return asyncio.run(coro)


async def _tool(name: str, args: dict | None = None):
    import mcp_server
    from mcp import Client

    from app.main import app

    mcp_server.studio = mcp_server.Studio(
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"))
    async with Client(mcp_server.mcp) as client:
        result = await client.call_tool(name, args or {})
    data = result.structured_content if hasattr(result, "structured_content") else result.structuredContent
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    text = " ".join(getattr(c, "text", "") for c in result.content)
    if data is None:
        try:
            data = json.loads(text)
        except ValueError:
            pass
    return result.is_error if hasattr(result, "is_error") else result.isError, data, text


def test_mcp_tools_end_to_end_without_models():
    from app.main import voices

    v = voices.create("Test Narrator", consent=True)
    err, data, _ = _call(_tool("list_voices"))
    assert not err and any(x["name"] == "Test Narrator" and x["sound"] == "natural" for x in data["voices"])

    err, data, _ = _call(_tool("check_script", {"text": "[whisper] একদিন এক রাজা ছিল। AI is here (happy)",
                                                "voice": "test narrator"}))
    assert not err
    assert [s["mood"] for s in data["sentences"]] == ["whisper", "happy"]
    assert [s["lang"] for s in data["sentences"]] == ["bn", "en"]
    assert data["errors"] == 2   # no models installed in the test data folder

    err, data, _ = _call(_tool("set_pronunciation", {"word": "AI", "say_as": "A I", "lang": "en"}))
    assert not err and data["say_as"] == "A I"
    err, data, _ = _call(_tool("check_script", {"text": "AI is here.", "voice": v.id}))
    assert data["sentences"][0]["spoken_as"] == "A I is here."
    err, data, _ = _call(_tool("remove_pronunciation", {"word": "ai", "lang": "en"}))
    assert not err

    err, data, _ = _call(_tool("set_voice_sound", {"voice": "Test Narrator", "pitch": -2, "bass": 3}))
    assert not err and data["sound"]["pitch"] == -2 and data["sound"]["bass"] == 3

    err, data, _ = _call(_tool("set_mood_effect", {"mood": "whisper", "speed": 0.9}))
    assert not err and data["effect"]["speed"] == 0.9 and data["effect"]["whisper"] is True
    err, data, _ = _call(_tool("set_mood_effect", {"mood": "whisper", "reset": True}))
    assert not err and data["reset"]

    err, data, _ = _call(_tool("open_in_studio", {"text": "Hello there.", "voice": "Test Narrator"}))
    assert not err
    err, data, _ = _call(_tool("read_studio"))
    assert data["text"] == "Hello there." and data["voice"] == "Test Narrator" and data["last_edited_by"] == "claude"

    err, _, text = _call(_tool("check_script", {"text": "hi", "voice": "Nobody"}))
    assert err and "No voice called 'Nobody'" in text
    err, _, text = _call(_tool("set_mood_effect", {"mood": "sleepy"}))
    assert err and "Unknown mood" in text
    voices.delete(v.id)
