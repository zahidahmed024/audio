from pathlib import Path

import numpy as np

from app import audio_utils
from app.engines.f5 import _units, normalize_state_dict
from app.voices import VoiceStore


def test_units_comparable_across_scripts():
    en = _units("Hello! This is a short test of the voice studio.")
    hi = _units("नमस्ते! यह वॉइस स्टूडियो का एक छोटा परीक्षण है।")
    bn = _units("নমস্কার! এটি ভয়েস স্টুডিওর একটি ছোট পরীক্ষা।")
    assert 10 <= en <= 16
    assert 15 <= hi <= 22
    assert 15 <= bn <= 22
    assert _units("নমস্তে") < _units("নমস্তে নমস্তে")


def test_normalize_state_dict_prefers_ema_and_strips_prefix():
    w = np.zeros(1)
    raw = {"ema_model_state_dict": {"ema_model.transformer.a": w, "ema_model.transformer.b": w, "initted": w}}
    assert set(normalize_state_dict(raw)) == {"transformer.a", "transformer.b"}
    raw = {"model.transformer.a": w, "ema_model.transformer.a": w, "vocoder.x": w}
    assert set(normalize_state_dict(raw)) == {"transformer.a"}


def _tone(path: Path, seconds: float = 6.0, sr: int = 24000):
    t = np.arange(int(seconds * sr)) / sr
    audio_utils.write((0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, path)


def test_voice_samples_and_picker(tmp_path):
    store = VoiceStore(tmp_path)
    voice = store.create("Test", consent=True)
    src = tmp_path / "tone.wav"
    _tone(src)
    store.add_sample(voice.id, src, "neutral", "hi", "नमस्ते")
    store.add_sample(voice.id, src, "whisper", "en", "hello")
    store.add_sample(voice.id, src, "neutral", "en", "hello")

    # Same emotion, but in a language the Hindi-only model cannot read: neutral Hindi wins.
    sample, ref, matched = store.pick(voice.id, "whisper", "hi", ["hi"])
    assert (sample.emotion, sample.lang, matched) == ("neutral", "hi", False)
    # Model that reads English and Hindi: the whisper sample is usable.
    sample, _, matched = store.pick(voice.id, "whisper", "hi", ["hi", "en"])
    assert (sample.emotion, sample.lang, matched) == ("whisper", "en", True)
    # Narration falls back to neutral and counts as matched.
    sample, _, matched = store.pick(voice.id, "narration", "en", ["en"])
    assert (sample.emotion, matched) == ("neutral", True)


def test_sample_validation(tmp_path):
    store = VoiceStore(tmp_path)
    voice = store.create("Test", consent=True)
    short = tmp_path / "short.wav"
    _tone(short, seconds=1.0)
    try:
        store.add_sample(voice.id, short, "neutral", "en", "hi")
        raise AssertionError("short sample accepted")
    except ValueError as exc:
        assert "too short" in str(exc)


def test_consent_required(tmp_path):
    try:
        VoiceStore(tmp_path).create("X", consent=False)
        raise AssertionError("created without consent")
    except ValueError:
        pass


def test_whisperize_keeps_length_and_level():
    sr = 24000
    x = (0.2 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)).astype(np.float32)
    y = audio_utils.whisperize(x, sr)
    assert len(y) == len(x)
    assert abs(audio_utils.rms_db(y) - (audio_utils.rms_db(x) - 3)) < 1.5


def test_normalize_state_dict_raw_weights_when_ema_disabled():
    w = np.zeros(1)
    raw = {"ema_model_state_dict": {"ema_model.transformer.a": w},
           "model_state_dict": {"transformer.a": w, "transformer.b": w}}
    assert set(normalize_state_dict(raw, use_ema=False)) == {"transformer.a", "transformer.b"}
    assert set(normalize_state_dict(raw, use_ema=True)) == {"transformer.a"}
