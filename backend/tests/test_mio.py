import pytest

from app.engines.base import EngineError
from app.engines.mio import MAX_CHUNK_CHARS, _check_codec_config, _split, emotion_tag


def test_tags_follow_the_model_card():
    assert emotion_tag("happy", "bn") == "happy"
    assert emotion_tag("excited", "hi") == "happy"
    assert emotion_tag("fear", "bn") == "fear"
    assert emotion_tag("whisper", "bn") is None      # Indian languages have no whisper tag
    assert emotion_tag("whisper", "en") == "whisper"
    assert emotion_tag("fear", "en") is None         # English has no fear tag
    assert emotion_tag("neutral", "bn") is None


def test_long_text_splits_at_clauses():
    text = "এক দুই তিন, " * 40
    chunks = _split(text.strip())
    assert len(chunks) > 1
    assert all(len(c) <= MAX_CHUNK_CHARS + 20 for c in chunks)
    assert _split("ছোট বাক্য।") == ["ছোট বাক্য।"]


def test_codec_config_allows_only_miocodec_classes(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text("model:\n  class_path: miocodec.model.MioCodecModel\n")
    _check_codec_config(good)
    bad = tmp_path / "bad.yaml"
    bad.write_text("model:\n  class_path: os.system\n")
    with pytest.raises(EngineError):
        _check_codec_config(bad)
