"""Chatterbox: planning, text clean-up and the vendored model code, without the model's weights."""

import json
from pathlib import Path

import numpy as np
import pytest

from app.engines import EngineManager, create_engine
from app.engines.base import EngineError, ModelInfo, SynthRequest
from app.engines.chatterbox import EXAGGERATION, VENDOR_DIR, VOCAB_FILE, clean_text
from app.emotions import ALIASES
from app.models_registry import CATALOG_BY_ID, InstalledModel
from app.render import Renderer, RenderOptions
from app.script_parser import parse
from app.voices import VoiceStore

ENTRY = CATALOG_BY_ID["chatterbox"]


class OneModel:
    model = InstalledModel(id=ENTRY.id, repo=ENTRY.repo, name=ENTRY.name, family=ENTRY.family,
                           languages=ENTRY.languages, license=ENTRY.license, commercial=ENTRY.commercial,
                           path="none", config=ENTRY.config, status="ready")

    def engine_for(self, lang, override=None):
        return self.model if lang in self.model.languages else None


def engine(path=Path("/none")):
    return create_engine(ModelInfo(id=ENTRY.id, family=ENTRY.family, path=path, languages=ENTRY.languages, config={}))


def plan(text, voices=None, **opts):
    return Renderer(OneModel(), EngineManager(lambda: "cpu"), voices).plan(parse(text), RenderOptions(**opts))


def test_clones_from_a_sample_in_any_language(tmp_path):
    voices = VoiceStore(tmp_path)
    profile = voices.create("Mine", consent=True, license="My own voice")
    tone = 0.2 * np.sin(np.linspace(0, 4000, 24000 * 6)).astype(np.float32)
    voices.add_sample_audio(profile.id, tone, "neutral", "bn", "আমি গল্প বলি।")
    english, hindi = plan("Hello there.\nनमस्ते दोस्तों।", voices, voice_id=profile.id)
    assert english.sample == hindi.sample == "neutral/bn"
    assert not (english.error or hindi.error or english.warnings or hindi.warnings)


def test_does_not_read_bangla_and_needs_a_voice():
    bangla, = plan("আমি বাংলায় কথা বলি।")
    assert "No model installed for Bangla" in bangla.error
    english, = plan("Hello there.")
    assert "Choose a voice" in english.error


def test_clean_text():
    assert clean_text("Wait… what — now") == "Wait, what - now."
    assert clean_text("नमस्ते दोस्तों।") == "नमस्ते दोस्तों।"
    assert clean_text("Really?") == "Really?"


def test_unknown_letters_come_from_the_vocabulary(tmp_path):
    (tmp_path / VOCAB_FILE).write_text(json.dumps({"model": {"vocab": {c: i for i, c in enumerate("helo.")}}}))
    assert engine(tmp_path).unknown_chars("Hello ক") == {"ক"}
    assert engine().unknown_chars("ক") == set()       # not installed: nothing to compare with


def test_moods_are_real_ones():
    assert set(EXAGGERATION) <= set(ALIASES)
    assert EXAGGERATION["whisper"] < EXAGGERATION["neutral"] < EXAGGERATION["shout"]


def test_needs_loading_first():
    with pytest.raises(EngineError, match="not loaded"):
        engine().synthesize(SynthRequest(text="Hi.", lang="en", emotion="neutral"))


def test_sampling_drops_unlikely_tokens_and_penalises_repeats(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(VENDOR_DIR))
    from chatterbox.t3.t3 import sample_token

    logits = torch.tensor([5.0, 4.9, -5.0])
    fresh = torch.tensor([2])
    assert {sample_token(logits, fresh, 0.8, 1.0, 0.05).item() for _ in range(60)} == {0, 1}
    seen = torch.tensor([0, 0])                       # token 0 already spoken, now far less likely
    assert {sample_token(logits, seen, 0.8, 5.0, 0.05).item() for _ in range(60)} == {1}
