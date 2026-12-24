"""Kokoro and Pocket TTS: planning, storytellers and config, without loading a model."""

from pathlib import Path

import numpy as np
import pytest

from app.engines import EngineManager, create_engine
from app.engines.base import EngineError, ModelInfo
from app.engines.kokoro import MAX_HINDI_CHARS, VOICES, split_hindi
from app.engines.pocket import FOLDER, MODEL_FILES, VOICE_FILES, local_config
from app.engines.pocket import VOICES as POCKET_VOICES
from app.models_registry import CATALOG_BY_ID, InstalledModel
from app.render import Renderer, RenderOptions
from app.script_parser import parse
from app.voices import VoiceStore


def installed(model_id: str) -> InstalledModel:
    c = CATALOG_BY_ID[model_id]
    return InstalledModel(id=c.id, repo=c.repo, name=c.name, family=c.family, languages=c.languages,
                          license=c.license, commercial=c.commercial, path=c.id, config=c.config, status="ready")


class OneModel:
    def __init__(self, model):
        self.model = model

    def engine_for(self, lang, override=None):
        return self.model if lang in self.model.languages else None


def plan(model_id, text, voices=None, **opts):
    renderer = Renderer(OneModel(installed(model_id)), EngineManager(lambda: "cpu"), voices)
    return renderer.plan(parse(text), RenderOptions(**opts))


def test_storyteller_names_survive_the_request_format():
    for names in (*VOICES.values(), POCKET_VOICES):
        assert not any("," in n or ":" in n for n in names)


def test_kokoro_picks_a_storyteller_per_language():
    english, hindi = plan("kokoro", "Hello there.\nनमस्ते दोस्तों।", speaker="en:Emma (British),hi:Psi")
    assert (english.speaker, hindi.speaker) == ("Emma (British)", "Psi")
    assert english.strategy == "none" and not english.error
    default, = plan("kokoro", "Hello there.", speaker="bn:Arjun")
    assert default.speaker == "Heart"


def test_kokoro_does_not_read_bangla():
    segment, = plan("kokoro", "আমি বাংলায় কথা বলি।")
    assert "No model installed for Bangla" in segment.error


def test_storyteller_is_part_of_the_cache_key():
    model = installed("kokoro")
    renderer = Renderer(OneModel(model), EngineManager(lambda: "cpu"), None)
    from app.config import load_settings

    def key(name):
        opts = RenderOptions(speaker=name)
        work = renderer._plan_one(parse("Hello there.")[0], opts, load_settings())
        return renderer._cache_key(work, opts, load_settings())

    assert key("Heart") == key(None) != key("Michael")


def test_long_hindi_is_split_below_the_phoneme_limit():
    text = "नदी के किनारे एक गाँव था, " * 30 + "शब्द " * 100 + "।"
    pieces = split_hindi(text)
    assert all(len(p) <= MAX_HINDI_CHARS for p in pieces)
    assert "".join(" ".join(pieces).split()) == "".join(text.replace("।", ".").split())


def test_pocket_clones_from_a_sample_in_any_language(tmp_path):
    voices = VoiceStore(tmp_path)
    profile = voices.create("Mine", consent=True, license="My own voice")
    tone = 0.2 * np.sin(np.linspace(0, 4000, 24000 * 6)).astype(np.float32)
    voices.add_sample_audio(profile.id, tone, "neutral", "bn", "আমি গল্প বলি।")
    segment, = plan("pocket-tts", "Hello there.", voices, voice_id=profile.id)
    assert not segment.error and segment.sample == "neutral/bn"
    assert not segment.warnings          # no transcript is read, so no warning about its language
    missing, = plan("pocket-tts", "Hello there.", voices)
    assert "Choose a voice" in missing.error


def test_pocket_ready_made_voices_need_no_voice_profile():
    segment, = plan("pocket-tts-voices", "Hello there.", speaker="en:Vera")
    assert segment.speaker == "Vera" and not segment.error
    files = " ".join(VOICE_FILES)
    assert "cosette" not in files and "jean" not in files       # non-commercial recordings


def test_pocket_config_points_at_the_model_folder():
    pocket_tts = pytest.importorskip("pocket_tts")
    packaged = (Path(pocket_tts.__file__).parent / "config" / "english.yaml").read_text(encoding="utf-8")
    out = local_config(packaged, Path("/models/x y") / FOLDER)
    assert "hf://" not in out
    for name in MODEL_FILES[:2]:
        assert f'"/models/x y/{name}"' in out
    with pytest.raises(EngineError):
        local_config("weights_path: hf://someone/else/file-without-revision", Path("/m"))


def test_both_families_are_registered():
    for model_id in ("kokoro", "pocket-tts", "pocket-tts-voices"):
        engine = create_engine(ModelInfo(id=model_id, family=CATALOG_BY_ID[model_id].family, path=Path("/none"),
                                         languages=CATALOG_BY_ID[model_id].languages, config=CATALOG_BY_ID[model_id].config))
        assert engine.caps.cloning is (model_id == "pocket-tts")
