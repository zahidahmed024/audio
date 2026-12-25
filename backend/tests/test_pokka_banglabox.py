"""Pokka and BanglaBox: catalog, text form, adapter merge and voice handling, without the real weights."""

import json
from pathlib import Path

import numpy as np
import pytest

from app import audio_utils
from app.engines import EngineManager, create_engine
from app.engines.base import EngineError, ModelInfo, SynthRequest, VoiceRef
from app.engines.chatterbox import (BANGLA, BANGLA_ADAPTER, BANGLA_ADAPTER_CONFIG, BANGLA_BASE, BANGLA_MERGED,
                                    clean_bangla, merge_bangla)
from app.models_registry import CATALOG_BY_ID, InstalledModel
from app.render import Renderer, RenderOptions
from app.script_parser import parse
from app.voices import VoiceStore


def engine(entry_id, path=Path("/none")):
    e = CATALOG_BY_ID[entry_id]
    return create_engine(ModelInfo(id=e.id, family=e.family, path=path, languages=e.languages, config=e.config))


@pytest.mark.parametrize("entry_id, text", [("pokka", "আমি গল্প বলি।\nनमस्ते दोस्तों।\nHello there."),
                                            ("banglabox", "আমি গল্প বলি।")])
def test_plans_with_one_sample_in_any_language(tmp_path, entry_id, text):
    e = CATALOG_BY_ID[entry_id]
    model = InstalledModel(id=e.id, repo=e.repo, name=e.name, family=e.family, languages=e.languages,
                           license=e.license, commercial=e.commercial, path="none", config=e.config, status="ready")

    class OneModel:
        def engine_for(self, lang, override=None):
            return model if lang in model.languages else None

    voices = VoiceStore(tmp_path)
    profile = voices.create("Mine", consent=True, license="My own voice")
    tone = 0.2 * np.sin(np.linspace(0, 4000, 24000 * 6)).astype(np.float32)
    voices.add_sample_audio(profile.id, tone, "neutral", "en", "Hello.")
    renderer = Renderer(OneModel(), EngineManager(lambda: "cpu"), voices)
    for plan in renderer.plan(parse(text), RenderOptions(voice_id=profile.id)):
        assert plan.sample == "neutral/en" and not plan.error and not plan.warnings
    assert "Choose a voice" in renderer.plan(parse("আমি গল্প বলি।"), RenderOptions())[0].error


def test_bangla_text_form():
    assert clean_bangla("হ্যাঁ, আমি যাই।") == "হ্যাঁ আমি যাই।."
    assert clean_bangla("\u09af\u09bc\u09a1\u09bc\u09a2\u09bc") == "\u09df\u09dc\u09dd."
    assert clean_bangla("কেন?") == "কেন?"


def test_banglabox_reports_letters_it_cannot_read(tmp_path):
    vocab = tmp_path / BANGLA["vocab"]
    vocab.parent.mkdir(parents=True)
    vocab.write_text(json.dumps({"model": {"vocab": {"\u09df": 1, "ক": 2, ".": 3}}}))
    assert engine("banglabox", tmp_path).unknown_chars("ক\u09af\u09bc ज") == {"ज"}


def _write_adapter(folder, tensors, **config):
    from safetensors.torch import save_file

    for file in (BANGLA_BASE, BANGLA_ADAPTER):
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(folder / BANGLA_ADAPTER))
    (folder / BANGLA_ADAPTER_CONFIG).write_text(json.dumps({"lora_alpha": 4, "r": 2, **config}))


def test_adapter_is_merged_into_the_base(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    a, b = torch.rand(2, 3), torch.rand(4, 2)
    _write_adapter(tmp_path, {"base_model.model.q.lora_A.weight": a, "base_model.model.q.lora_B.weight": b,
                              "base_model.model.text_emb.weight": torch.ones(5, 3)})
    save_file({"q.weight": torch.ones(4, 3), "norm.weight": torch.ones(3), "text_emb.weight": torch.zeros(2, 3)},
              str(tmp_path / BANGLA_BASE))
    merge_bangla(tmp_path)
    out = load_file(str(tmp_path / BANGLA_MERGED))
    assert torch.allclose(out["q.weight"].float(), 1 + 2 * (b @ a), atol=2e-3)
    assert out["text_emb.weight"].shape == (5, 3) and out["norm.weight"].dtype == torch.float16
    assert not (tmp_path / BANGLA_BASE).exists() and not (tmp_path / BANGLA_ADAPTER).exists()
    merge_bangla(tmp_path)      # already merged: nothing to do


def test_a_foreign_adapter_is_refused_and_files_are_kept(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    _write_adapter(tmp_path, {"base_model.model.other.lora_A.weight": torch.rand(2, 3)})
    save_file({"q.weight": torch.ones(4, 3)}, str(tmp_path / BANGLA_BASE))
    with pytest.raises(ValueError, match="does not fit"):
        merge_bangla(tmp_path)
    assert (tmp_path / BANGLA_BASE).exists() and not (tmp_path / BANGLA_MERGED).exists()


def test_pokka_retries_a_take_that_ran_on(tmp_path):
    path = tmp_path / "s.wav"
    audio_utils.write(0.2 * np.sin(np.linspace(0, 4000, 24000 * 6)).astype(np.float32), 24000, path)
    pokka = engine("pokka")
    seeds = []

    class Net:
        def encode_voice(self, wav, max_seconds, sample_rate):
            seeds.append("voice")
            return np.zeros((1, 32), np.float32)

        def generate(self, text, lang, voice, seed):
            seeds.append(seed)
            return np.ones(2400, np.float32), {"chunks": [{"hit_cap": len(seeds) < 3}]}

    pokka.net = Net()
    ref = VoiceRef(path, "", "bn", "neutral")
    out = pokka.synthesize(SynthRequest("Hello.", "en", "happy", ref))
    assert seeds[2] == seeds[1] + 1 and len(seeds) == 3 and not out.emotion_applied
    pokka.synthesize(SynthRequest("Hello.", "en", "neutral", ref))
    assert seeds.count("voice") == 1


def test_pokka_never_downloads_by_itself(tmp_path):
    pytest.importorskip("pokka")
    with pytest.raises(EngineError, match="Install it again"):
        engine("pokka", tmp_path).load("cpu")
