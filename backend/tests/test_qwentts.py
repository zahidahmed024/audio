"""Qwen3-TTS (GGUF): the ctypes engine against a fake library, and the runtime build's error messages."""

import ctypes as C
from pathlib import Path

import numpy as np
import pytest

from app import audio_utils
from app.engines import create_engine, qwentts
from app.engines.base import EngineError, ModelInfo, SynthRequest, VoiceRef
from app.models_registry import CATALOG_BY_ID, CATALOG_BY_REPO

ENTRY = CATALOG_BY_ID["qwen3-tts"]


def engine(path=Path("/none")):
    return create_engine(ModelInfo(id=ENTRY.id, family=ENTRY.family, path=path, languages=ENTRY.languages, config={}))


class FakeLibrary:
    """Returns `lengths` seconds of audio, one per call, and records what it was asked."""

    def __init__(self, *lengths):
        self.lengths, self.calls, self.extracted, self.freed = list(lengths), [], 0, 0
        self.print_ = (C.c_float * 4)(1, 2, 3, 4)
        self.codes = (C.c_int32 * 32)(*range(32))

    def qt_tts_default_params(self, p):
        p._obj.abi_version = 6

    def qt_extract_voice_ref(self, handle, wav, n, out):
        self.extracted += 1
        v = out._obj
        v.ref_spk_emb, v.ref_spk_dim = C.cast(self.print_, C.POINTER(C.c_float)), 4
        v.ref_codes, v.ref_T, v.num_codebooks = C.cast(self.codes, C.POINTER(C.c_int32)), 2, 16
        return 0

    def qt_voice_ref_free(self, out):
        self.freed += 1

    def qt_synthesize(self, handle, params, out):
        p = params._obj
        self.calls.append((p.text.decode(), p.lang, p.ref_text, p.ref_T, p.seed, p.max_new_tokens))
        n = int(self.lengths.pop(0) * qwentts.SR)
        self.audio = (C.c_float * max(n, 1))()
        out._obj.samples, out._obj.n_samples = C.cast(self.audio, C.POINTER(C.c_float)), n
        return 0

    def qt_audio_free(self, out):
        self.freed += 1

    def qt_last_error(self):
        return b"boom"


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "s.wav"
    audio_utils.write(0.2 * np.sin(np.linspace(0, 4000, 24000 * 6)).astype(np.float32), 24000, path)
    return path


def loaded(*lengths):
    e = engine()
    e.lib, e.handle = FakeLibrary(*lengths), 1
    return e


def test_catalog_entry_is_english_only_and_found_by_repo():
    assert ENTRY.languages == ["en"] and CATALOG_BY_REPO["serveurperso/qwen3-tts-gguf"] is ENTRY


def test_only_an_english_sample_is_given_with_its_transcript(sample):
    e = loaded(1, 1)
    e.synthesize(SynthRequest("Hello there.", "en", "neutral", VoiceRef(sample, "আমি যাই।", "bn", "neutral")))
    e.synthesize(SynthRequest("Hello there.", "en", "happy", VoiceRef(sample, "I am here.", "en", "neutral")))
    bangla, english = e.lib.calls
    assert bangla[1:4] == (b"english", None, 0) and english[1:4] == (b"english", b"I am here.", 2)
    assert e.lib.extracted == 1 and e.lib.freed == 3      # the voice is cached; every buffer is released


def test_a_take_that_ran_on_is_made_again(sample):
    e = loaded(4, 0.8)                                    # 10 letters: the limit is 4 seconds
    out = e.synthesize(SynthRequest("Hello there", "en", "neutral", VoiceRef(sample, "", "bn", "neutral")))
    first, second = e.lib.calls
    assert first[5] == 50 and second[4] == first[4] + 1 and len(out.audio) == int(0.8 * qwentts.SR)


def test_silence_and_errors_are_reported(sample):
    ref = VoiceRef(sample, "", "bn", "neutral")
    with pytest.raises(EngineError, match="no speech"):
        loaded(0, 0, 0).synthesize(SynthRequest("Hello", "en", "neutral", ref))
    e = loaded()
    e.lib.qt_synthesize = lambda *a: -3
    with pytest.raises(EngineError, match="boom"):
        e.synthesize(SynthRequest("Hello", "en", "neutral", ref))
    with pytest.raises(EngineError, match="Install it again"):
        engine().load("cpu")


def test_build_names_the_missing_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(qwentts, "LIBRARY", tmp_path / "no.dylib")
    monkeypatch.setattr(qwentts.shutil, "which", lambda tool: None if tool == "cmake" else "/usr/bin/" + tool)
    with pytest.raises(ValueError, match="needs cmake to build"):
        qwentts.build_runtime()


def test_a_failed_build_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(qwentts, "RUNTIME", tmp_path)
    monkeypatch.setattr(qwentts, "LIBRARY", tmp_path / "libqwen.dylib")
    monkeypatch.setattr(qwentts.shutil, "which", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr(qwentts.subprocess, "run",
                        lambda args, **kw: qwentts.subprocess.CompletedProcess(args, 1, "", "no network"))
    with pytest.raises(ValueError, match="no network"):
        qwentts.build_runtime()
    assert list(tmp_path.iterdir()) == []


def test_a_loaded_model_is_released_when_the_app_exits(tmp_path, monkeypatch):
    lib, freed, hooks = FakeLibrary(), [], []
    lib.qt_init_default_params = lambda p: setattr(p._obj, "abi_version", 6)
    lib.qt_init, lib.qt_free = lambda p: 7, freed.append
    for name in (qwentts.TALKER_FILE, qwentts.CODEC_FILE, "lib"):
        (tmp_path / name).touch()
    monkeypatch.setattr(qwentts, "LIBRARY", tmp_path / "lib")
    monkeypatch.setattr(qwentts, "_open_library", lambda path: lib)
    monkeypatch.setattr(qwentts.atexit, "register", hooks.append)
    monkeypatch.setattr(qwentts.atexit, "unregister", lambda f: f in hooks and hooks.remove(f))
    e = engine(tmp_path)
    e.load("cpu")
    assert len(hooks) == 1
    hooks[0]()
    e.unload()
    assert freed == [7] and hooks == []
