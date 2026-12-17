"""Voice library and commercial-use checks: licence rules, the catalog, building samples from takes,
reading SUBESCO-style archives and parquet files, adding voices, and render-time licence checks.
No network and no models: remote files are local fixtures and the Hub is faked."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from app.config import Settings
from app.credits import credits_for
from app.engines.base import EngineError
from app.licences import allowed_in_library, display_name, licence_status
from app.models_registry import InstalledModel
from app.voice_library import VoiceLibrary, load_catalog, suggest_names
from app.voice_library.build import SR, Take, join_takes, quality
from app.voice_library.catalog import CATALOG_PATH, Source
from app.voice_library.fetch import Budget, FetchError, fetch_parquet, fetch_subesco
from app.voices import SAMPLE_SR, VoiceStore

RNG = np.random.default_rng(11)


def _speech(seconds: float, sr: int = SR, level: float = 0.2, f0: float = 140.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t) ** 2
    x = level * tone * env / np.max(np.abs(tone)) + RNG.normal(0, 1e-4, len(t))
    return x.astype(np.float32)


def _wav_bytes(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class LocalRemote:
    def __init__(self, root: Path):
        self.root = root

    def glob(self, pattern: str) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.glob(pattern))

    def size(self, path: str) -> int:
        return (self.root / path).stat().st_size

    def open(self, path: str, streaming: bool = False):
        return open(self.root / path, "rb")


class FakeHub:
    def __init__(self, licence="cc-by-4.0", gated_ok=True):
        self.licence, self.gated_ok = licence, gated_ok

    def licences(self, repo):
        return [self.licence] if self.licence else []

    def check_access(self, repo):
        if not self.gated_ok:
            raise FetchError("needs access")


class NoModels:
    def get(self, model_id):
        return None


def _never() -> bool:
    return False


# -- licences and catalog -------------------------------------------------------------------------
@pytest.mark.parametrize("text, status", [
    ("CC BY 4.0", "commercial"), ("CC-BY-4.0", "commercial"), ("cc0-1.0", "commercial"),
    ("Public domain", "commercial"), ("Apache-2.0", "commercial"), ("My own voice", "commercial"),
    ("CC BY-SA 4.0", "share-alike"), ("cc-by-sa-4.0", "share-alike"),
    ("CC BY-NC 4.0", "restricted"), ("CC BY-ND 4.0", "restricted"), ("CC-BY-NC-SA-4.0", "restricted"),
    ("IndicTTS licence (commercial use not confirmed)", "unconfirmed"), (None, "unconfirmed"), ("", "unconfirmed"),
])
def test_licence_status(text, status):
    assert licence_status(text) == status


def test_library_allows_only_commercial_without_share_alike():
    assert allowed_in_library("CC-BY-4.0") and allowed_in_library("CC0-1.0")
    assert not allowed_in_library("CC-BY-SA-4.0") and not allowed_in_library("CC-BY-NC-4.0")
    assert display_name("CC-BY-SA-4.0") == "CC BY-SA 4.0"


def test_shipped_catalog_offers_only_allowed_licences():
    cat = load_catalog()
    assert {"subesco", "hifi-tts", "libritts-r", "rasa-bn", "rasa-hi"} <= {s.id for s in cat.values() if s.enabled}
    for s in cat.values():
        assert not s.enabled or allowed_in_library(s.licence)
        assert s.enabled or s.disabled_reason


def test_catalog_disables_share_alike_entries(tmp_path):
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    sa = dict(data["sources"][0], id="sa-test", licence="CC-BY-SA-4.0")
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"sources": [data["sources"][0], sa]}), encoding="utf-8")
    cat = load_catalog(p)
    assert cat["subesco"].enabled
    assert not cat["sa-test"].enabled and "Share-alike" in cat["sa-test"].disabled_reason


# -- building samples -----------------------------------------------------------------------------
def test_join_takes_reaches_target_and_joins_text():
    takes = [Take(_speech(2.5, 16000), 16000, "one"), Take(_speech(2.5, 16000), 16000, ""),
             Take(_speech(2.5, 16000), 16000, "two."), Take(_speech(2.5, 16000), 16000, "three")]
    audio, text = join_takes(takes, "en")
    assert text == "one. two. three."                      # the take without text is skipped
    assert 6.0 <= len(audio) / SR <= 14.0
    assert join_takes([Take(_speech(2.0), SR, "short")], "bn") is None
    _, bn = join_takes([Take(_speech(3.5), SR, "এক"), Take(_speech(3.5), SR, "দুই।")], "bn")
    assert bn == "এক। দুই।"


def _talk(words: int = 5) -> np.ndarray:
    """Speech with short pauses between words, like a real sentence."""
    gap = RNG.normal(0, 1e-4, int(0.25 * SR)).astype(np.float32)
    return np.concatenate([np.concatenate([_speech(1.1), gap]) for _ in range(words)])


def test_quality_flags_noise_and_clipping():
    clean_score, _, clean_notes = quality(_talk())
    noisy = _talk() + RNG.normal(0, 0.03, len(_talk())).astype(np.float32)
    noisy_score, _, noisy_notes = quality(noisy)
    clipped = np.clip(_talk() * 8, -1, 1)
    clip_score, _, clip_notes = quality(clipped)
    assert clean_score > noisy_score and "Some background noise" in noisy_notes
    assert "Clipped in places" in clip_notes and clip_score < clean_score and not clean_notes


# -- SUBESCO-style archive ------------------------------------------------------------------------
SUB_PLAN = {"neutral": ["NEUTRAL", [1, 2]], "happy": ["HAPPY", [2, 1]]}


def _subesco_source() -> Source:
    base = load_catalog()["subesco"]
    params = dict(base.params, file="subesco.tar.gz", plan=SUB_PLAN, budget_mb=50)
    return base.model_copy(update={"params": params, "moods": ["neutral", "happy"]})


def _subesco_archive(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "subesco.tar.gz"
    lengths = {1: 3.0, 2: 3.5, 3: 4.5}                       # take 2 has the median length
    with tarfile.open(path, "w:gz") as tar:
        def add(name: str, data: bytes):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        for sex, actor, f0 in (("F", "01", 220.0), ("M", "02", 120.0)):
            for code in ("NEUTRAL", "HAPPY", "SAD"):
                for sentence in (1, 2, 3):
                    for take, seconds in lengths.items():
                        add(f"SUBESCO/{sex}_{actor}_NAME_S_{sentence}_{code}_{take}.wav",
                            _wav_bytes(_speech(seconds, 16000, f0=f0), 16000))
                    loud = np.clip(_speech(3.5, 16000, f0=f0) * 10, -1, 1)
                    add(f"SUBESCO/{sex}_{actor}_NAME_S_{sentence}_{code}_4.wav", _wav_bytes(loud, 16000))
        add("../escape.wav", b"not audio")
        add("SUBESCO/readme.txt", b"hello")
    return path


def test_subesco_reads_planned_takes_and_picks_typical_ones(tmp_path):
    _subesco_archive(tmp_path)
    speakers = fetch_subesco(_subesco_source(), LocalRemote(tmp_path), tmp_path / "work", lambda d, t: None,
                             _never, Budget(50 * 1024 * 1024))
    assert [(s.key, s.gender, s.label) for s in speakers] == [
        ("f01", "female", "SUBESCO female 01"), ("m02", "male", "SUBESCO male 02")]
    sp = speakers[0]
    assert set(sp.moods) == {"neutral", "happy"}             # SAD is not in the plan
    assert [round(len(t.audio) / t.sr, 2) for t in sp.moods["neutral"]] == [3.5, 3.5]
    sentences = _subesco_source().params["sentences"]
    assert [t.text for t in sp.moods["happy"]] == [sentences["2"], sentences["1"]]
    assert not (tmp_path / "escape.wav").exists() and not (tmp_path.parent / "escape.wav").exists()


def test_subesco_stops_at_byte_budget(tmp_path):
    _subesco_archive(tmp_path)
    with pytest.raises(FetchError, match="limit"):
        fetch_subesco(_subesco_source(), LocalRemote(tmp_path), tmp_path / "work", lambda d, t: None, _never,
                      Budget(20_000))


# -- parquet --------------------------------------------------------------------------------------
def _parquet_source(**params) -> Source:
    base = load_catalog()["hifi-tts"]
    p = {"files": ["data/*.parquet"], "speaker_column": "speaker", "text_column": "text",
         "duration_column": "duration", "audio_column": "audio", "budget_mb": 50, "max_speakers": 10, **params}
    return base.model_copy(update={"params": p})


def _parquet_file(root: Path) -> None:
    rows = []
    for speaker, n, f0 in (("92", 4, 120.0), ("6097", 4, 210.0), ("11", 1, 150.0)):
        for i in range(n):
            rows.append({"speaker": speaker, "text": f"Sentence {i} by {speaker}.", "duration": 3.5,
                         "audio": {"bytes": _wav_bytes(_speech(3.5, 44100, f0=f0), 44100), "path": f"{i}.wav"}})
    (root / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / "dev.parquet", row_group_size=4)


def test_parquet_groups_by_speaker_and_skips_thin_ones(tmp_path):
    _parquet_file(tmp_path)
    speakers = fetch_parquet(_parquet_source(), LocalRemote(tmp_path), tmp_path / "w", lambda d, t: None, _never,
                             Budget(50 * 1024 * 1024))
    assert sorted(s.dataset_speaker for s in speakers) == ["6097", "92"]   # speaker 11 has only 3.5 s
    sp = next(s for s in speakers if s.dataset_speaker == "92")
    assert sp.key == "92" and sp.label == "Hi-Fi TTS speaker 92" and sp.gender is None
    assert len(sp.moods["neutral"]) >= 2 and all(t.sr == SR and t.text for t in sp.moods["neutral"])


def test_parquet_respects_speaker_cap_and_budget(tmp_path):
    _parquet_file(tmp_path)
    one = fetch_parquet(_parquet_source(max_speakers=1), LocalRemote(tmp_path), tmp_path / "w", lambda d, t: None,
                        _never, Budget(50 * 1024 * 1024))
    assert len(one) == 1
    with pytest.raises(FetchError):
        fetch_parquet(_parquet_source(), LocalRemote(tmp_path), tmp_path / "w", lambda d, t: None, _never,
                      Budget(60_000))


# -- the library ----------------------------------------------------------------------------------
def _library(tmp_path) -> VoiceLibrary:
    _subesco_archive(tmp_path / "remote")
    return VoiceLibrary(tmp_path / "lib", catalog={"subesco": _subesco_source()})


def _fetch(lib: VoiceLibrary, voices: VoiceStore, hub=None) -> dict:
    task = lib.fetch_task("subesco", NoModels(), None, voices, hub=hub or FakeHub(),
                          remote_factory=lambda repo: LocalRemote(lib.root.parent / "remote"))
    return task(lambda d, t: None, _never)


def test_fetch_builds_index_and_add_copies_voice(tmp_path):
    lib, voices = _library(tmp_path), VoiceStore(tmp_path / "voices")
    result = _fetch(lib, voices)
    assert result["speakers"] == 2
    idx = lib.index("subesco")
    assert idx.licence_checked and idx.hf_licence == ["cc-by-4.0"]
    sp = idx.speakers[0]
    assert sp.gender == "female" and not sp.gender_estimated and sp.pitch_hz and sp.pitch_hz > 165
    assert {c.mood for c in sp.clips} == {"neutral", "happy"}
    path, clip, _ = lib.clip("subesco", sp.id, "happy")
    assert path.exists() and 6.0 <= clip.duration <= 14.0
    assert not list(lib.root.glob(".*"))                      # work folders are gone

    with pytest.raises(Exception, match="permission"):
        lib.add_voice("subesco", sp.id, "Ritu", False, voices)
    v = lib.add_voice("subesco", sp.id, "Ritu", True, voices, moods=["neutral"])
    assert v.engine == "indic-mio" and v.license == "CC BY 4.0" and v.description == "Female, Bangla (Bangladesh)"
    assert v.library.source == "subesco" and v.library.speaker == "f01"
    assert v.source.startswith("Clips from SUBESCO")
    assert [(s.emotion, s.lang) for s in v.samples] == [("neutral", "bn")]
    assert licence_status(v.license) == "commercial"

    lib.remove("subesco")
    assert lib.index("subesco") is None and voices.get(v.id).samples   # the added voice keeps its copy


def test_fetch_refuses_licence_change_and_keeps_old_index(tmp_path):
    lib, voices = _library(tmp_path), VoiceStore(tmp_path / "voices")
    _fetch(lib, voices)
    with pytest.raises(EngineError, match="now shows cc-by-sa-4.0"):
        _fetch(lib, voices, hub=FakeHub("cc-by-sa-4.0"))
    assert lib.index("subesco") is not None


def test_disabled_source_is_not_fetched(tmp_path):
    src = _subesco_source().model_copy(update={"enabled": False, "disabled_reason": "Not offered."})
    lib = VoiceLibrary(tmp_path / "lib", catalog={"subesco": src})
    with pytest.raises(ValueError, match="Not offered"):
        lib.fetch_task("subesco", NoModels(), None, VoiceStore(tmp_path / "v"))


def test_suggested_names_avoid_taken_ones():
    from app.voice_library.library import LibrarySpeaker

    sps = [LibrarySpeaker(id=f"f0{i}", label="x", dataset_speaker="x", lang="bn", gender="female", pitch_hz=200,
                          quality=90, clips=[]) for i in range(2)]
    names = suggest_names(sps, {"Ritu", "nusrat"})
    assert names == {"f00": "Sumaiya", "f01": "Tania"}


# -- render checks: commercial use and the engine pin -------------------------------------------
def _models():
    mio = InstalledModel(id="indic-mio", repo="SPRINGLab/Indic-Mio", name="Indic-Mio", family="mio",
                         languages=["bn", "hi", "en"], path="x", status="ready", license="apache-2.0", commercial=True)
    nc = InstalledModel(id="nc-mio", repo="x/nc", name="NC Mio", family="mio", languages=["bn", "hi", "en"],
                        path="x", status="ready", license="cc-by-nc-4.0", commercial=False)
    return {"indic-mio": mio, "nc-mio": nc}


class Models:
    def __init__(self, default="indic-mio"):
        self.models, self.default = _models(), default

    def get(self, model_id):
        return self.models.get(model_id)

    def engine_for(self, lang, override=None):
        return self.models[override or self.default]


def _voice(tmp_path, license=None, engine=None) -> tuple[VoiceStore, str]:
    store = VoiceStore(tmp_path / "voices")
    v = store.create("Test", True, license=license, engine=engine)
    store.add_sample_audio(v.id, _speech(6, SAMPLE_SR), "neutral", "bn", "আজ ভালো দিন।")
    return store, v.id


def _plan(store, voice_id, registry, commercial_only=True, engines=None):
    from app.render import Renderer, RenderOptions
    from app.script_parser import parse

    r = Renderer(registry, manager=None, voices=store)
    opts = RenderOptions(voice_id=voice_id, engines=engines or {})
    seg = [s for s in parse("[bn] আজ ভালো দিন।") if s.kind == "speech"][0]
    return r._plan_one(seg, opts, Settings(commercial_only=commercial_only), r._profile(opts)).plan


def test_commercial_only_blocks_unlabelled_and_restricted_voices(tmp_path):
    store, vid = _voice(tmp_path)
    assert "no licence that allows commercial use" in _plan(store, vid, Models()).error
    assert _plan(store, vid, Models(), commercial_only=False).error is None
    store.update_voice(vid, license="CC BY-NC 4.0")
    assert "does not allow commercial use" in _plan(store, vid, Models()).error
    store.update_voice(vid, license="My own voice")
    assert _plan(store, vid, Models()).error is None


def test_share_alike_voice_warns_and_non_commercial_model_blocks(tmp_path):
    store, vid = _voice(tmp_path, license="CC BY-SA 4.0")
    plan = _plan(store, vid, Models())
    assert plan.error is None and any("share-alike" in w for w in plan.warnings)
    store.update_voice(vid, license="CC BY 4.0")
    assert "non-commercial use only" in _plan(store, vid, Models(default="nc-mio")).error


def test_engine_pin_overrides_language_default(tmp_path):
    store, vid = _voice(tmp_path, license="CC BY 4.0", engine="indic-mio")
    plan = _plan(store, vid, Models(default="nc-mio"), engines={"bn": "nc-mio"})
    assert plan.error is None and plan.model_id == "indic-mio"
    store.update_voice(vid, engine="missing-model")
    assert "Install it on the Models page" in _plan(store, vid, Models()).error


def test_credits_list_voice_and_models(tmp_path):
    store, vid = _voice(tmp_path, license="CC BY 4.0")
    store.update_voice(vid, source="Clips from SUBESCO")
    entries = credits_for(["indic-mio", "indic-mio", None], True, store.get(vid), Models())
    assert [e["kind"] for e in entries] == ["voice", "model"]
    assert entries[0]["line"] == "Voice: Test. Clips from SUBESCO CC BY 4.0"
    assert entries[1]["status"] == "commercial"
    assert credits_for(["indic-mio"], False, store.get(vid), Models())[0]["kind"] == "model"
