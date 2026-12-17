"""The voice library: fetched candidate voices, stored per source, ready to hear and add.

Layout under data/voice_library/<source id>/:
  index.json                    speakers, clips, measurements and when the licence was checked
  clips/<speaker>/<mood>.wav    24 kHz samples, normalized like voice samples

A fetch builds into a new folder and swaps it in when it succeeds, so a failed fetch leaves the last
good one in place. Voices added from the library are copies; removing a source never touches them.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

from .. import audio_utils
from ..config import LIBRARY_DIR
from ..engines import EngineManager
from ..engines.base import EngineError
from ..models_registry import Registry
from ..voices import LibraryRef, VoiceError, VoiceProfile, VoiceStore
from . import build
from .catalog import Source, load_catalog
from .fetch import ADAPTERS, MB, Budget, FetchCancelled, FetchError, HfRemote, HubClient, Remote, check_licence

CACHE_LIMIT_MB = 500
MIO_ID = "indic-mio"
SPEAKER_MODEL_ID = "wespeaker-resnet34"
SAME_VOICE_AT = 0.5             # voice-print similarity worth showing as "sounds like"
LANG_NAMES = {"bn": "Bangla", "hi": "Hindi", "en": "English"}

# Suggested names for new voices: common first names, by language and gender.
NAMES = {
    ("bn", "female"): ["Ritu", "Sumaiya", "Tania", "Lamia", "Sadia", "Rumana", "Nabila", "Puja", "Shapla", "Mou",
                       "Tasnim", "Jui"],
    ("bn", "male"): ["Arman", "Sajid", "Tanim", "Mahir", "Rubel", "Shuvo", "Tareq", "Mamun", "Shohel", "Rony",
                     "Biplob", "Hasan"],
    ("hi", "female"): ["Ananya", "Priya", "Kavya", "Meera", "Isha", "Pooja", "Neha", "Divya"],
    ("hi", "male"): ["Arjun", "Rohan", "Vikram", "Kabir", "Aditya", "Karan", "Nikhil", "Varun"],
    ("en", "female"): ["Emma", "Grace", "Olivia", "Hannah", "Lucy", "Clara", "Alice", "Ruth", "Ivy", "Nora",
                       "Ella", "Maya"],
    ("en", "male"): ["James", "Oliver", "Henry", "Samuel", "Thomas", "Leo", "Owen", "Peter", "Hugo", "Felix",
                     "Simon", "Adam"],
}


class LibraryError(ValueError):
    pass


class MoodClip(BaseModel):
    mood: str
    duration: float
    transcript: str
    sha256: str
    quality: int
    snr_db: float
    notes: list[str] = Field(default_factory=list)


class SoundsLike(BaseModel):
    voice_id: str
    name: str
    similarity: float


class LibrarySpeaker(BaseModel):
    id: str
    label: str
    dataset_speaker: str
    lang: str
    gender: str | None
    gender_estimated: bool = False
    pitch_hz: float | None
    quality: int
    notes: list[str] = Field(default_factory=list)
    clips: list[MoodClip]
    sounds_like: SoundsLike | None = None


class SourceIndex(BaseModel):
    source: str
    fetched_at: str
    licence_checked: str              # date the Hugging Face card was compared with the catalog
    hf_licence: list[str]
    mb_read: float
    speakers: list[LibrarySpeaker]
    notes: list[str] = Field(default_factory=list)


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class VoiceLibrary:
    def __init__(self, root: Path = LIBRARY_DIR, catalog: dict[str, Source] | None = None):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog = catalog if catalog is not None else load_catalog()
        self.jobs: dict[str, str] = {}          # source id -> id of its last fetch job
        self._lock = threading.Lock()

    # -- lookups -----------------------------------------------------------------------------------
    def source(self, source_id: str) -> Source:
        src = self.catalog.get(source_id)
        if src is None:
            raise LibraryError("Unknown voice source.")
        return src

    def _dir(self, source_id: str) -> Path:
        return self.root / self.source(source_id).id

    def index(self, source_id: str) -> SourceIndex | None:
        p = self._dir(source_id) / "index.json"
        if not p.exists():
            return None
        try:
            return SourceIndex.model_validate_json(p.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def speaker(self, source_id: str, speaker_id: str) -> tuple[SourceIndex, LibrarySpeaker]:
        idx = self.index(source_id)
        if idx is None:
            raise LibraryError("Fetch this source first.")
        for sp in idx.speakers:
            if sp.id == speaker_id:
                return idx, sp
        raise LibraryError("Unknown speaker.")

    def clip(self, source_id: str, speaker_id: str, mood: str | None = None) -> tuple[Path, MoodClip, LibrarySpeaker]:
        """A speaker's sample for a mood; without a mood, the neutral one (or the first)."""
        _, sp = self.speaker(source_id, speaker_id)
        clips = {c.mood: c for c in sp.clips}
        c = clips.get(mood) if mood else (clips.get("neutral") or sp.clips[0])
        if c is None:
            raise LibraryError(f"{sp.label} has no {mood} sample.")
        return self._dir(source_id) / "clips" / sp.id / f"{c.mood}.wav", c, sp

    def cache_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def remove(self, source_id: str) -> None:
        d = self._dir(source_id)
        with self._lock:
            if d.exists():
                shutil.rmtree(d)

    # -- fetching ----------------------------------------------------------------------------------
    def fetch_task(self, source_id: str, registry: Registry, manager: EngineManager, voices: VoiceStore,
                   hub: HubClient | None = None, remote_factory: Callable[[str], Remote] = HfRemote
                   ) -> Callable[[Callable[[int, int], None], Callable[[], bool]], dict]:
        src = self.source(source_id)
        if not src.enabled:
            raise LibraryError(src.disabled_reason or "This source is not offered.")
        used_mb = self.cache_bytes() / MB
        if used_mb >= CACHE_LIMIT_MB:
            raise LibraryError(f"The library uses {used_mb:.0f} MB of its {CACHE_LIMIT_MB} MB. "
                               "Remove a source you no longer need, then fetch again.")
        hub = hub or HubClient()
        speaker_model = registry.get(SPEAKER_MODEL_ID)
        speaker_model = speaker_model if speaker_model and speaker_model.status == "ready" else None

        def run(progress: Callable[[int, int], None], cancelled: Callable[[], bool]) -> dict:
            def step(pct: float) -> None:
                progress(int(pct), 100)

            step(1)
            budget = Budget(int(src.params.get("budget_mb", 500)) * MB)
            new = self.root / f".{src.id}.new"
            work = self.root / f".{src.id}.takes"
            for d in (new, work):
                shutil.rmtree(d, ignore_errors=True)
            try:
                hf_licence = check_licence(src, hub)
                if src.access == "gated":
                    hub.check_access(src.repo)
                takes = ADAPTERS[src.kind](src, remote_factory(src.repo), work,
                                           lambda done, total: step(2 + 78 * done / max(total, 1)), cancelled, budget)
                speakers = self._build(src, takes, new, lambda f: step(80 + 15 * f), cancelled)
                shutil.rmtree(work, ignore_errors=True)
                notes: list[str] = []
                if speaker_model:
                    self._voiceprints(new, speakers, voices, manager, speaker_model)
                else:
                    notes.append("Install WeSpeaker on the Models page to see which of your voices each one "
                                 "sounds like.")
                step(99)
                idx = SourceIndex(source=src.id, fetched_at=_now(), licence_checked=_today(), hf_licence=hf_licence,
                                  mb_read=round(budget.used / MB, 1), speakers=speakers, notes=notes)
                (new / "index.json").write_text(idx.model_dump_json(indent=2), encoding="utf-8")
                with self._lock:
                    final = self.root / src.id
                    shutil.rmtree(final, ignore_errors=True)
                    new.rename(final)
            except FetchError as exc:          # includes FetchCancelled
                raise EngineError(str(exc)) from exc
            finally:
                shutil.rmtree(work, ignore_errors=True)
                shutil.rmtree(new, ignore_errors=True)
            step(100)
            return {"source": src.id, "speakers": len(speakers), "mb_read": idx.mb_read}

        return run

    def _build(self, src: Source, takes: list[build.SpeakerTakes], out: Path, step: Callable[[float], None],
               cancelled: Callable[[], bool]) -> list[LibrarySpeaker]:
        speakers: list[LibrarySpeaker] = []
        for k, sp in enumerate(takes):
            if cancelled():
                raise FetchCancelled("Fetch was cancelled.")
            folder = out / "clips" / sp.key
            clips: list[MoodClip] = []
            neutral = None
            for mood in src.moods:
                joined = build.join_takes(sp.moods.get(mood, []), sp.lang)
                if joined is None:
                    continue
                audio, transcript = joined
                path = folder / f"{mood}.wav"
                audio_utils.write(audio, build.SR, path)
                score, snr, notes = build.quality(audio)
                clips.append(MoodClip(
                    mood=mood, duration=round(len(audio) / build.SR, 2), transcript=transcript,
                    sha256=hashlib.sha256(path.read_bytes() + transcript.encode()).hexdigest(),
                    quality=score, snr_db=snr, notes=notes))
                if mood == "neutral" or neutral is None:
                    neutral = audio
            step((k + 1) / max(len(takes), 1))
            if not clips or neutral is None:
                continue
            pitch = build.pitch_hz(neutral)
            gender, estimated = sp.gender, False
            if gender is None:
                gender, estimated = build.guess_gender(pitch), True
            mood_notes = sorted({n for c in clips for n in c.notes})
            speakers.append(LibrarySpeaker(
                id=sp.key, label=sp.label, dataset_speaker=sp.dataset_speaker, lang=sp.lang, gender=gender,
                gender_estimated=estimated and gender is not None, pitch_hz=pitch,
                quality=int(round(sum(c.quality for c in clips) / len(clips))), notes=mood_notes, clips=clips))
        if not speakers:
            raise FetchError("No usable voices were found in this source.")
        return speakers

    def _voiceprints(self, folder: Path, speakers: list[LibrarySpeaker], voices: VoiceStore, manager: EngineManager,
                     speaker_model) -> None:
        """Mark speakers that sound like one of the user's voices (often the same person)."""
        from ..lab_models import SPEAKER_SR, SpeakerEncoder

        mine: list[tuple[VoiceProfile, Path]] = []
        for v in voices.list():
            sample = next((s for s in v.samples if s.emotion == "neutral"), v.samples[0] if v.samples else None)
            if sample is not None:
                mine.append((v, voices.sample_path(v.id, sample.id)))
        if not mine:
            return

        def load16(path: Path) -> np.ndarray:
            audio, sr = audio_utils.read_wav(path)
            return audio_utils.resample(audio, sr, SPEAKER_SR)

        with manager.use(speaker_model.info(), factory=SpeakerEncoder) as enc:
            theirs = np.stack([enc.embed(load16(p)) for _, p in mine])
            for sp in speakers:
                mood = "neutral" if any(c.mood == "neutral" for c in sp.clips) else sp.clips[0].mood
                e = enc.embed(load16(folder / "clips" / sp.id / f"{mood}.wav"))
                sims = theirs @ e
                best = int(np.argmax(sims))
                if float(sims[best]) >= SAME_VOICE_AT:
                    sp.sounds_like = SoundsLike(voice_id=mine[best][0].id, name=mine[best][0].name,
                                                similarity=round(float(sims[best]), 2))

    # -- adding to the user's voices --------------------------------------------------------------
    def add_voice(self, source_id: str, speaker_id: str, name: str, consent: bool, voices: VoiceStore,
                  moods: list[str] | None = None) -> VoiceProfile:
        src = self.source(source_id)
        if not src.enabled:
            raise LibraryError(src.disabled_reason or "This source is not offered.")
        idx, sp = self.speaker(source_id, speaker_id)
        clips = [c for c in sp.clips if not moods or c.mood in moods]
        if not clips:
            raise LibraryError("Choose at least one mood to add.")
        parts = [sp.gender.capitalize() if sp.gender else None, LANG_NAMES.get(sp.lang, sp.lang)]
        description = ", ".join(x for x in parts if x)
        if src.accent:
            description += f" ({src.accent})"
        profile = voices.create(
            name, consent, description=description, source=src.credit_for(sp.dataset_speaker),
            license=src.licence_name, engine=MIO_ID,
            library=LibraryRef(source=src.id, speaker=sp.id, licence_checked=idx.licence_checked, url=src.home))
        try:
            for c in clips:
                audio, _ = audio_utils.read_wav(self._dir(source_id) / "clips" / sp.id / f"{c.mood}.wav")
                voices.add_sample_audio(profile.id, audio, c.mood, sp.lang, c.transcript)
        except (VoiceError, OSError) as exc:
            voices.delete(profile.id)
            raise LibraryError(f"Could not add the voice: {exc}") from exc
        return voices.get(profile.id)


def suggest_names(speakers: list[LibrarySpeaker], taken: set[str]) -> dict[str, str]:
    """A free first name per speaker, by language and gender, never one already in use."""
    used = {t.lower() for t in taken}
    out: dict[str, str] = {}
    for sp in speakers:
        pool = NAMES.get((sp.lang, sp.gender or "female"), []) + NAMES.get((sp.lang, "male"), [])
        name = next((n for n in pool if n.lower() not in used), None)
        if name:
            used.add(name.lower())
            out[sp.id] = name
    return out
