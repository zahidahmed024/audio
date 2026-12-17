"""Voice profiles: recorded reference samples per emotion and language."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import tempfile
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from . import audio_utils
from .config import VOICES_DIR
from .emotions import EMOTIONS
from .engines.base import VoiceRef
from .langdetect import LANGUAGES

SAMPLE_SR = 24000
MIN_SECONDS, MAX_SECONDS, IDEAL_MAX = 2.5, 15.0, 12.0
SCRIPTS: dict[str, dict[str, str]] = json.loads(
    (Path(__file__).parent / "prompts" / "scripts.json").read_text(encoding="utf-8"))


ORIGINALS = "original"          # samples/original/<file>: the untouched audio of an edited sample
IMPORT_MAX_ENTRIES, IMPORT_MAX_BYTES = 40, 60 * 1024 * 1024
SAMPLE_ENTRY_RE = re.compile(r"samples/[A-Za-z0-9_-]{1,40}\.wav")


class VoiceError(ValueError):
    pass


def _clip(text: str | None, limit: int) -> str | None:
    return (text or "").strip()[:limit] or None


class SlotTaken(VoiceError):
    """The mood and language a sample is moved to already has a sample."""


class Sample(BaseModel):
    id: str
    emotion: str
    lang: str
    transcript: str
    file: str
    duration: float
    rms_db: float
    sha256: str
    warnings: list[str] = Field(default_factory=list)
    created: str
    edited: bool = False                          # trimmed or cleaned; the original can be restored


class VoiceSound(BaseModel):
    """Sound settings applied after synthesis: tone (pitch) and a 3-band equalizer."""
    pitch: float = Field(0.0, ge=-6, le=6)        # semitones
    bass: float = Field(0.0, ge=-12, le=12)       # dB, shelf around 110 Hz
    mid: float = Field(0.0, ge=-12, le=12)        # dB, presence around 2.5 kHz
    treble: float = Field(0.0, ge=-12, le=12)     # dB, shelf around 6.5 kHz
    loudness: float = Field(0.0, ge=-6, le=6)     # dB
    keep_character: bool = True                   # keep formants when the pitch changes

    def is_flat(self) -> bool:
        return all(abs(v) < 1e-3 for v in (self.pitch, self.bass, self.mid, self.treble, self.loudness))


class LibraryRef(BaseModel):
    """Where a voice from the voice library came from."""
    source: str                      # catalog source id, e.g. "subesco"
    speaker: str                     # speaker id within the source
    licence_checked: str             # when the source's licence was last confirmed (ISO date)
    url: str | None = None           # the source's page


class VoiceProfile(BaseModel):
    id: str
    name: str
    consent: bool
    consent_at: str
    created: str
    description: str | None = None   # e.g. "Male, Bangla (Bangladesh)"
    source: str | None = None        # where the recordings come from: a link, dataset credit or note
    license: str | None = None       # the terms they may be used under, e.g. "CC BY 4.0" or "My own voice"
    engine: str | None = None        # model id that always reads this voice (library voices: "indic-mio")
    library: LibraryRef | None = None
    sound: VoiceSound = Field(default_factory=VoiceSound)
    samples: list[Sample] = Field(default_factory=list)


class ExportSample(BaseModel):
    emotion: str
    lang: str
    transcript: str = Field(max_length=2000)
    file: str


class VoiceExport(BaseModel):
    """voice.json inside an exported .voice.zip."""
    format: Literal["voice-studio-voice"] = "voice-studio-voice"
    version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=60)
    description: str | None = Field(None, max_length=120)
    source: str | None = Field(None, max_length=400)
    license: str | None = Field(None, max_length=80)
    engine: str | None = Field(None, max_length=60)
    sound: VoiceSound = Field(default_factory=VoiceSound)
    samples: list[ExportSample] = Field(default_factory=list, max_length=40)


def _check_slot(emotion: str, lang: str) -> None:
    if emotion not in EMOTIONS:
        raise VoiceError(f"Unknown emotion '{emotion}'.")
    if lang not in LANGUAGES:
        raise VoiceError(f"Unknown language '{lang}'.")


def _check_transcript(transcript: str) -> str:
    transcript = " ".join(transcript.split())
    if not transcript:
        raise VoiceError("Transcript is required: write exactly what is said, or use Write it for me.")
    return transcript


def _measure(audio: np.ndarray, emotion: str) -> tuple[float, float, list[str]]:
    """Duration, level and warnings of a sample; raises when it cannot be used."""
    duration = len(audio) / SAMPLE_SR
    level = audio_utils.rms_db(audio)
    if duration < MIN_SECONDS:
        raise VoiceError(f"Recording is too short ({duration:.1f} s). Use 5 to 12 seconds of speech.")
    if duration > MAX_SECONDS:
        raise VoiceError(f"Recording is too long ({duration:.1f} s). Keep it between 5 and 12 seconds.")
    if level < -50:
        raise VoiceError("The recording is almost silent.")
    warnings = []
    if duration > IDEAL_MAX:
        warnings.append("Longer than 12 s. Shorter samples (5-12 s) clone better.")
    if duration < 4:
        warnings.append("Short sample. 5-12 s gives better similarity.")
    if level < -38 and emotion != "whisper":
        warnings.append("Quiet recording. Move closer to the microphone.")
    if audio_utils.clip_ratio(audio) > 0.002:
        warnings.append("Recording is clipped (too loud). Move back from the microphone.")
    return duration, level, warnings


def _digest(path: Path, transcript: str) -> str:
    return hashlib.sha256(path.read_bytes() + transcript.encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", value):
        raise VoiceError("Invalid id.")
    return value


class VoiceStore:
    def __init__(self, root: Path = VOICES_DIR):
        self.root = root
        self._lock = threading.RLock()

    def _dir(self, voice_id: str) -> Path:
        return self.root / _safe_id(voice_id)

    def _save(self, profile: VoiceProfile) -> None:
        d = self._dir(profile.id)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "profile.tmp"
        tmp.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(d / "profile.json")

    def list(self) -> list[VoiceProfile]:
        out = []
        for p in sorted(self.root.glob("*/profile.json")):
            try:
                out.append(VoiceProfile.model_validate_json(p.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(out, key=lambda v: v.created)

    def get(self, voice_id: str) -> VoiceProfile:
        p = self._dir(voice_id) / "profile.json"
        if not p.exists():
            raise VoiceError("Voice not found.")
        return VoiceProfile.model_validate_json(p.read_text(encoding="utf-8"))

    def create(self, name: str, consent: bool, description: str | None = None,
               source: str | None = None, license: str | None = None, engine: str | None = None,
               library: LibraryRef | None = None) -> VoiceProfile:
        if not consent:
            raise VoiceError("Confirm that this is your voice, or that you have the speaker's permission.")
        name = name.strip()[:60]
        if not name:
            raise VoiceError("Name is required.")
        now = _now()
        profile = VoiceProfile(id=uuid.uuid4().hex[:12], name=name, consent=True, consent_at=now, created=now,
                               description=description, source=_clip(source, 400), license=_clip(license, 80),
                               engine=_clip(engine, 60), library=library)
        with self._lock:
            self._save(profile)
        return profile

    def rename(self, voice_id: str, name: str) -> VoiceProfile:
        with self._lock:
            profile = self.get(voice_id)
            profile.name = name.strip()[:60] or profile.name
            self._save(profile)
            return profile

    def set_sound(self, voice_id: str, sound: VoiceSound) -> VoiceProfile:
        with self._lock:
            profile = self.get(voice_id)
            profile.sound = sound
            self._save(profile)
            return profile

    def delete(self, voice_id: str) -> None:
        d = self._dir(voice_id)
        if not d.exists():
            raise VoiceError("Voice not found.")
        shutil.rmtree(d)

    def add_sample(self, voice_id: str, source: Path, emotion: str, lang: str, transcript: str) -> Sample:
        try:
            audio = audio_utils.decode(source, SAMPLE_SR)
        except audio_utils.AudioError as exc:
            raise VoiceError(f"Could not read the audio file: {exc}") from exc
        return self.add_sample_audio(voice_id, audio, emotion, lang, transcript)

    def add_sample_audio(self, voice_id: str, audio: np.ndarray, emotion: str, lang: str, transcript: str) -> Sample:
        """Save 24 kHz mono audio as the voice's sample for a mood and language (replacing any)."""
        _check_slot(emotion, lang)
        transcript = _check_transcript(transcript)
        audio = audio_utils.trim_silence(audio.astype(np.float32), SAMPLE_SR)
        duration, level, warnings = _measure(audio, emotion)
        audio = audio_utils.normalize(audio, target_db=-20.0)
        with self._lock:
            profile = self.get(voice_id)
            samples_dir = self._dir(voice_id) / "samples"
            samples_dir.mkdir(parents=True, exist_ok=True)
            for old in [x for x in profile.samples if x.emotion == emotion and x.lang == lang]:
                self._remove_files(voice_id, old)
            filename = f"{emotion}_{lang}.wav"
            audio_utils.write(audio, SAMPLE_SR, samples_dir / filename)
            sample = Sample(
                id=uuid.uuid4().hex[:12], emotion=emotion, lang=lang, transcript=transcript, file=filename,
                duration=round(duration, 2), rms_db=round(level, 1), sha256=_digest(samples_dir / filename, transcript),
                warnings=warnings, created=_now(),
            )
            profile.samples = [x for x in profile.samples if not (x.emotion == emotion and x.lang == lang)]
            profile.samples.append(sample)
            self._save(profile)
        return sample

    # -- editing ----------------------------------------------------------------
    def update_voice(self, voice_id: str, name: str | None = None, description: str | None = None,
                     source: str | None = None, license: str | None = None,
                     engine: str | None = None) -> VoiceProfile:
        """Change a voice's details. None keeps a field; an empty string clears it."""
        with self._lock:
            profile = self.get(voice_id)
            if name is not None:
                profile.name = name.strip()[:60] or profile.name
            if description is not None:
                profile.description = description.strip()[:120] or None
            if source is not None:
                profile.source = _clip(source, 400)
            if license is not None:
                profile.license = _clip(license, 80)
            if engine is not None:
                profile.engine = _clip(engine, 60)
            self._save(profile)
            return profile

    def _find(self, profile: VoiceProfile, sample_id: str) -> Sample:
        for x in profile.samples:
            if x.id == sample_id:
                return x
        raise VoiceError("Sample not found.")

    def _remove_files(self, voice_id: str, sample: Sample) -> None:
        d = self._dir(voice_id) / "samples"
        (d / sample.file).unlink(missing_ok=True)
        (d / ORIGINALS / sample.file).unlink(missing_ok=True)

    def update_sample(self, voice_id: str, sample_id: str, transcript: str | None = None,
                      emotion: str | None = None, lang: str | None = None, replace: bool = False) -> Sample:
        """Change a sample's transcript, mood or language. Moving it onto a filled mood and language
        needs replace=True, which deletes the sample that was there."""
        with self._lock:
            profile = self.get(voice_id)
            sample = self._find(profile, sample_id)
            emotion, lang = emotion or sample.emotion, lang or sample.lang
            _check_slot(emotion, lang)
            if transcript is not None:
                sample.transcript = _check_transcript(transcript)
            if (emotion, lang) != (sample.emotion, sample.lang):
                taken = [x for x in profile.samples if x.emotion == emotion and x.lang == lang and x.id != sample.id]
                if taken and not replace:
                    raise SlotTaken(f"This voice already has a {emotion} sample in {lang}.")
                for old in taken:
                    self._remove_files(voice_id, old)
                profile.samples = [x for x in profile.samples if x not in taken]
                d = self._dir(voice_id) / "samples"
                filename = f"{emotion}_{lang}.wav"
                (d / sample.file).replace(d / filename)
                if (d / ORIGINALS / sample.file).exists():
                    (d / ORIGINALS / sample.file).replace(d / ORIGINALS / filename)
                sample.file, sample.emotion, sample.lang = filename, emotion, lang
            sample.sha256 = _digest(self._dir(voice_id) / "samples" / sample.file, sample.transcript)
            self._save(profile)
            return sample

    def _rewrite(self, voice_id: str, sample_id: str, change) -> Sample:
        """Apply change(audio) to a sample's audio. The first edit keeps the untouched file for reset."""
        with self._lock:
            profile = self.get(voice_id)
            sample = self._find(profile, sample_id)
            d = self._dir(voice_id) / "samples"
            original = d / ORIGINALS / sample.file
            if not original.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(d / sample.file, original)
            audio, _ = audio_utils.read_wav(d / sample.file)
            audio = change(audio)
            duration, level, warnings = _measure(audio, sample.emotion)
            audio_utils.write(audio_utils.normalize(audio, target_db=-20.0), SAMPLE_SR, d / sample.file)
            sample.duration, sample.rms_db, sample.warnings = round(duration, 2), round(level, 1), warnings
            sample.sha256 = _digest(d / sample.file, sample.transcript)
            sample.edited = True
            self._save(profile)
            return sample

    def trim_sample(self, voice_id: str, sample_id: str, start: float, end: float) -> Sample:
        if not 0 <= start < end:
            raise VoiceError("Choose a start before the end.")
        return self._rewrite(voice_id, sample_id, lambda a: a[int(start * SAMPLE_SR): int(end * SAMPLE_SR)])

    def clean_sample(self, voice_id: str, sample_id: str) -> Sample:
        return self._rewrite(voice_id, sample_id, lambda a: audio_utils.clean_recording(a, SAMPLE_SR))

    def reset_sample(self, voice_id: str, sample_id: str) -> Sample:
        with self._lock:
            profile = self.get(voice_id)
            sample = self._find(profile, sample_id)
            d = self._dir(voice_id) / "samples"
            original = d / ORIGINALS / sample.file
            if not original.exists():
                raise VoiceError("This sample has not been edited.")
            original.replace(d / sample.file)
            audio, _ = audio_utils.read_wav(d / sample.file)
            duration, level, warnings = _measure(audio, sample.emotion)
            sample.duration, sample.rms_db, sample.warnings = round(duration, 2), round(level, 1), warnings
            sample.sha256 = _digest(d / sample.file, sample.transcript)
            sample.edited = False
            self._save(profile)
            return sample

    # -- export and import ----------------------------------------------------------
    def export_zip(self, voice_id: str) -> bytes:
        profile = self.get(voice_id)
        manifest = VoiceExport(name=profile.name, description=profile.description, source=profile.source,
                               license=profile.license, engine=profile.engine, sound=profile.sound,
                               samples=[ExportSample(emotion=x.emotion, lang=x.lang, transcript=x.transcript,
                                                     file=f"samples/{x.file}") for x in profile.samples])
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("voice.json", manifest.model_dump_json(indent=2))
            for x in profile.samples:
                z.write(self._dir(voice_id) / "samples" / x.file, f"samples/{x.file}")
        return buf.getvalue()

    def import_zip(self, path: Path, consent: bool) -> VoiceProfile:
        """Make a new voice from an exported file. Every sample is decoded again, so only audio gets in."""
        if not consent:
            raise VoiceError("Confirm that you have the speaker's permission to use this voice.")
        try:
            z = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as exc:
            raise VoiceError("This is not a voice file (.voice.zip).") from exc
        with z:
            infos = z.infolist()
            if len(infos) > IMPORT_MAX_ENTRIES or sum(i.file_size for i in infos) > IMPORT_MAX_BYTES:
                raise VoiceError("The voice file is too large.")
            for info in infos:
                is_link = (info.external_attr >> 16) & 0o170000 == 0o120000
                if is_link or not (info.filename == "voice.json" or SAMPLE_ENTRY_RE.fullmatch(info.filename)):
                    raise VoiceError(f"Unexpected file in the voice file: {info.filename[:80]}")
            try:
                manifest = VoiceExport.model_validate_json(z.read("voice.json"))
            except KeyError as exc:
                raise VoiceError("The voice file has no voice.json.") from exc
            except ValueError as exc:
                raise VoiceError("The voice file's voice.json is not valid.") from exc
            names = {v.name for v in self.list()}
            name = manifest.name if manifest.name not in names else f"{manifest.name} (imported)"
            profile = self.create(name, consent=True, description=manifest.description, source=manifest.source,
                                  license=manifest.license, engine=manifest.engine)
            try:
                self.set_sound(profile.id, manifest.sound)
                with tempfile.TemporaryDirectory() as tmp:
                    for item in manifest.samples:
                        if not SAMPLE_ENTRY_RE.fullmatch(item.file):
                            raise VoiceError(f"Unexpected sample path: {item.file[:80]}")
                        try:
                            data = z.read(item.file)
                        except KeyError as exc:
                            raise VoiceError(f"Missing sample: {item.file}") from exc
                        wav = Path(tmp) / "sample.wav"
                        wav.write_bytes(data)
                        self.add_sample(profile.id, wav, item.emotion, item.lang, item.transcript)
            except Exception:
                self.delete(profile.id)
                raise
        return self.get(profile.id)

    def delete_sample(self, voice_id: str, sample_id: str) -> None:
        with self._lock:
            profile = self.get(voice_id)
            keep = [s for s in profile.samples if s.id != sample_id]
            gone = [s for s in profile.samples if s.id == sample_id]
            if not gone:
                raise VoiceError("Sample not found.")
            profile.samples = keep
            self._remove_files(voice_id, gone[0])
            self._save(profile)

    def sample_path(self, voice_id: str, sample_id: str) -> Path:
        profile = self.get(voice_id)
        for s in profile.samples:
            if s.id == sample_id:
                return self._dir(voice_id) / "samples" / s.file
        raise VoiceError("Sample not found.")

    def pick(self, voice_id: str, emotion: str, lang: str,
             model_langs: list[str] | None = None) -> tuple[Sample, VoiceRef, bool] | None:
        """Best sample for an emotion and language. Returns (sample, ref, emotion_matched).

        A cloning model must be able to read the sample's transcript, so samples in
        a language the model knows (model_langs) come before samples in other
        languages. Order: same emotion and language; same emotion in a model
        language; neutral in the same language; neutral in a model language; any
        sample in a model language; then the same steps in any language.
        """
        profile = self.get(voice_id)
        if not profile.samples:
            return None
        known = set(model_langs or [lang]) | {lang}
        base = {"neutral", "narration"}

        def find(pred):
            hits = [s for s in profile.samples if pred(s)]
            hits.sort(key=lambda s: (s.emotion != "neutral",))
            return hits[0] if hits else None

        choice = (
            find(lambda s: s.emotion == emotion and s.lang == lang)
            or find(lambda s: s.emotion == emotion and s.lang in known)
            or find(lambda s: s.emotion in base and s.lang == lang)
            or find(lambda s: s.emotion in base and s.lang in known)
            or find(lambda s: s.lang == lang)
            or find(lambda s: s.lang in known)
            or find(lambda s: s.emotion == emotion)
            or find(lambda s: s.emotion in base)
            or profile.samples[0]
        )
        ref = VoiceRef(path=self._dir(voice_id) / "samples" / choice.file, transcript=choice.transcript,
                       lang=choice.lang, emotion=choice.emotion)
        matched = choice.emotion == emotion or {choice.emotion, emotion} <= base
        return choice, ref, matched
