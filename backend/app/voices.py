"""Voice profiles: recorded reference samples per emotion and language."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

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


class VoiceError(ValueError):
    pass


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


class VoiceProfile(BaseModel):
    id: str
    name: str
    consent: bool
    consent_at: str
    created: str
    description: str | None = None   # e.g. "Male, Bangla (Bangladesh)"
    source: str | None = None        # attribution for voices built from datasets
    sound: VoiceSound = Field(default_factory=VoiceSound)
    samples: list[Sample] = Field(default_factory=list)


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
               source: str | None = None) -> VoiceProfile:
        if not consent:
            raise VoiceError("Confirm that this is your voice, or that you have the speaker's permission.")
        name = name.strip()[:60]
        if not name:
            raise VoiceError("Name is required.")
        now = _now()
        profile = VoiceProfile(id=uuid.uuid4().hex[:12], name=name, consent=True, consent_at=now, created=now,
                               description=description, source=source)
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
        if emotion not in EMOTIONS:
            raise VoiceError(f"Unknown emotion '{emotion}'.")
        if lang not in LANGUAGES:
            raise VoiceError(f"Unknown language '{lang}'.")
        transcript = " ".join(transcript.split())
        if not transcript:
            raise VoiceError("Transcript is required: type exactly what is said in the recording.")
        try:
            audio = audio_utils.decode(source, SAMPLE_SR)
        except audio_utils.AudioError as exc:
            raise VoiceError(f"Could not read the audio file: {exc}") from exc
        audio = audio_utils.trim_silence(audio, SAMPLE_SR)
        duration = len(audio) / SAMPLE_SR
        level = audio_utils.rms_db(audio)
        if duration < MIN_SECONDS:
            raise VoiceError(f"Recording is too short ({duration:.1f} s). Read the whole script, 5 to 12 seconds.")
        if duration > MAX_SECONDS:
            raise VoiceError(f"Recording is too long ({duration:.1f} s). Keep it between 5 and 12 seconds.")
        if level < -50:
            raise VoiceError("Recording is almost silent. Check the microphone.")
        warnings = []
        if duration > IDEAL_MAX:
            warnings.append("Longer than 12 s. Shorter samples (5-12 s) clone better.")
        if duration < 4:
            warnings.append("Short sample. 5-12 s gives better similarity.")
        if level < -38 and emotion != "whisper":
            warnings.append("Quiet recording. Move closer to the microphone.")
        if audio_utils.clip_ratio(audio) > 0.002:
            warnings.append("Recording is clipped (too loud). Move back from the microphone.")
        audio = audio_utils.normalize(audio, target_db=-20.0)

        with self._lock:
            profile = self.get(voice_id)
            samples_dir = self._dir(voice_id) / "samples"
            samples_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{emotion}_{lang}.wav"
            audio_utils.write(audio, SAMPLE_SR, samples_dir / filename)
            digest = hashlib.sha256((samples_dir / filename).read_bytes() + transcript.encode()).hexdigest()
            sample = Sample(
                id=uuid.uuid4().hex[:12], emotion=emotion, lang=lang, transcript=transcript, file=filename,
                duration=round(duration, 2), rms_db=round(level, 1), sha256=digest, warnings=warnings, created=_now(),
            )
            profile.samples = [s for s in profile.samples if not (s.emotion == emotion and s.lang == lang)]
            profile.samples.append(sample)
            self._save(profile)
        return sample

    def delete_sample(self, voice_id: str, sample_id: str) -> None:
        with self._lock:
            profile = self.get(voice_id)
            keep = [s for s in profile.samples if s.id != sample_id]
            gone = [s for s in profile.samples if s.id == sample_id]
            if not gone:
                raise VoiceError("Sample not found.")
            profile.samples = keep
            (self._dir(voice_id) / "samples" / gone[0].file).unlink(missing_ok=True)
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
