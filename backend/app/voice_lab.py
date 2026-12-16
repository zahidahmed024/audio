"""Voice creator: turn any recording into voice samples.

A recording (any audio or video file, or a long take from the microphone) becomes a "source".
Analysis then:

1. optionally removes background music (Demucs), keeping a voice-only track;
2. finds speech and pauses from the audio level, and builds 3.5-12 s clip candidates that start
   and end in pauses;
3. scores each candidate (length, background noise, music, clipping, long pauses, cut words)
   and keeps the best non-overlapping ones;
4. writes the transcript of the best clips with Whisper, and lowers the score of unclear ones;
5. optionally groups the clips by speaker (WeSpeaker voice prints).

Whisper's own timestamps are not used for step 2: on Bangla they came back as 30 s blocks.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from . import audio_utils
from .config import DATA
from .engines import EngineManager
from .engines.base import EngineError
from .lab_models import Separator, SpeakerEncoder, cluster_speakers
from .listen import LISTEN_MODEL_ID, Listener, to_script
from .models_registry import Registry

LAB_DIR = DATA / "voice_lab"
LAB_SR = 24000
VAD_SR = 16000
FPS = 100                      # analysis frames per second (10 ms)
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
MAX_SOURCE_S = 30 * 60
MIN_SOURCE_S = 3.0
CLIP_SHORTEST, CLIP_LONGEST = 3.5, 12.0
IDEAL_LENGTH = (6.0, 10.0)
MAX_GAP_IN_CLIP = 0.8          # a longer pause ends a clip
MAX_CLIPS = 60
TRANSCRIBE_TOP = 30
SEPARATOR_ID = "demucs-htdemucs"
SPEAKER_ID = "wespeaker-resnet34"
TEST_SENTENCES = {
    "bn": "আজ সকালে আমি নদীর ধারে হাঁটতে গিয়েছিলাম, বাতাসটা খুব সুন্দর ছিল।",
    "hi": "आज सुबह मैं नदी के किनारे टहलने गया था, हवा बहुत अच्छी थी।",
    "en": "This morning I went for a walk by the river, and the air felt wonderful.",
}


class LabError(ValueError):
    pass


class AnalyzeOptions(BaseModel):
    lang: Literal["auto", "bn", "hi", "en"] = "auto"
    remove_music: bool = False
    group_speakers: bool = False


class Clip(BaseModel):
    id: str
    start: float
    end: float
    score: int
    reasons: list[str] = Field(default_factory=list)
    transcript: str = ""
    lang: str | None = None
    confidence: float | None = None
    speaker: int | None = None
    saved_to: list[str] = Field(default_factory=list)


class Speaker(BaseModel):
    id: int
    label: str
    seconds: float


class Source(BaseModel):
    id: str
    name: str
    created: str
    duration: float
    status: Literal["new", "analyzing", "ready", "error"] = "new"
    progress: float = 0.0
    error: str | None = None
    options: AnalyzeOptions = Field(default_factory=AnalyzeOptions)
    job_id: str | None = None
    has_voice_track: bool = False
    lang: str | None = None
    speakers: list[Speaker] = Field(default_factory=list)
    clips: list[Clip] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# -- signal analysis (pure functions, tested without models) ------------------------
def frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    """Level in dB of each 10 ms frame, smoothed over 30 ms."""
    hop = sr // FPS
    n = len(x) // hop
    energy = np.empty(n, dtype=np.float64)
    step = 60 * FPS  # a minute at a time, so a 30-minute file needs little memory
    for a in range(0, n, step):
        b = min(n, a + step)
        block = x[a * hop:b * hop].astype(np.float64).reshape(b - a, hop)
        energy[a:b] = (block * block).mean(1)
    if n >= 3:
        energy = np.convolve(energy, np.ones(3) / 3, mode="same")
    return 10 * np.log10(energy + 1e-12)


def frame_energy(x: np.ndarray, sr: int) -> np.ndarray:
    hop = sr // FPS
    n = len(x) // hop
    return (x[:n * hop].astype(np.float64).reshape(n, hop) ** 2).sum(1)


def speech_runs(db: np.ndarray) -> tuple[list[tuple[int, int]], set[int]]:
    """Speech regions as frame ranges [a, b), and the frames where a long region was split
    without a real pause (soft cuts)."""
    if len(db) == 0:
        return [], set()
    ref, floor = np.percentile(db, 95), np.percentile(db, 10)
    # Pauses are at least 8 dB above the noise floor, but never closer than 15 dB to loud speech:
    # with music or noise everywhere (floor near the speech level) everything counts as speech
    # and long stretches are split at their quietest points instead.
    active = db > min(max(floor + 8, ref - 30), ref - 15)
    runs: list[list[int]] = []
    a = None
    for i, on in enumerate(np.append(active, False)):
        if on and a is None:
            a = i
        elif not on and a is not None:
            if runs and a - runs[-1][1] < 0.2 * FPS:   # bridge pauses shorter than 0.2 s
                runs[-1][1] = i
            else:
                runs.append([a, i])
            a = None
    runs = [r for r in runs if r[1] - r[0] >= 0.12 * FPS]
    soft: set[int] = set()
    out: list[tuple[int, int]] = []
    smooth = np.convolve(db, np.ones(15) / 15, mode="same")

    def split(a: int, b: int) -> None:
        if b - a <= CLIP_LONGEST * FPS:
            out.append((a, b))
            return
        lo, hi = a + int(3 * FPS), b - int(3 * FPS)
        cut = lo + int(np.argmin(smooth[lo:hi]))
        soft.add(cut)
        split(a, cut)
        split(cut, b)

    for a, b in runs:
        split(a, b)
    return out, soft


class Candidate(BaseModel):
    start: float
    end: float
    score: int
    reasons: list[str]


def clip_candidates(runs: list[tuple[int, int]], soft: set[int], db: np.ndarray, total_frames: int,
                    accompaniment: np.ndarray | None = None, voice_energy: np.ndarray | None = None,
                    clipped: np.ndarray | None = None) -> list[Candidate]:
    """Every run of speech regions that fits in 3.5-12 s and has no pause over 0.8 s, scored."""
    active = np.zeros(total_frames, dtype=bool)
    for a, b in runs:
        active[a:b] = True
    out = []
    for i in range(len(runs)):
        for j in range(i, len(runs)):
            if j > i and runs[j][0] - runs[j - 1][1] > MAX_GAP_IN_CLIP * FPS:
                break
            gap_before = runs[i][0] - (runs[i - 1][1] if i > 0 else 0)
            gap_after = (runs[j + 1][0] if j + 1 < len(runs) else total_frames) - runs[j][1]
            a = max(0, runs[i][0] - min(12, gap_before // 2))
            b = min(total_frames, runs[j][1] + min(15, gap_after // 2))
            length = (b - a) / FPS
            if length > CLIP_LONGEST:
                break
            if length < CLIP_SHORTEST:
                continue
            inner_gap = max((runs[k][0] - runs[k - 1][1] for k in range(i + 1, j + 1)), default=0) / FPS
            cut = runs[i][0] in soft or runs[j][1] in soft
            out.append(_score(a, b, inner_gap, cut, db, active, accompaniment, voice_energy, clipped))
    return out


def _score(a: int, b: int, inner_gap: float, cut: bool, db: np.ndarray, active: np.ndarray,
           accompaniment: np.ndarray | None, voice_energy: np.ndarray | None,
           clipped: np.ndarray | None) -> Candidate:
    length = (b - a) / FPS
    pts, reasons = 100.0, []
    if length < 5:
        pts -= (5 - length) * 12
        reasons.append("Short: under 5 s")
    elif length > 11:
        pts -= (length - 11) * 10
        reasons.append("Long: over 11 s")
    speech = db[a:b][active[a:b]]
    level = 10 * np.log10(np.mean(10 ** (speech / 10))) if speech.size else -90.0
    near = slice(max(0, a - 3 * FPS), min(len(db), b + 3 * FPS))
    quiet = db[near][~active[near]]
    floor = float(np.median(quiet)) if quiet.size >= 10 else float(np.percentile(db[a:b], 5))
    snr = level - floor
    if snr < 35:
        pts -= min(40, (35 - snr) * 1.5)
        if snr < 28:
            reasons.append("Background noise")
    if accompaniment is not None and voice_energy is not None:
        music_db = 10 * np.log10((accompaniment[a:b].sum() + 1e-12) / (voice_energy[a:b].sum() + 1e-12))
        if music_db > -15:
            pts -= min(30, (music_db + 15) * 2)
            if music_db > -12:
                reasons.append("Music behind the voice")
    if clipped is not None and clipped[a:b].sum() > 0:
        pts -= 25
        reasons.append("Distorted (clipped)")
    if inner_gap > 0.7:
        pts -= 8
        reasons.append("Long pause inside")
    if level < -45:
        pts -= 10
        reasons.append("Very quiet")
    if cut:
        pts -= 10
        reasons.append("May cut a word")
    return Candidate(start=a / FPS, end=b / FPS, score=int(round(max(0, min(100, pts)))), reasons=reasons)


def pick_clips(cands: list[Candidate], limit: int = MAX_CLIPS) -> list[Candidate]:
    """Best candidates that do not overlap, in time order."""
    def rank(c: Candidate) -> float:
        return c.score + (3 if IDEAL_LENGTH[0] <= c.end - c.start <= IDEAL_LENGTH[1] else 0)

    chosen: list[Candidate] = []
    for c in sorted(cands, key=rank, reverse=True):
        if all(c.end <= k.start + 0.05 or c.start >= k.end - 0.05 for k in chosen):
            chosen.append(c)
            if len(chosen) >= limit:
                break
    return sorted(chosen, key=lambda c: c.start)


def transcript_penalty(text: str, confidence: float) -> tuple[int, str | None]:
    if not text.strip():
        return 40, "No words heard"
    if confidence < -0.6:
        return int(min(25, (-0.6 - confidence) * 40)), "Unclear words: check the transcript"
    return 0, None


# -- storage ----------------------------------------------------------------------
def _safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", value):
        raise LabError("Invalid id.")
    return value


class LabStore:
    def __init__(self, root: Path = LAB_DIR):
        self.root = root
        self._lock = threading.RLock()

    def _dir(self, source_id: str) -> Path:
        return self.root / _safe_id(source_id)

    def save(self, source: Source) -> None:
        with self._lock:
            d = self._dir(source.id)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "source.tmp"
            tmp.write_text(source.model_dump_json(indent=1), encoding="utf-8")
            tmp.replace(d / "source.json")

    def get(self, source_id: str) -> Source:
        p = self._dir(source_id) / "source.json"
        if not p.exists():
            raise LabError("Recording not found.")
        with self._lock:
            return Source.model_validate_json(p.read_text(encoding="utf-8"))

    def list(self) -> list[Source]:
        out = []
        for p in self.root.glob("*/source.json") if self.root.exists() else []:
            try:
                out.append(Source.model_validate_json(p.read_text(encoding="utf-8")))
            except ValueError:
                continue
        return sorted(out, key=lambda s: s.created, reverse=True)

    def delete(self, source_id: str) -> None:
        d = self._dir(source_id)
        if not d.exists():
            raise LabError("Recording not found.")
        shutil.rmtree(d)

    def create(self, upload: Path, filename: str) -> Source:
        """Decode an uploaded file (audio or video) to mono 24 kHz. The upload itself is not kept."""
        try:
            audio = audio_utils.decode(upload, LAB_SR)
        except audio_utils.AudioError as exc:
            raise LabError(f"Could not read this file as audio: {str(exc)[:200]}") from exc
        duration = len(audio) / LAB_SR
        if duration < MIN_SOURCE_S:
            raise LabError("The recording is shorter than 3 seconds.")
        if duration > MAX_SOURCE_S:
            raise LabError(f"The recording is {duration / 60:.0f} minutes long. Cut it to 30 minutes or less.")
        if audio_utils.rms_db(audio) < -60:
            raise LabError("The recording is silent.")
        source = Source(id=uuid.uuid4().hex[:12], name=Path(filename).name[:120] or "Recording", created=_now(),
                        duration=round(duration, 2))
        d = self._dir(source.id)
        d.mkdir(parents=True, exist_ok=True)
        self._write_track(source.id, "original", audio)
        self.save(source)
        return source

    def _write_track(self, source_id: str, track: str, audio: np.ndarray) -> None:
        d = self._dir(source_id)
        name = "audio.wav" if track == "original" else "voice.wav"
        audio_utils.write(np.clip(audio, -1, 1).astype(np.float32), LAB_SR, d / name)
        hop = LAB_SR // FPS
        n = len(audio) // hop
        blocks = audio[:n * hop].reshape(n, hop)
        peaks = np.stack([blocks.min(1), blocks.max(1)], axis=1).astype(np.float16)
        np.save(d / f"peaks_{track}.npy", peaks)

    def track_path(self, source_id: str, track: str) -> Path:
        if track not in ("original", "voice"):
            raise LabError("Unknown track.")
        p = self._dir(source_id) / ("audio.wav" if track == "original" else "voice.wav")
        if not p.exists():
            raise LabError("This recording has no voice-only track. Analyze it with Remove background music.")
        return p

    def region(self, source_id: str, track: str, start: float, end: float, sr: int = LAB_SR) -> np.ndarray:
        path = self.track_path(source_id, track)
        a, b = max(0, int(start * LAB_SR)), max(0, int(end * LAB_SR))
        x, _ = sf.read(str(path), start=a, stop=b, dtype="float32", always_2d=False)
        return audio_utils.resample(x, LAB_SR, sr) if sr != LAB_SR else x

    def peaks(self, source_id: str, track: str, start: float, end: float, bins: int) -> list[list[float]]:
        """Min and max of the waveform in `bins` equal parts of [start, end]."""
        bins = max(10, min(4000, bins))
        self.track_path(source_id, track)
        stored = np.load(self._dir(source_id) / f"peaks_{track}.npy").astype(np.float32)
        a, b = max(0, int(start * FPS)), min(len(stored), int(np.ceil(end * FPS)))
        if b <= a:
            return []
        if b - a >= bins:
            edges = np.linspace(a, b, bins + 1).astype(int)
            return [[float(stored[i:j, 0].min()), float(stored[i:j, 1].max())]
                    for i, j in zip(edges[:-1], edges[1:]) if j > i]
        x = self.region(source_id, track, a / FPS, b / FPS)
        edges = np.linspace(0, len(x), bins + 1).astype(int)
        return [[float(x[i:j].min()), float(x[i:j].max())] for i, j in zip(edges[:-1], edges[1:]) if j > i]

    def clip_audio(self, source_id: str, start: float, end: float, track: str, clean: bool) -> np.ndarray:
        source = self.get(source_id)
        if not (0 <= start < end <= source.duration + 0.01):
            raise LabError("The selection is outside the recording.")
        if end - start > 15:
            raise LabError("Choose at most 15 seconds. 5 to 12 seconds works best.")
        x = self.region(source_id, track, start, end)
        return audio_utils.clean_recording(x, LAB_SR) if clean else x

    def write_try_clip(self, source_id: str, audio: np.ndarray, transcript: str) -> tuple[Path, str]:
        d = self._dir(source_id) / "clips"
        d.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256(audio.astype(np.float32).tobytes() + transcript.encode()).hexdigest()
        path = d / f"{sha[:16]}.wav"
        if not path.exists():
            audio_utils.write(audio_utils.normalize(audio, -20.0), LAB_SR, path)
        return path, sha

    def update_clip(self, source_id: str, clip_id: str, transcript: str | None = None, lang: str | None = None,
                    saved_to: str | None = None) -> Clip:
        with self._lock:
            source = self.get(source_id)
            clip = next((c for c in source.clips if c.id == clip_id), None)
            if clip is None:
                raise LabError("Clip not found.")
            if transcript is not None:
                clip.transcript = " ".join(transcript.split())[:2000]
            if lang is not None:
                clip.lang = lang
            if saved_to and saved_to not in clip.saved_to:
                clip.saved_to.append(saved_to)
            self.save(source)
            return clip


# -- analysis job ------------------------------------------------------------------------
def analyze_task(source_id: str, store: LabStore, registry: Registry, manager: EngineManager
                 ) -> Callable[[Callable[[int, int], None], Callable[[], bool]], dict]:
    source = store.get(source_id)
    opts = source.options

    def ready(model_id: str):
        m = registry.get(model_id)
        return m if m and m.status == "ready" else None

    separator, speaker_model, whisper = ready(SEPARATOR_ID), ready(SPEAKER_ID), ready(LISTEN_MODEL_ID)
    if opts.remove_music and not separator:
        raise EngineError("Install Demucs on the Models page to remove background music.")
    if opts.group_speakers and not speaker_model:
        raise EngineError("Install WeSpeaker on the Models page to group clips by speaker.")

    def run(progress: Callable[[int, int], None], cancelled: Callable[[], bool]) -> dict:
        def step(pct: float) -> None:
            progress(int(pct), 100)
            s = store.get(source_id)
            s.progress = round(pct / 100, 3)
            store.save(s)

        def stop_if_cancelled() -> None:
            if cancelled():
                raise EngineError("Analysis was cancelled.")

        s = store.get(source_id)
        s.status, s.error, s.notes, s.progress = "analyzing", None, [], 0.0
        store.save(s)
        try:
            result = _analyze(source_id, store, manager, opts, separator, speaker_model, whisper, step,
                              stop_if_cancelled)
        except Exception as exc:
            s = store.get(source_id)
            s.status, s.error = "error", str(exc)[:300]
            store.save(s)
            raise
        return result

    return run


def _analyze(source_id: str, store: LabStore, manager: EngineManager, opts: AnalyzeOptions, separator, speaker_model,
             whisper, step: Callable[[float], None], stop_if_cancelled: Callable[[], None]) -> dict:
    original, _ = audio_utils.read_wav(store.track_path(source_id, "original"))
    notes: list[str] = []
    has_voice = False
    voice = original
    if opts.remove_music:
        with manager.use(separator.info(), factory=Separator) as sep:
            voice = sep.separate(original, LAB_SR, progress=lambda f: step(40 * f),
                                 cancelled=lambda: bool(stop_if_cancelled()))
        store._write_track(source_id, "voice", voice)
        has_voice = True
    step(40 if opts.remove_music else 5)
    stop_if_cancelled()

    # Speech and pauses from the level of the (voice-only) track.
    db = frame_db(voice, LAB_SR)
    runs, soft = speech_runs(db)
    accompaniment = voice_energy = None
    if has_voice:
        n = len(db)
        voice_energy = frame_energy(voice, LAB_SR)[:n]
        accompaniment = frame_energy(original[: len(voice)] - voice[: len(original)], LAB_SR)[:n]
    hop = LAB_SR // FPS
    n = len(original) // hop
    clipped = (np.abs(original[: n * hop]).reshape(n, hop) > 0.98).sum(1)[: len(db)]
    cands = clip_candidates(runs, soft, db, len(db), accompaniment, voice_energy, clipped)
    picked = pick_clips(cands)
    clips = [Clip(id=f"c{k + 1}", start=round(c.start, 2), end=round(c.end, 2), score=c.score, reasons=list(c.reasons))
             for k, c in enumerate(picked)]
    if not clips:
        notes.append("No clear speech of 3.5 s or more was found.")
    step(45 if not opts.remove_music else 50)
    stop_if_cancelled()

    track = "voice" if has_voice else "original"
    file_lang = None if opts.lang == "auto" else opts.lang
    if whisper and clips:
        top = sorted(clips, key=lambda c: -c.score)[:TRANSCRIBE_TOP]
        base = 50 if opts.remove_music else 45
        with manager.use(whisper.info(), factory=Listener) as lis:
            audio16 = {c.id: audio_utils.resample(voice[int(c.start * LAB_SR):int(c.end * LAB_SR)], LAB_SR, VAD_SR)
                       for c in top}
            if file_lang is None:
                file_lang = lis.guess_language([audio16[c.id] for c in top[:7]])
            for k, c in enumerate(top):
                stop_if_cancelled()
                lang = file_lang
                if opts.lang == "auto" and file_lang != "en":
                    scores = lis.language_scores(audio16[c.id])   # English sentences in a Bangla or Hindi talk
                    if scores["en"] > max(scores["bn"], scores["hi"]) + 1:
                        lang = "en"
                text, conf = lis.transcribe_scored(audio16[c.id], lang)
                c.transcript, c.lang, c.confidence = to_script(text, lang), lang, round(conf, 3)
                penalty, reason = transcript_penalty(c.transcript, conf)
                if reason:
                    c.score = max(0, c.score - penalty)
                    c.reasons.append(reason)
                step(base + (85 - base) * (k + 1) / len(top))
    elif not whisper:
        notes.append("Install Whisper on the Models page to get transcripts written for you.")
    for c in clips:
        c.lang = c.lang or file_lang

    speakers: list[Speaker] = []
    if opts.group_speakers and clips:
        with manager.use(speaker_model.info(), factory=SpeakerEncoder) as enc:
            embs = np.stack([enc.embed(audio_utils.resample(voice[int(c.start * LAB_SR):int(c.end * LAB_SR)],
                                                            LAB_SR, VAD_SR)) for c in clips])
        groups = cluster_speakers(embs)
        seconds: dict[int, float] = {}
        for c, g in zip(clips, groups):
            seconds[g] = seconds.get(g, 0.0) + c.end - c.start
        order = sorted(seconds, key=lambda g: -seconds[g])
        renumber = {g: k + 1 for k, g in enumerate(order)}
        for c, g in zip(clips, groups):
            c.speaker = renumber[g]
        speakers = [Speaker(id=renumber[g], label=f"Speaker {renumber[g]}", seconds=round(seconds[g], 1))
                    for g in order]
    step(100)

    s = store.get(source_id)
    s.status, s.progress, s.has_voice_track = "ready", 1.0, has_voice
    s.lang, s.clips, s.speakers, s.notes = file_lang, clips, speakers, notes
    store.save(s)
    return {"source_id": source_id, "clips": len(clips), "speakers": len(speakers)}


def transcribe_task(audio16: np.ndarray, lang: str, registry: Registry, manager: EngineManager,
                    on_done: Callable[[str, str, float], None] | None = None
                    ) -> Callable[[Callable[[int, int], None], Callable[[], bool]], dict]:
    """A job that writes the transcript of one clip (up to 28 s). lang may be 'auto'."""
    whisper = registry.get(LISTEN_MODEL_ID)
    if whisper is None or whisper.status != "ready":
        raise EngineError("Install Whisper on the Models page to write transcripts for you.")
    if len(audio16) > 28 * VAD_SR:
        raise EngineError("Choose at most 28 seconds to transcribe.")

    def run(progress, cancelled) -> dict:
        progress(0, 1)
        with manager.use(whisper.info(), factory=Listener) as lis:
            use = lis.guess_language(audio16) if lang == "auto" else lang
            text, conf = lis.transcribe_scored(audio16, use)
        text = to_script(text, use)
        if on_done:
            on_done(text, use, conf)
        progress(1, 1)
        return {"text": text, "lang": use, "confidence": round(conf, 3)}

    return run


def describe(source: Source) -> dict:
    return json.loads(source.model_dump_json())
