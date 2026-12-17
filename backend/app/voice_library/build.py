"""Turn dataset takes into voice samples, and measure them.

A sample joins a few short takes of one speaker in one mood with short pauses, until it is long enough
for cloning (6 s or more, 14 s at most). It is then normalized like every other voice sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import audio_utils

SR = 24000
TARGET_S = 6.0          # stop adding takes once a sample is this long
MAX_S = 14.0            # voice samples may be up to 15 s; keep a margin
MIN_S = 3.0             # shorter samples are dropped
PAUSE_S = 0.35
MALE_BELOW_HZ = 165.0   # pitch split used only when a dataset gives no gender


@dataclass
class Take:
    audio: np.ndarray   # mono float32
    sr: int
    text: str


@dataclass
class SpeakerTakes:
    """Takes of one dataset speaker, by mood, best first."""
    key: str                       # id used in the library, e.g. "f07"
    label: str                     # shown to the user, e.g. "SUBESCO female 07"
    dataset_speaker: str           # the dataset's own speaker id, for the credit line
    lang: str
    gender: str | None             # from the dataset, when it says
    moods: dict[str, list[Take]] = field(default_factory=dict)


def _end_sentence(text: str, lang: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[-1] in ".!?।॥":
        return text
    return text + ("।" if lang in ("bn", "hi") else ".")


def join_takes(takes: list[Take], lang: str) -> tuple[np.ndarray, str] | None:
    """Join takes into one sample of TARGET_S to MAX_S seconds. Returns (audio at SR, transcript)."""
    parts: list[np.ndarray] = []
    texts: list[str] = []
    total = 0.0
    for take in takes:
        if not take.text.strip():
            continue
        audio = audio_utils.resample(take.audio.astype(np.float32, copy=False), take.sr, SR)
        audio = audio_utils.trim_silence(audio, SR)
        length = len(audio) / SR
        extra = length + (PAUSE_S if parts else 0.0)
        if length < 0.5 or total + extra > MAX_S:
            continue
        parts.append(audio)
        texts.append(_end_sentence(take.text, lang))
        total += extra
        if total >= TARGET_S:
            break
    if total < MIN_S:
        return None
    joined = audio_utils.concat([(a, PAUSE_S) for a in parts[:-1]] + [(parts[-1], 0.0)], SR)
    return audio_utils.normalize(joined, target_db=-20.0), " ".join(texts)


def snr_db(audio: np.ndarray, sr: int = SR) -> float:
    """Speech level against the noise floor, from 20 ms frames. Digital silence between takes is ignored."""
    frame = int(sr * 0.02)
    n = len(audio) // frame
    if n < 10:
        return 0.0
    rms = np.sqrt(np.mean(np.square(audio[: n * frame].reshape(n, frame), dtype=np.float64), axis=1))
    rms = rms[rms > 1e-5]
    if rms.size < 10:
        return 60.0
    db = 20 * np.log10(rms)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def pitch_hz(audio: np.ndarray, sr: int = SR) -> float | None:
    """Median pitch of the loud frames."""
    import librosa

    if audio.size < sr:
        return None
    hop = 256
    f0 = librosa.yin(audio.astype(np.float32), fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=hop)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    loud = rms > np.percentile(rms, 95) * 10 ** (-20 / 20)
    voiced = f0[loud & (f0 > 61) & (f0 < 399)]
    return round(float(np.median(voiced)), 1) if voiced.size >= 20 else None


def guess_gender(pitch: float | None) -> str | None:
    if pitch is None:
        return None
    return "male" if pitch < MALE_BELOW_HZ else "female"


def quality(audio: np.ndarray, sr: int = SR) -> tuple[int, float, list[str]]:
    """Score 0-100 with plain reasons, from noise, clipping and length."""
    score, notes = 100.0, []
    snr = snr_db(audio, sr)
    if snr < 30:
        score -= min(50.0, (30 - snr) * 2)
        if snr < 25:
            notes.append("Some background noise")
    if audio_utils.clip_ratio(audio) > 0.001:
        score -= 25
        notes.append("Clipped in places")
    length = len(audio) / sr
    if length < 5:
        score -= 10
        notes.append("Short sample")
    return int(max(0, round(score))), round(snr, 1), notes
