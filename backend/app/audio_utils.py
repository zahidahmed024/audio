"""Audio helpers: decode with ffmpeg, trim, normalize, concatenate, prosody DSP, encode."""

from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .emotions import Prosody

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


class AudioError(RuntimeError):
    pass


def _run_ffmpeg(args: list[str], stdin: bytes | None = None) -> bytes:
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", *args],
        input=stdin, capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise AudioError(proc.stderr.decode(errors="replace").strip() or "ffmpeg failed")
    return proc.stdout


def decode(path: str | Path, sr: int) -> np.ndarray:
    """Decode any audio file ffmpeg can read to mono float32 at sample rate sr."""
    raw = _run_ffmpeg(["-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"])
    return np.frombuffer(raw, dtype=np.float32).copy()


def decode_bytes(data: bytes, sr: int) -> np.ndarray:
    """Decode an encoded audio file held in memory (wav, flac, ogg, mp3, ...) to mono float32 at sr."""
    try:
        x, src_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001 - soundfile cannot read every format; ffmpeg can
        raw = _run_ffmpeg(["-i", "pipe:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"], stdin=data)
        return np.frombuffer(raw, dtype=np.float32).copy()
    if x.ndim > 1:
        x = x.mean(axis=1)
    return resample(np.ascontiguousarray(x, dtype=np.float32), int(src_sr), sr)


def ffmpeg_filter(x: np.ndarray, sr: int, audio_filter: str, out_sr: int | None = None) -> np.ndarray:
    """Run mono float32 audio through an ffmpeg filter chain."""
    if x.size == 0:
        return x
    out_sr = out_sr or sr
    raw = _run_ffmpeg(
        ["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
         "-af", audio_filter, "-ar", str(out_sr), "-ac", "1", "-f", "f32le", "pipe:1"],
        stdin=np.ascontiguousarray(x, dtype=np.float32).tobytes(),
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or x.size == 0:
        return x.astype(np.float32, copy=False)
    return ffmpeg_filter(x, sr_from, "aresample=resampler=soxr", out_sr=sr_to)


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20 * np.log10(max(rms, 1e-6))


def clip_ratio(x: np.ndarray, threshold: float = 0.99) -> float:
    return float(np.mean(np.abs(x) >= threshold)) if x.size else 0.0


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = -45.0, pad_ms: int = 60) -> np.ndarray:
    """Remove leading and trailing silence. Threshold is relative to the loudest frame."""
    if x.size == 0:
        return x
    frame = max(1, int(sr * 0.02))
    n = len(x) // frame
    if n == 0:
        return x
    frames = x[: n * frame].reshape(n, frame)
    energy = 20 * np.log10(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-9)
    loud = np.where(energy > energy.max() + threshold_db)[0]
    if loud.size == 0:
        return x[:0]
    pad = int(sr * pad_ms / 1000)
    start = max(0, loud[0] * frame - pad)
    end = min(len(x), (loud[-1] + 1) * frame + pad)
    return x[start:end]


def normalize(x: np.ndarray, target_db: float = -20.0, peak: float = 0.95) -> np.ndarray:
    """RMS-normalize to target_db, then limit the peak."""
    if x.size == 0:
        return x
    gain = 10 ** ((target_db - rms_db(x)) / 20)
    y = x * gain
    p = float(np.max(np.abs(y)))
    if p > peak:
        y = y * (peak / p)
    return y.astype(np.float32)


# Clean and smooth a synthesized voice: remove low rumble and the noise between words, soften
# "s" sounds and harsh highs. Chosen by ear on Indic-Mio output. On a sentence normalized to
# -20 dB it makes pauses about 15 dB quieter and 5-11 kHz about 9 dB softer. The gate threshold
# (0.02, about -34 dB) assumes that level.
SMOOTH_CHAIN = (
    "highpass=f=75:p=2,"
    "afftdn=nr=18:nf=-55:tn=1,"
    "agate=threshold=0.02:ratio=2:range=0.2:attack=5:release=150:knee=4,"
    "deesser=i=0.4:m=0.5:f=0.5,"
    "equalizer=f=3500:t=q:w=1.2:g=-2,"
    "treble=g=-4:f=6500"
)
SMOOTH_REV = 1  # bump when SMOOTH_CHAIN changes, so cached sentences are made again


def clean_recording(x: np.ndarray, sr: int) -> np.ndarray:
    """Gentle cleanup for a voice sample: remove rumble below the voice and steady background noise."""
    return ffmpeg_filter(x, sr, "highpass=f=70,afftdn=nr=10:nf=-50:tn=1")


def smooth_voice(x: np.ndarray, sr: int) -> np.ndarray:
    """Apply SMOOTH_CHAIN to a sentence normalized to about -20 dB."""
    return ffmpeg_filter(x, sr, SMOOTH_CHAIN)


def fade(x: np.ndarray, sr: int, ms: int = 8) -> np.ndarray:
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n <= 0:
        return x
    y = x.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def silence(sr: int, seconds: float) -> np.ndarray:
    return np.zeros(max(0, int(sr * seconds)), dtype=np.float32)


def concat(parts: list[tuple[np.ndarray, float]], sr: int) -> np.ndarray:
    """Join (audio, pause_after_seconds) pairs with short fades."""
    out: list[np.ndarray] = []
    for audio, pause in parts:
        if audio.size:
            out.append(fade(audio, sr))
        if pause > 0:
            out.append(silence(sr, pause))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, dtype=np.float32)


def _atempo_chain(speed: float) -> list[str]:
    filters = []
    while speed > 2.0:
        filters.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        filters.append("atempo=0.5")
        speed /= 0.5
    if abs(speed - 1.0) > 1e-3:
        filters.append(f"atempo={speed:.4f}")
    return filters


def whisperize(x: np.ndarray, sr: int, seed: int = 0) -> np.ndarray:
    """Approximate a whisper: keep the spectral envelope, replace the phase with noise.

    Random phase removes the pitch (voicing), so the result sounds breathy. Low
    frequencies are cut because whispers have little energy there.
    """
    if x.size < 2048:
        return x
    n_fft, hop = 1024, 256
    window = np.hanning(n_fft).astype(np.float32)
    pad = np.pad(x, (n_fft, n_fft))
    n_frames = 1 + (len(pad) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(pad[idx] * window, axis=1)
    mag = np.abs(spec)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    mag *= np.clip((freqs - 150) / 450, 0.0, 1.0)[None, :]
    rng = np.random.default_rng(seed)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    frames = np.fft.irfft(mag * phase, n=n_fft, axis=1) * window
    out = np.zeros(len(pad), dtype=np.float64)
    norm = np.zeros(len(pad), dtype=np.float64)
    for i in range(n_frames):
        out[i * hop:i * hop + n_fft] += frames[i]
        norm[i * hop:i * hop + n_fft] += window ** 2
    out = out / np.maximum(norm, 1e-6)
    y = out[n_fft:n_fft + len(x)].astype(np.float32)
    return normalize(y, target_db=rms_db(x) - 3)


def apply_prosody(x: np.ndarray, sr: int, prosody: Prosody, speed_scale: float = 1.0) -> np.ndarray:
    """Apply a DSP prosody preset: optional whisper effect, pitch shift, tempo and gain."""
    if x.size == 0:
        return x
    y = whisperize(x, sr) if prosody.whisper else x
    filters: list[str] = []
    if abs(prosody.pitch) > 1e-3:
        factor = 2 ** (prosody.pitch / 12)
        # Pitch shift without tempo change: raise the rate, resample back, undo the tempo change.
        filters += [f"asetrate={int(sr * factor)}", f"aresample={sr}"]
        filters += _atempo_chain(1 / factor)
    filters += _atempo_chain(prosody.speed * speed_scale)
    if abs(prosody.gain_db) > 1e-3:
        filters.append(f"volume={prosody.gain_db:.2f}dB")
    if filters:
        y = ffmpeg_filter(y, sr, ",".join(filters))
    return y


_RUBBERBAND: bool | None = None


def has_rubberband() -> bool:
    """True when this ffmpeg has the rubberband filter (good pitch shift that can keep formants)."""
    global _RUBBERBAND
    if _RUBBERBAND is None:
        try:
            _RUBBERBAND = " rubberband " in _run_ffmpeg(["-filters"]).decode(errors="replace")
        except AudioError:
            _RUBBERBAND = False
    return _RUBBERBAND


def pitch_filters(semitones: float, sr: int, keep_character: bool = True) -> list[str]:
    if abs(semitones) < 1e-3:
        return []
    factor = 2 ** (semitones / 12)
    if has_rubberband():
        formant = "preserved" if keep_character else "shifted"
        return [f"rubberband=pitch={factor:.5f}:formant={formant}:pitchq=quality"]
    return [f"asetrate={int(sr * factor)}", f"aresample={sr}", *_atempo_chain(1 / factor)]


def apply_voice_sound(x: np.ndarray, sr: int, sound) -> np.ndarray:
    """Apply a voice's sound settings: pitch (semitones), bass, middle and treble (dB), loudness (dB)."""
    if x.size == 0 or sound is None:
        return x
    filters = pitch_filters(sound.pitch, sr, sound.keep_character)
    if abs(sound.bass) > 1e-3:
        filters.append(f"bass=g={sound.bass:.2f}:f=110:t=s:w=0.7")
    if abs(sound.mid) > 1e-3:
        filters.append(f"equalizer=f=2500:t=q:w=1:g={sound.mid:.2f}")
    if abs(sound.treble) > 1e-3:
        filters.append(f"treble=g={sound.treble:.2f}:f=6500:t=s:w=0.7")
    if abs(sound.loudness) > 1e-3:
        filters.append(f"volume={sound.loudness:.2f}dB")
    return ffmpeg_filter(x, sr, ",".join(filters)) if filters else x


def change_speed(x: np.ndarray, sr: int, speed: float) -> np.ndarray:
    filters = _atempo_chain(speed)
    return ffmpeg_filter(x, sr, ",".join(filters)) if filters else x


def write(x: np.ndarray, sr: int, path: str | Path, fmt: str = "wav") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "wav":
        sf.write(path, x, sr, subtype="PCM_16")
    elif fmt == "mp3":
        _run_ffmpeg(
            ["-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-b:a", "192k", str(path)],
            stdin=np.ascontiguousarray(x, dtype=np.float32).tobytes(),
        )
    else:
        raise AudioError(f"unsupported format: {fmt}")
    return path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr
