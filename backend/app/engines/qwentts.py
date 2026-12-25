"""Qwen3-TTS 0.6B Base (Alibaba, Apache-2.0) from GGUF files: English voice cloning.

The model reads 11 languages, but of the app's three only English. It copies the voice, tone and
pace of the sample. An English sample with a transcript is given to the model as an example to
continue; from any other sample it takes only the voice print.

GGUF files need qwentts.cpp (MIT), a C++ program built on ggml. The install step fetches one fixed
version of its source and compiles it on this computer into a library, called here through ctypes.
"""

from __future__ import annotations

import atexit
import ctypes as C
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .. import audio_utils
from ..config import MODELS_DIR
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

SR = 24000
FRAMES_PER_SECOND = 12.5
TALKER_FILE = "qwen-talker-0.6b-base-Q8_0.gguf"
CODEC_FILE = "qwen-tokenizer-12hz-Q8_0.gguf"
MODEL_FILES = [TALKER_FILE, CODEC_FILE, "README.md"]

SOURCE = "https://github.com/ServeurpersoCom/qwentts.cpp.git"
# The commit also fixes the version of ggml, its submodule.
COMMIT = "f7e9ad57e01b2fb6a3f55785d683e09a19cc0153"
RUNTIME = MODELS_DIR / "qwentts_runtime"
LIBRARY = RUNTIME / f"libqwen-{COMMIT[:8]}{'.dylib' if sys.platform == 'darwin' else '.so'}"

LANGUAGES = {"en": "english"}
MAX_SAMPLE_SECONDS = 15
MAX_VOICES = 8
MAX_TAKES = 3
MIN_LETTERS_PER_S = 5.0     # slower than this, the model kept talking after the text


# -- the library: mirrors src/qwen.h at COMMIT (struct version 6) ---------------
class _Init(C.Structure):
    _fields_ = [("abi_version", C.c_int), ("talker_path", C.c_char_p), ("codec_path", C.c_char_p),
                ("use_fa", C.c_bool), ("clamp_fp16", C.c_bool), ("max_batch", C.c_int),
                ("codec_chunk_sec", C.c_float), ("device", C.c_char_p)]


class _Audio(C.Structure):
    _fields_ = [("samples", C.POINTER(C.c_float)), ("n_samples", C.c_int), ("sample_rate", C.c_int),
                ("channels", C.c_int)]


class _Voice(C.Structure):
    _fields_ = [("ref_spk_emb", C.POINTER(C.c_float)), ("ref_spk_dim", C.c_int),
                ("ref_codes", C.POINTER(C.c_int32)), ("ref_T", C.c_int), ("num_codebooks", C.c_int)]


class _Params(C.Structure):
    _fields_ = [("abi_version", C.c_int), ("text", C.c_char_p), ("lang", C.c_char_p), ("instruct", C.c_char_p),
                ("speaker", C.c_char_p), ("ref_audio_24k", C.POINTER(C.c_float)), ("ref_n_samples", C.c_int),
                ("ref_text", C.c_char_p), ("seed", C.c_int64), ("max_new_tokens", C.c_int),
                ("temperature", C.c_float), ("top_k", C.c_int), ("top_p", C.c_float),
                ("repetition_penalty", C.c_float), ("subtalker_temperature", C.c_float),
                ("subtalker_top_k", C.c_int), ("subtalker_top_p", C.c_float), ("dump_dir", C.c_char_p),
                ("cancel", C.c_void_p), ("cancel_user_data", C.c_void_p), ("on_chunk", C.c_void_p),
                ("on_chunk_user_data", C.c_void_p), ("ref_spk_emb", C.POINTER(C.c_float)),
                ("ref_spk_dim", C.c_int), ("ref_codes", C.POINTER(C.c_int32)), ("ref_T", C.c_int)]


ABI_VERSION = 6
_LOG_CALLBACK = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)
_quiet = _LOG_CALLBACK(lambda level, message, data: None)   # kept here so it is never garbage-collected


def _open_library(path: Path):
    lib = C.CDLL(str(path))
    lib.qt_init.restype = C.c_void_p
    lib.qt_init.argtypes = [C.POINTER(_Init)]
    lib.qt_free.argtypes = [C.c_void_p]
    lib.qt_free.restype = None
    lib.qt_last_error.restype = C.c_char_p
    lib.qt_extract_voice_ref.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.POINTER(_Voice)]
    lib.qt_synthesize.argtypes = [C.c_void_p, C.POINTER(_Params), C.POINTER(_Audio)]
    lib.qt_log_set.argtypes = [_LOG_CALLBACK, C.c_void_p]
    lib.qt_log_set.restype = None
    lib.qt_log_set(_quiet, None)
    return lib


def build_runtime() -> Path:
    """Compile qwentts.cpp once. Raises ValueError with a message for the Models page."""
    if LIBRARY.is_file():
        return LIBRARY
    missing = [tool for tool in ("git", "cmake", "c++") if shutil.which(tool) is None]
    if missing:
        raise ValueError(f"this model needs {', '.join(missing)} to build its runtime. On a Mac run: "
                         "xcode-select --install, then: brew install cmake. Then install the model again.")
    RUNTIME.mkdir(parents=True, exist_ok=True)

    def run(*args: str) -> None:
        try:
            done = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=1800)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"building the runtime took too long ({args[0]}). Install the model again.") from exc
        if done.returncode:
            lines = (done.stderr.strip() or done.stdout.strip() or "no message").splitlines()
            raise ValueError(f"the runtime could not be built ({args[0]}): {' '.join(lines[-3:])[:400]}")

    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        src, out = f"{tmp}/src", f"{tmp}/build"
        run("git", "init", "-q", src)
        run("git", "-C", src, "fetch", "-q", "--depth", "1", SOURCE, COMMIT)
        run("git", "-C", src, "checkout", "-q", "FETCH_HEAD")
        run("git", "-C", src, "submodule", "update", "-q", "--init", "--depth", "1", "ggml")
        run("cmake", "-S", src, "-B", out, "-DCMAKE_BUILD_TYPE=Release", "-DQWEN_SHARED=ON", "-DBUILD_SHARED_LIBS=OFF",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DGGML_OPENMP=OFF")
        run("cmake", "--build", out, "--target", "qwen", "--parallel", "4")
        part = LIBRARY.with_suffix(".incomplete")
        shutil.copyfile(Path(out) / f"libqwen{LIBRARY.suffix}", part)
        shutil.copyfile(Path(src) / "LICENSE", RUNTIME / "LICENSE")
        part.replace(LIBRARY)
    return LIBRARY


# -- the engine ----------------------------------------------------------------
class QwenTTSEngine(TTSEngine):
    family = "qwentts"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.lib = None
        self.handle = None
        self._voices: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=True, emotion_mode="ref_audio", sample_rate=SR,
                            reads_transcript=False)

    def load(self, device: str) -> None:
        files = [self.model.path / TALKER_FILE, self.model.path / CODEC_FILE]
        if not LIBRARY.is_file() or not all(f.is_file() for f in files):
            raise EngineError("Qwen3-TTS is incomplete. Install it again on the Models page.")
        try:
            self.lib = _open_library(LIBRARY)
        except OSError as exc:
            raise EngineError(f"Qwen3-TTS's runtime could not be opened ({exc}).") from exc
        params = _Init()
        self.lib.qt_init_default_params(C.byref(params))
        if params.abi_version != ABI_VERSION:
            raise EngineError("Qwen3-TTS's runtime is a version the app does not know. Install the model again.")
        params.talker_path, params.codec_path = (str(f).encode() for f in files)
        params.device = b"CPU" if device == "cpu" else None      # None: the best device, the GPU on a Mac
        self.handle = self.lib.qt_init(C.byref(params))
        if not self.handle:
            raise EngineError(f"Qwen3-TTS could not be loaded: {self._error()}")
        # ggml's Metal code aborts the whole process if it exits while a model is still loaded.
        atexit.register(self.unload)
        self.device = device

    def unload(self) -> None:
        atexit.unregister(self.unload)
        if self.handle:
            self.lib.qt_free(self.handle)
        super().unload()
        self._voices = {}

    def _error(self) -> str:
        return (self.lib.qt_last_error() or b"").decode("utf-8", "replace") or "unknown error"

    def _voice(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        """(voice print, sample as codec codes), cached per file version."""
        key = (str(path), path.stat().st_mtime)
        if key not in self._voices:
            if len(self._voices) >= MAX_VOICES:
                self._voices.pop(next(iter(self._voices)))
            wav = audio_utils.trim_silence(audio_utils.decode(path, SR), SR)
            wav = np.ascontiguousarray(wav, dtype=np.float32)
            out = _Voice()
            if self.lib.qt_extract_voice_ref(self.handle, wav.ctypes.data_as(C.POINTER(C.c_float)), len(wav),
                                             C.byref(out)):
                raise EngineError(f"Qwen3-TTS could not read the voice sample: {self._error()}")
            try:
                print_ = np.ctypeslib.as_array(out.ref_spk_emb, (out.ref_spk_dim,)).copy()
                codes = np.ctypeslib.as_array(out.ref_codes, (out.num_codebooks, out.ref_T)).copy()
            finally:
                self.lib.qt_voice_ref_free(C.byref(out))
            self._voices[key] = (print_, codes)
        return self._voices[key]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.handle is None:
            raise EngineError("Model is not loaded.")
        if req.voice is None:
            raise EngineError("This engine clones a voice. Pick a voice profile with at least one sample.")
        letters = len(re.findall(r"\w", req.text))
        if not letters:
            raise EngineError("Qwen3-TTS cannot read any character of this text.")
        voice_print, codes = self._voice(Path(req.voice.path))
        params = _Params()
        self.lib.qt_tts_default_params(C.byref(params))
        params.text, params.lang = req.text.encode(), LANGUAGES[req.lang].encode()
        params.ref_spk_emb = voice_print.ctypes.data_as(C.POINTER(C.c_float))
        params.ref_spk_dim = len(voice_print)
        transcript = req.voice.transcript.strip()
        if req.voice.lang in LANGUAGES and transcript and codes.shape[1] <= MAX_SAMPLE_SECONDS * FRAMES_PER_SECOND:
            params.ref_text = transcript.encode()
            params.ref_codes = codes.ctypes.data_as(C.POINTER(C.c_int32))
            params.ref_T = codes.shape[1]
        limit = int(FRAMES_PER_SECOND * (letters / MIN_LETTERS_PER_S + 2))
        params.max_new_tokens = limit
        seed = int(hashlib.sha256(req.text.encode()).hexdigest()[:7], 16)
        best = None
        for take in range(MAX_TAKES):
            params.seed = seed + take
            out = _Audio()
            if self.lib.qt_synthesize(self.handle, C.byref(params), C.byref(out)):
                raise EngineError(f"Qwen3-TTS failed: {self._error()}")
            try:
                wave = np.ctypeslib.as_array(out.samples, (out.n_samples,)).copy() if out.n_samples else None
            finally:
                self.lib.qt_audio_free(C.byref(out))
            if wave is None:
                continue
            best = wave
            if len(wave) < (limit - 1) * SR / FRAMES_PER_SECOND:     # it stopped by itself
                break
        if best is None:
            raise EngineError("Qwen3-TTS produced no speech for this sentence. Try rewording it.")
        return SynthResult(audio=best.astype(np.float32), sample_rate=SR,
                           emotion_applied=req.voice.emotion == req.emotion)
