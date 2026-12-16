"""Listening: speech-to-text on a finished render, so Claude can find words that came out wrong.

Uses Whisper large-v3-turbo through the EngineManager, so it never sits in memory
next to a voice model. Each sentence is transcribed from its slice of the render
and compared with the text the engine was asked to say.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
import zlib
from typing import Callable

import numpy as np

from . import audio_utils
from .engines import EngineManager
from .engines.base import EngineError, ModelInfo
from .models_registry import Registry
from .renders import RenderStore

LISTEN_MODEL_ID = "whisper-turbo"
ASR_SR = 16000
MAX_CHUNK_S = 28.0
FLAG_BELOW = 0.75
BEAMS = 5
HINDI_MARGIN = 4.0
WHISPER_LANG = {"bn": "bengali", "hi": "hindi", "en": "english"}


class Listener:
    """Whisper wrapped with the load/unload interface EngineManager expects."""

    def __init__(self, model: ModelInfo):
        self.model = model
        self._processor = None
        self._net = None
        self._device = "cpu"
        self._dtype = None

    def load(self, device: str) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._device = device if device in ("mps", "cuda") else "cpu"
        self._dtype = torch.float16 if self._device != "cpu" else torch.float32
        self._processor = WhisperProcessor.from_pretrained(self.model.path)
        self._net = WhisperForConditionalGeneration.from_pretrained(self.model.path, dtype=self._dtype)
        self._net.to(self._device).eval()

    def unload(self) -> None:
        self._net = None
        self._processor = None

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        import torch

        if self._net is None:
            raise EngineError("Listening model is not loaded.")
        step = int(MAX_CHUNK_S * ASR_SR)
        texts = []
        for start in range(0, max(len(audio), 1), step):
            chunk = audio[start:start + step]
            if len(chunk) < int(0.2 * ASR_SR):
                continue
            feats = self._processor(chunk, sampling_rate=ASR_SR, return_tensors="pt").input_features
            feats = feats.to(self._device, dtype=self._dtype)
            # Greedy decoding often gets stuck repeating one syllable on Bangla speech
            # ("বো বো বো ..."), which flags good audio as bad. Beam search avoids that.
            with torch.inference_mode():
                ids = self._net.generate(feats, language=WHISPER_LANG.get(lang, "english"), task="transcribe",
                                         max_new_tokens=220, num_beams=BEAMS)
            texts.append(self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return " ".join(t for t in texts if t)

    # -- voice creator ----------------------------------------------------------
    def _features(self, audio: np.ndarray):
        feats = self._processor(audio[: int(MAX_CHUNK_S * ASR_SR)], sampling_rate=ASR_SR,
                                return_tensors="pt").input_features
        return feats.to(self._device, dtype=self._dtype)

    def language_scores(self, audio: np.ndarray) -> dict[str, float]:
        """Log-probabilities of Bangla, Hindi and English for a clip (Whisper's language token)."""
        import torch

        feats = self._features(audio)
        tok = self._processor.tokenizer
        start = torch.tensor([[self._net.generation_config.decoder_start_token_id]], device=self._device)
        with torch.inference_mode():
            logits = self._net(input_features=feats, decoder_input_ids=start).logits[0, -1].float()
        logp = torch.log_softmax(logits, -1)
        return {lang: float(logp[tok.convert_tokens_to_ids(f"<|{lang}|>")]) for lang in WHISPER_LANG}

    def transcribe_scored(self, audio: np.ndarray, lang: str) -> tuple[str, float]:
        """Text of a clip of up to 28 s, and Whisper's confidence: the mean log-probability of its
        words (about -0.2 for clear speech; below -0.6 the words are guesses).

        Greedy decoding is used first (about 2.5 s per clip here). Beam search is kept for text
        that repeats itself, with a length cap: unbounded beam search once ran for half an hour."""
        import torch

        if self._net is None:
            raise EngineError("Listening model is not loaded.")
        feats = self._features(audio)
        max_new = int(min(220, 20 + 25 * len(audio) / ASR_SR))
        language = WHISPER_LANG.get(lang, "english")
        with torch.inference_mode():
            seq = self._net.generate(feats, language=language, task="transcribe", max_new_tokens=max_new, num_beams=1)
            text = self._processor.batch_decode(seq, skip_special_tokens=True)[0].strip()
            if _repetitive(text):
                seq = self._net.generate(feats, language=language, task="transcribe", max_new_tokens=max_new,
                                         num_beams=BEAMS)
                text = self._processor.batch_decode(seq, skip_special_tokens=True)[0].strip()
        return text, self._confidence(feats, seq[0].tolist(), language)

    def _confidence(self, feats, generated: list[int], language: str) -> float:
        """Mean log-probability of the text tokens, scored with the full decoder prompt
        (start, language, task, no timestamps), which generate() leaves out of its result."""
        import torch

        tok = self._processor.tokenizer
        special = set(tok.all_special_ids)
        prompt = [self._net.generation_config.decoder_start_token_id] + [
            i for _, i in self._processor.get_decoder_prompt_ids(language=language, task="transcribe")]
        generated = [t for t in generated if t not in prompt[:1]]
        while generated and generated[0] in prompt:
            generated = generated[1:]
        full = prompt + generated
        if len(full) < 2:
            return -9.0
        ids = torch.tensor([full[:-1]], device=self._device)
        with torch.inference_mode():
            logits = self._net(input_features=feats, decoder_input_ids=ids).logits[0].float()
        logp = torch.log_softmax(logits, -1)
        targets = full[1:]
        picked = [float(logp[k, t]) for k, t in enumerate(targets) if k >= len(prompt) - 1 and t not in special]
        return sum(picked) / len(picked) if picked else -9.0

    def guess_language(self, audio: np.ndarray | list[np.ndarray]) -> str:
        """Bangla, Hindi or English for one clip, or for several clips of the same recording.

        Whisper's language token barely tells Bangla from Hindi: on this app's 36 Bangla samples
        it preferred Hindi 22 times, but only by up to 3.2 (log-probability), while real Hindi
        scored 11.5 in favour of Hindi. So Hindi needs a clear lead (HINDI_MARGIN); otherwise
        an Indian-language clip is taken as Bangla. Several clips vote by their median."""
        clips = audio if isinstance(audio, list) else [audio]
        scores = [self.language_scores(c) for c in clips]
        english = float(np.median([sc["en"] - max(sc["bn"], sc["hi"]) for sc in scores]))
        if english > 0:
            return "en"
        bangla_lead = float(np.median([sc["bn"] - sc["hi"] for sc in scores]))
        return "hi" if bangla_lead < -HINDI_MARGIN else "bn"


def _repetitive(text: str) -> bool:
    """True for looping output such as "বো বো বো ...": text that compresses too well."""
    data = text.encode()
    return len(data) > 40 and len(data) / len(zlib.compress(data)) > 2.4


# -- comparison ----------------------------------------------------------------
# Whisper sometimes writes Bangla speech in Devanagari letters (and the reverse). The two blocks are laid
# out in parallel (Bengali = Devanagari + 0x80), so the heard text is moved into the expected script.
_DEV_TO_BN_EXTRA = {"व": "ব", "ळ": "ল", "ऴ": "ল", "ऩ": "ন", "ऱ": "র", "ऍ": "এ", "ऑ": "ও", "ॅ": "ে", "ॉ": "ো",
                    "क़": "ক", "ख़": "খ", "ग़": "গ", "ज़": "জ", "फ़": "ফ"}
_BN_TO_DEV_EXTRA = {"ৎ": "त्", "ৰ": "र", "ৱ": "व"}


def to_script(text: str, lang: str) -> str:
    """Move Devanagari letters into Bengali for Bangla, and Bengali into Devanagari for Hindi."""
    if lang == "bn":
        lo, hi, shift, extra = 0x0900, 0x097F, 0x80, _DEV_TO_BN_EXTRA
    elif lang == "hi":
        lo, hi, shift, extra = 0x0980, 0x09FF, -0x80, _BN_TO_DEV_EXTRA
    else:
        return text
    out = []
    for ch in unicodedata.normalize("NFC", text):
        cp = ord(ch)
        if not lo <= cp <= hi or ch in "\u0964\u0965":
            out.append(ch)
        elif ch in extra:
            out.append(extra[ch])
        else:
            moved = chr(cp + shift)
            out.append(moved if unicodedata.name(moved, None) else ch)
    return unicodedata.normalize("NFC", "".join(out))


_DROP = re.compile(r"[‌‍।॥]")
_NON_WORD = re.compile(r"[^\wऀ-ॿঀ-৿]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _DROP.sub(" ", text)
    return " ".join(_NON_WORD.sub(" ", text).split())


def compare(expected: str, heard: str) -> dict:
    """Score how close the heard text is to the expected text, and list the words that differ."""
    e, h = normalize(expected), normalize(heard)
    score = difflib.SequenceMatcher(None, e, h, autojunk=False).ratio() if (e or h) else 1.0
    ew, hw = e.split(), h.split()
    missing: list[str] = []
    instead: list[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ew, hw, autojunk=False).get_opcodes():
        if op in ("replace", "delete"):
            missing += ew[i1:i2]
        if op in ("replace", "insert"):
            instead += hw[j1:j2]
    return {"score": round(score, 3), "flagged": score < FLAG_BELOW, "missing": missing, "heard_instead": instead}


def listen_task(render_id: str, renders: RenderStore, registry: Registry, manager: EngineManager
                ) -> Callable[[Callable[[int, int], None], Callable[[], bool]], dict]:
    """Build a job task that transcribes every sentence of a render."""
    model = registry.get(LISTEN_MODEL_ID)
    if model is None or model.status != "ready":
        raise EngineError("The listening model is not installed. Install 'Whisper large-v3-turbo' on the Models "
                          "page, or call install_listening from Claude.")
    record = renders.get(render_id)
    path = renders.audio_path(render_id)
    speech = [s for s in record.get("segments", []) if s.get("kind") == "speech" and s.get("end", 0) > s.get("start", 0)]

    def run(progress, cancelled) -> dict:
        audio = audio_utils.decode(path, ASR_SR)
        results = []
        progress(0, len(speech))
        with manager.use(model.info(), factory=Listener) as listener:
            for n, seg in enumerate(speech):
                if cancelled():
                    break
                a = max(0, int((seg["start"] - 0.05) * ASR_SR))
                b = min(len(audio), int((seg["end"] + 0.1) * ASR_SR))
                raw = listener.transcribe(audio[a:b], seg["lang"])
                heard = to_script(raw, seg["lang"])
                expected = seg.get("spoken") or seg["text"]
                item = {"index": seg["index"], "lang": seg["lang"], "text": seg["text"], "expected": expected,
                        "heard": heard, **compare(expected, heard)}
                if heard != raw:
                    item["heard_raw"] = raw
                results.append(item)
                progress(n + 1, len(speech))
        flagged = [r for r in results if r["flagged"]]
        return {"render_id": render_id, "sentences": results, "flagged": len(flagged),
                "average_score": round(sum(r["score"] for r in results) / len(results), 3) if results else None}

    return run
