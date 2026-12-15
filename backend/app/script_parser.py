"""Turn story text with emotion tags into a list of segments to synthesize.

Tag syntax
----------
Prefix tags in square brackets set a mode until the next tag:
    [whisper] Once upon a time...      [angry] ...      [normal] or [/whisper] resets
Suffix tags in round brackets apply only to the sentence before them:
    now i am mad at you (angry)        now i am mad at you -(angry / furious)
Other tags:
    [pause=1.5]   silence in seconds (also [pause 500ms], [pause])
    [bn] [hi] [en]   force a language until [auto] or [/bn]

Round brackets become a tag only when their content is an emotion, so
"see the map (page 2)" stays ordinary text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Literal

from .emotions import DEFAULT_EMOTION, match_emotion
from .langdetect import LANG_TAGS, detect_language

TAG_RE = re.compile(r"\[([^\[\]\n]{0,80})\]|\s*[-–—]?\s*\(([^()\n]{0,120})\)")
END_RE = re.compile(r"[.!?।॥…]+[\"'”’»)\]]*(?=\s|$)|\n")
PAUSE_RE = re.compile(
    r"^(?:pause|break|wait|বিরতি|থামো|विराम|रुको)\s*[=:]?\s*(\d+(?:\.\d+)?)?\s*(ms|s|sec|seconds?)?$"
)
DEFAULT_PAUSE_TAG = 0.5


@dataclass
class Segment:
    index: int
    kind: Literal["speech", "pause"]
    text: str
    lang: str
    emotion: str
    pause_after: float
    emotion_source: Literal["default", "prefix", "suffix"]
    lang_forced: bool
    paragraph: int

    def to_dict(self) -> dict:
        return asdict(self)


def _has_speech(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class _Parser:
    def __init__(self, default_emotion: str, default_lang: str, sentence_pause: float, paragraph_pause: float):
        self.default_emotion = default_emotion
        self.default_lang = default_lang
        self.sentence_pause = sentence_pause
        self.paragraph_pause = paragraph_pause
        self.mode = default_emotion
        self.mode_source: Literal["default", "prefix"] = "default"
        self.forced_lang: str | None = None
        self.segments: list[Segment] = []
        self.paragraph = 0
        self.partial = ""
        self.pending_override: str | None = None
        self.paragraph_start = 0

    # -- output -------------------------------------------------------------
    def _last_lang(self) -> str:
        for seg in reversed(self.segments):
            if seg.kind == "speech":
                return seg.lang
        return self.default_lang

    def emit(self, sentence: str, override: str | None = None) -> None:
        clean = " ".join(sentence.split())
        if not _has_speech(clean):
            return
        emotion, source = self.mode, self.mode_source
        if override or self.pending_override:
            emotion, source = override or self.pending_override, "suffix"
        self.pending_override = None
        lang = self.forced_lang or detect_language(clean, default=self._last_lang())
        self.segments.append(Segment(
            index=len(self.segments), kind="speech", text=clean, lang=lang, emotion=emotion,
            pause_after=self.sentence_pause, emotion_source=source,
            lang_forced=self.forced_lang is not None, paragraph=self.paragraph,
        ))

    def add_pause(self, seconds: float) -> None:
        self.segments.append(Segment(
            index=len(self.segments), kind="pause", text="", lang=self._last_lang(), emotion=self.mode,
            pause_after=seconds, emotion_source=self.mode_source, lang_forced=False, paragraph=self.paragraph,
        ))

    # -- input --------------------------------------------------------------
    def feed(self, text: str) -> None:
        self.partial += text
        while True:
            m = END_RE.search(self.partial)
            if not m:
                return
            sentence, self.partial = self.partial[:m.end()], self.partial[m.end():]
            self.emit(sentence)

    def flush(self) -> None:
        if self.partial:
            self.emit(self.partial)
        self.partial = ""

    def bracket(self, raw: str, literal: str) -> None:
        content = unicodedata.normalize("NFC", raw.strip())
        low = content.lower()
        if not low:
            self.feed(literal)
            return
        if low.startswith("/"):
            self.flush()
            name = low[1:].strip()
            if name in LANG_TAGS:
                self.forced_lang = None
            else:
                self.mode, self.mode_source = self.default_emotion, "default"
                if not name:
                    self.forced_lang = None
            return
        if low == "auto":
            self.flush()
            self.forced_lang = None
            return
        if low in LANG_TAGS:
            self.flush()
            self.forced_lang = LANG_TAGS[low]
            return
        pause = PAUSE_RE.match(low)
        if pause:
            self.flush()
            value = float(pause.group(1)) if pause.group(1) else DEFAULT_PAUSE_TAG
            if pause.group(2) == "ms":
                value /= 1000.0
            self.add_pause(min(value, 30.0))
            return
        emotion = match_emotion(content)
        if emotion:
            self.flush()
            if emotion == self.default_emotion:
                self.mode, self.mode_source = emotion, "default"
            else:
                self.mode, self.mode_source = emotion, "prefix"
            return
        self.feed(literal)

    def paren(self, raw: str, literal: str) -> None:
        emotion = match_emotion(raw)
        if not emotion:
            self.feed(literal)
            return
        if _has_speech(self.partial):
            self.emit(self.partial, override=emotion)
            self.partial = ""
            return
        self.partial = ""
        # Tag after the sentence end, e.g. "mad at you. (angry)": attach to the previous sentence.
        for seg in reversed(self.segments[self.paragraph_start:]):
            if seg.kind != "speech":
                continue
            if seg.emotion_source != "suffix":
                seg.emotion, seg.emotion_source = emotion, "suffix"
                return
            break
        self.pending_override = emotion

    def run(self, text: str) -> list[Segment]:
        text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
        paragraphs = [p for p in re.split(r"\n[ \t]*\n", text) if p.strip()]
        for p_idx, para in enumerate(paragraphs):
            self.paragraph = p_idx
            self.paragraph_start = len(self.segments)
            self.partial = ""
            self.pending_override = None
            pos = 0
            for m in TAG_RE.finditer(para):
                self.feed(para[pos:m.start()])
                pos = m.end()
                if m.group(1) is not None:
                    self.bracket(m.group(1), m.group(0))
                else:
                    self.paren(m.group(2), m.group(0))
            self.feed(para[pos:])
            self.flush()
            if len(self.segments) > self.paragraph_start:
                last = self.segments[-1]
                if last.kind == "speech":
                    last.pause_after = self.paragraph_pause
        if self.segments and self.segments[-1].kind == "speech":
            self.segments[-1].pause_after = 0.0
        for i, seg in enumerate(self.segments):
            seg.index = i
        return self.segments


def parse(
    text: str,
    default_emotion: str = DEFAULT_EMOTION,
    default_lang: str = "en",
    sentence_pause: float = 0.25,
    paragraph_pause: float = 0.6,
) -> list[Segment]:
    return _Parser(default_emotion, default_lang, sentence_pause, paragraph_pause).run(text)
