"""Pronunciation list: words the engines say wrong, and how to write them so they come out right.

Entries are applied to each sentence before it goes to an engine. Matching is
whole-word: Python's `\\b` treats Indic vowel signs as word breaks, so explicit
lookarounds over word characters and the Bengali and Devanagari blocks are used.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
import uuid
from pathlib import Path

from pydantic import BaseModel, field_validator

from .config import DATA
from .langdetect import LANGUAGES

LEXICON_FILE = DATA / "lexicon.json"
LEX_LANGS = (*LANGUAGES, "any")
_WORDCH = r"\wऀ-ॿঀ-৿"
_FORBIDDEN = set("[]()")


class LexiconError(ValueError):
    pass


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


class LexEntry(BaseModel):
    id: str
    word: str
    say_as: str
    lang: str = "any"

    @field_validator("word", "say_as")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = _nfc(" ".join(v.split()))
        if not v:
            raise ValueError("must not be empty")
        if len(v) > 120:
            raise ValueError("is too long (120 characters at most)")
        if _FORBIDDEN & set(v):
            raise ValueError("must not contain brackets: [ ] ( ) are used for tags")
        return v

    @field_validator("lang")
    @classmethod
    def _lang(cls, v: str) -> str:
        if v not in LEX_LANGS:
            raise ValueError(f"must be one of {', '.join(LEX_LANGS)}")
        return v


class Lexicon:
    def __init__(self, path: Path = LEXICON_FILE):
        self.path = path
        self._lock = threading.Lock()
        self._cache: tuple[float, list[LexEntry]] | None = None

    def list(self) -> list[LexEntry]:
        with self._lock:
            if not self.path.exists():
                return []
            mtime = self.path.stat().st_mtime
            if self._cache and self._cache[0] == mtime:
                return list(self._cache[1])
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                entries = [LexEntry.model_validate(e) for e in raw]
            except ValueError:
                entries = []
            self._cache = (mtime, entries)
            return list(entries)

    def _write(self, entries: list[LexEntry]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([e.model_dump() for e in entries], ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self._cache = None

    def set(self, word: str, say_as: str, lang: str = "any") -> LexEntry:
        """Add an entry, or replace the one with the same word and language."""
        try:
            entry = LexEntry(id=uuid.uuid4().hex[:12], word=word, say_as=say_as, lang=lang)
        except ValueError as exc:
            raise LexiconError(_first_error(exc)) from exc
        entries = self.list()
        with self._lock:
            for i, e in enumerate(entries):
                if e.word.casefold() == entry.word.casefold() and e.lang == entry.lang:
                    entry.id = e.id
                    entries[i] = entry
                    break
            else:
                entries.append(entry)
            self._write(entries)
        return entry

    def remove(self, entry_id: str) -> None:
        entries = self.list()
        kept = [e for e in entries if e.id != entry_id]
        if len(kept) == len(entries):
            raise LexiconError("Pronunciation entry not found.")
        with self._lock:
            self._write(kept)

    def find(self, word: str, lang: str = "any") -> LexEntry | None:
        word = _nfc(word).casefold()
        return next((e for e in self.list() if e.word.casefold() == word and e.lang == lang), None)

    def apply(self, text: str, lang: str) -> tuple[str, list[LexEntry]]:
        """Return the text as it should be spoken, and the entries that matched."""
        text = _nfc(text)
        by_word: dict[str, LexEntry] = {}
        # A language-specific entry wins over an "any" entry for the same word.
        for e in sorted(self.list(), key=lambda e: e.lang != "any"):
            if e.lang in (lang, "any"):
                by_word[e.word.casefold()] = e
        if not by_word:
            return text, []
        # One pass, longest words first, so a replacement is never rewritten by another entry.
        words = sorted(by_word.values(), key=lambda e: -len(e.word))
        pattern = re.compile(
            rf"(?<![{_WORDCH}])(?:{'|'.join(re.escape(e.word) for e in words)})(?![{_WORDCH}])", re.IGNORECASE)
        hits: dict[str, LexEntry] = {}

        def swap(m: re.Match) -> str:
            e = by_word.get(m.group(0).casefold())
            if e is None:
                return m.group(0)
            hits[e.id] = e
            return e.say_as

        return pattern.sub(swap, text), list(hits.values())


def _first_error(exc: Exception) -> str:
    errors = getattr(exc, "errors", None)
    if callable(errors):
        err = errors()[0]
        field = ".".join(str(p) for p in err.get("loc", ()))
        msg = str(err.get("msg", "")).removeprefix("Value error, ")
        return f"{field.replace('say_as', 'say as').capitalize()} {msg}."
    return str(exc)
