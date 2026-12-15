"""Language detection by Unicode script: Bangla, Hindi (Devanagari) or English (Latin)."""

from __future__ import annotations

import unicodedata

LANGUAGES = ("bn", "hi", "en")
LANGUAGE_NAMES = {"bn": "Bangla", "hi": "Hindi", "en": "English"}

# Tag spellings that force a language.
LANG_TAGS: dict[str, str] = {
    "bn": "bn", "bangla": "bn", "bengali": "bn", "বাংলা": "bn",
    "hi": "hi", "hindi": "hi", "हिंदी": "hi", "हिन्दी": "hi",
    "en": "en", "english": "en", "ইংরেজি": "en", "अंग्रेज़ी": "en", "अंग्रेजी": "en",
}


def script_counts(text: str) -> dict[str, int]:
    """Count letters and combining marks per script. Punctuation (like the danda) is ignored."""
    counts = {"bn": 0, "hi": 0, "en": 0}
    for ch in text:
        if not unicodedata.category(ch).startswith(("L", "M")):
            continue
        cp = ord(ch)
        if 0x0980 <= cp <= 0x09FF:
            counts["bn"] += 1
        elif 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
            counts["hi"] += 1
        elif ch.isascii() or 0x00C0 <= cp <= 0x024F:
            counts["en"] += 1
    return counts


def detect_language(text: str, default: str = "en") -> str:
    """Return the language of the script with the most letters, or default if there are none."""
    counts = script_counts(text)
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] > 0 else default
