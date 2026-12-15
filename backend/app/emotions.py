"""Emotion vocabulary, multilingual aliases, prosody presets and description templates.

Every emotion has one canonical English name. Tags in the text may use the
canonical name or any alias in English, Bangla or Hindi.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_EMOTION = "neutral"

# Canonical emotion -> aliases (lower case, NFC). The canonical name is an alias of itself.
ALIASES: dict[str, list[str]] = {
    "neutral": ["neutral", "normal", "default", "plain", "regular",
                "স্বাভাবিক", "সাধারণ", "सामान्य", "साधारण"],
    "narration": ["narration", "narrate", "narrator", "narrating", "story", "storytelling", "storyteller",
                  "বর্ণনা", "গল্প", "কথক", "कथा", "कहानी", "वर्णन", "कथावाचक"],
    "happy": ["happy", "happily", "joy", "joyful", "glad", "cheerful", "smiling", "laughing", "laugh",
              "খুশি", "আনন্দ", "আনন্দিত", "আনন্দে", "হাসি", "হেসে", "হাসতে হাসতে",
              "खुश", "खुशी", "प्रसन्न", "हँसते", "हंसते", "हँसते हुए", "हंसते हुए"],
    "sad": ["sad", "sadly", "sorrow", "sorrowful", "unhappy", "crying", "cry", "upset", "tearful",
            "দুঃখ", "দুঃখী", "দুঃখিত", "দুঃখে", "কান্না", "কেঁদে", "মন খারাপ",
            "उदास", "दुखी", "दुख", "दुःखी", "रोते", "रोते हुए"],
    "angry": ["angry", "angrily", "anger", "mad", "furious", "rage", "annoyed", "irritated",
              "রাগ", "রাগী", "রেগে", "রাগান্বিত", "রাগে", "ক্রুদ্ধ", "ক্ষিপ্ত",
              "गुस्सा", "गुस्से", "गुस्से में", "क्रोध", "क्रोधित", "नाराज़", "नाराज"],
    "fear": ["fear", "afraid", "scared", "fearful", "nervous", "terrified", "frightened",
             "ভয়", "ভয়ে", "ভীত", "ভয় পেয়ে", "डर", "डरा", "डरे", "डरते हुए", "डर से", "भय", "भयभीत"],
    "surprise": ["surprise", "surprised", "shocked", "amazed", "astonished",
                 "অবাক", "বিস্মিত", "বিস্ময়ে", "আশ্চর্য", "हैरान", "आश्चर्य", "चकित", "आश्चर्यचकित"],
    "whisper": ["whisper", "whispering", "whispered", "whispers", "hush", "hushed",
                "ফিসফিস", "ফিসফিসিয়ে", "ফিসফিস করে", "ফিস ফিস", "চুপিচুপি", "চুপি চুপি",
                "फुसफुसाकर", "फुसफुसाते", "फुसफुसाते हुए", "फुसफुसाहट", "कानाफूसी"],
    "shout": ["shout", "shouting", "shouted", "yell", "yelling", "scream", "screaming", "loud", "loudly",
              "চিৎকার", "চিৎকার করে", "চেঁচিয়ে", "চিল্লিয়ে", "चिल्लाकर", "चिल्लाते हुए", "चिल्लाना", "चीख", "चीखकर"],
    "excited": ["excited", "excitedly", "excitement", "thrilled", "enthusiastic",
                "উত্তেজিত", "উচ্ছ্বসিত", "উত্তেজনায়", "उत्साहित", "उत्साह", "उत्साह से"],
    "calm": ["calm", "calmly", "gentle", "gently", "peaceful", "relaxed", "soothing",
             "শান্ত", "শান্তভাবে", "শান্ত স্বরে", "शांत", "शान्त", "शांति से"],
}

EMOTIONS: list[str] = list(ALIASES)

# Words that may surround an emotion word inside a tag, e.g. "(in an angry voice)".
FILLER = {
    "in", "a", "an", "the", "with", "voice", "tone", "mood", "way", "manner", "very", "slightly",
    "little", "bit", "more", "really", "so", "too", "and", "kind", "of", "sound", "sounding",
    "স্বরে", "গলায়", "ভাবে", "করে", "খুব", "একটু", "সুরে",
    "आवाज़", "आवाज", "में", "से", "सुर", "बहुत", "थोड़ा", "हुए", "स्वर",
}

_ALIAS_TO_EMOTION: dict[str, str] = {}
for _emotion, _aliases in ALIASES.items():
    for _alias in _aliases:
        _ALIAS_TO_EMOTION[unicodedata.normalize("NFC", _alias.lower())] = _emotion

_MULTIWORD = sorted((a for a in _ALIAS_TO_EMOTION if " " in a), key=len, reverse=True)
_PART_SPLIT = re.compile(r"[/,|;]+")


def _match_part(part: str) -> str | None:
    """Return the emotion if the whole part is emotion words plus filler words."""
    text = unicodedata.normalize("NFC", part.strip().lower())
    text = text.strip(" -–—:.!?।")
    if not text:
        return None
    if text in _ALIAS_TO_EMOTION:
        return _ALIAS_TO_EMOTION[text]
    found: str | None = None
    # Replace multi-word aliases with a single placeholder token.
    for alias in _MULTIWORD:
        if alias in text:
            found = found or _ALIAS_TO_EMOTION[alias]
            text = text.replace(alias, " ")
    for token in text.split():
        if token in _ALIAS_TO_EMOTION:
            found = found or _ALIAS_TO_EMOTION[token]
        elif token not in FILLER:
            return None
    return found


def match_emotion(tag_content: str) -> str | None:
    """Map tag content such as "angry / different types of moods" to a canonical emotion.

    Only the first part (split on / , | ;) decides. The tag counts as an emotion
    only when that part has nothing except emotion words and filler words, so
    ordinary text in brackets such as "(see page 2)" is never treated as a tag.
    """
    parts = [p for p in _PART_SPLIT.split(tag_content) if p.strip()]
    if not parts:
        return None
    return _match_part(parts[0])


@dataclass(frozen=True)
class Prosody:
    """DSP fallback applied when an engine cannot express the emotion itself."""

    speed: float = 1.0          # tempo factor, 1.0 = unchanged
    pitch: float = 0.0          # semitones
    gain_db: float = 0.0
    whisper: bool = False       # replace voicing with noise (approximate whisper)


PROSODY: dict[str, Prosody] = {
    "neutral": Prosody(),
    "narration": Prosody(speed=0.95),
    "happy": Prosody(speed=1.06, pitch=1.0, gain_db=1.0),
    "sad": Prosody(speed=0.88, pitch=-1.0, gain_db=-2.0),
    "angry": Prosody(speed=1.08, pitch=0.5, gain_db=3.0),
    "fear": Prosody(speed=1.1, pitch=1.0, gain_db=-1.0),
    "surprise": Prosody(speed=1.04, pitch=1.5, gain_db=1.0),
    "whisper": Prosody(speed=0.95, gain_db=-4.0, whisper=True),
    "shout": Prosody(speed=1.05, pitch=1.0, gain_db=4.0),
    "excited": Prosody(speed=1.1, pitch=1.5, gain_db=2.0),
    "calm": Prosody(speed=0.92, pitch=-0.5, gain_db=-1.0),
}

# Phrases used to build text descriptions for description-controlled engines (Parler-TTS).
DESCRIPTION: dict[str, str] = {
    "neutral": "speaks in a clear, natural tone at a moderate pace",
    "narration": "narrates a story in an expressive, engaging storytelling tone at a moderate pace",
    "happy": "speaks in a happy, cheerful tone with a bright, lively voice",
    "sad": "speaks in a sad, sorrowful tone, slowly and softly",
    "angry": "speaks in an angry, intense tone with a sharp, forceful voice",
    "fear": "speaks in a fearful, nervous tone with a trembling voice",
    "surprise": "speaks in a surprised, astonished tone",
    "whisper": "whispers in a hushed, breathy, very soft voice, slowly",
    "shout": "shouts loudly in a powerful, high-energy voice",
    "excited": "speaks in an excited, enthusiastic tone, slightly fast",
    "calm": "speaks in a calm, gentle and soothing tone, slowly",
}


def is_emotion(name: str) -> bool:
    return name in ALIASES
