"""Licence status: may audio made with a voice (or a model) be used commercially?

Voices store their licence as free text ("CC BY 4.0", "My own voice", "IndicTTS licence ...").
`licence_status` reads that text conservatively: anything it does not recognise is "unconfirmed",
never "commercial".
"""

from __future__ import annotations

import re
from typing import Literal

Status = Literal["commercial", "share-alike", "restricted", "unconfirmed"]

LABELS: dict[str, str] = {
    "commercial": "Commercial use OK",
    "share-alike": "Commercial use OK, share-alike",
    "restricted": "Not for commercial use",
    "unconfirmed": "Licence not confirmed",
}

# The user's own statements, offered as suggestions in the voice form.
OWN_VOICE = ("my own voice", "own voice", "speaker's written permission", "speakers written permission",
             "written permission")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9.]+", text.lower().replace("-", " ").replace("_", " ").replace("/", " "))


def licence_status(text: str | None) -> Status:
    """Classify a licence text. Unknown or empty text is "unconfirmed"."""
    raw = (text or "").strip().lower()
    if not raw:
        return "unconfirmed"
    tokens = _tokens(raw)
    words = " ".join(tokens)
    if ("nc" in tokens or "noncommercial" in tokens or "non commercial" in words
            or "nd" in tokens or "noderivatives" in tokens or "no derivatives" in words):
        return "restricted"
    if "not confirmed" in words or "unconfirmed" in words:
        return "unconfirmed"
    if "sa" in tokens or "sharealike" in tokens or "share alike" in words:
        return "share-alike"
    if any(raw.startswith(s) for s in OWN_VOICE):
        return "commercial"
    if "cc0" in tokens or "public domain" in words or "pddl" in tokens:
        return "commercial"
    if ("cc" in tokens and "by" in tokens) or "attribution" in tokens:
        return "commercial"
    if tokens and tokens[0] in ("apache", "mit", "bsd"):
        return "commercial"
    return "unconfirmed"


def allowed_in_library(spdx: str) -> bool:
    """Voice library sources: commercial use, and no share-alike (the user's rule)."""
    return licence_status(spdx) == "commercial"


def display_name(spdx: str) -> str:
    """'CC-BY-4.0' -> 'CC BY 4.0', 'CC-BY-SA-4.0' -> 'CC BY-SA 4.0', 'CC0-1.0' -> 'CC0 1.0'."""
    parts = spdx.strip().split("-")
    if len(parts) >= 3 and parts[0].upper() == "CC" and re.fullmatch(r"\d\.\d", parts[-1]):
        return f"CC {'-'.join(parts[1:-1]).upper()} {parts[-1]}"
    if len(parts) == 2 and parts[0].upper() == "CC0":
        return f"CC0 {parts[1]}"
    return spdx
