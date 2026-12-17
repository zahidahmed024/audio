"""Credit lines for a render: the voice's source and licence, and the speech models used."""

from __future__ import annotations

from typing import Iterable

from .licences import LABELS, licence_status
from .models_registry import Registry
from .voices import VoiceProfile


def _origin(profile: VoiceProfile) -> list[str]:
    """Source, then licence unless the source line already names it."""
    parts = [profile.source] if profile.source else []
    if profile.license and profile.license not in (profile.source or ""):
        parts.append(profile.license)
    return parts


def credits_for(model_ids: Iterable[str | None], uses_voice: bool, profile: VoiceProfile | None,
                registry: Registry) -> list[dict]:
    """One entry for the voice (when its samples were used) and one per speech model."""
    out: list[dict] = []
    if uses_voice and profile is not None:
        status = licence_status(profile.license)
        out.append({"kind": "voice", "name": profile.name, "licence": profile.license, "status": status,
                    "status_label": LABELS[status], "source": profile.source,
                    "line": f"Voice: {profile.name}. " + " ".join(_origin(profile))})
    for model_id in dict.fromkeys(m for m in model_ids if m):
        m = registry.get(model_id)
        if m is None:
            continue
        status = "commercial" if m.commercial else ("restricted" if m.commercial is False else "unconfirmed")
        out.append({"kind": "model", "name": m.name, "licence": m.license, "status": status,
                    "status_label": LABELS[status], "source": f"https://huggingface.co/{m.repo}",
                    "line": f"Speech model: {m.name} ({m.repo}), {m.license}."})
    return out


def credits_text(entries: list[dict]) -> str:
    return "\n".join(e["line"] for e in entries)
