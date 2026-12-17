"""The curated list of voice sources (catalog.json).

Only sources whose licence allows commercial use without share-alike terms are offered. The rule is
checked again here, so an entry edited by hand with another licence is shown as disabled rather than
fetched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ..licences import allowed_in_library, display_name, licence_status

CATALOG_PATH = Path(__file__).with_name("catalog.json")


class Source(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,39}$")
    name: str
    description: str
    home: str
    licence: str                       # SPDX id, e.g. "CC-BY-4.0"
    licence_page: str
    credit: str                        # attribution line; "{speaker}" is replaced by the dataset's speaker id
    languages: list[Literal["bn", "hi", "en"]]
    accent: str | None = None
    moods: list[str]
    access: Literal["open", "gated"]
    kind: Literal["subesco_tar", "hf_parquet"]
    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    download_note: str | None = None
    enabled: bool = True
    disabled_reason: str | None = None
    params: dict = Field(default_factory=dict)

    @property
    def licence_name(self) -> str:
        return display_name(self.licence)

    def credit_for(self, dataset_speaker: str) -> str:
        return self.credit.replace("{speaker}", dataset_speaker)


class CatalogError(ValueError):
    pass


def _refusal(spdx: str) -> str | None:
    if allowed_in_library(spdx):
        return None
    name = display_name(spdx)
    status = licence_status(spdx)
    if status == "share-alike":
        return f"Share-alike licences such as {name} are left out of the voice library."
    if status == "restricted":
        return f"{name} does not allow commercial use or changes, so it is not offered."
    return f"Commercial use under {name} is not confirmed, so it is not offered."


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Source]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        sources = [Source.model_validate(raw) for raw in data["sources"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CatalogError(f"The voice catalog could not be read: {exc}") from exc
    out: dict[str, Source] = {}
    for s in sources:
        if s.id in out:
            raise CatalogError(f"The voice catalog lists '{s.id}' twice.")
        reason = _refusal(s.licence)
        if reason and s.enabled:
            s.enabled, s.disabled_reason = False, reason
        out[s.id] = s
    return out
