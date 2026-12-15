"""The Studio editor's text, kept on the server so Claude and the browser share one draft."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .config import DATA

DRAFT_FILE = DATA / "studio.json"


class StudioDraft(BaseModel):
    text: str = ""
    voice_id: str | None = None
    speed: float = 1.0
    version: int = 0
    updated_by: Literal["user", "claude"] = "user"
    updated_at: str = ""


class DraftUpdate(BaseModel):
    text: str = Field(max_length=200_000)
    voice_id: str | None = None
    speed: float | None = None
    by: Literal["user", "claude"] = "user"
    base_version: int | None = None   # reject the write if someone else saved since this version


class DraftConflict(Exception):
    def __init__(self, current: StudioDraft):
        super().__init__("The story was changed elsewhere. Reload it first.")
        self.current = current


class DraftStore:
    def __init__(self, path: Path = DRAFT_FILE):
        self.path = path
        self._lock = threading.Lock()

    def get(self) -> StudioDraft:
        if not self.path.exists():
            return StudioDraft()
        try:
            return StudioDraft.model_validate_json(self.path.read_text(encoding="utf-8"))
        except ValueError:
            return StudioDraft()

    def put(self, update: DraftUpdate) -> StudioDraft:
        with self._lock:
            current = self.get()
            if update.base_version is not None and update.base_version != current.version:
                raise DraftConflict(current)
            draft = StudioDraft(
                text=update.text,
                voice_id=update.voice_id if "voice_id" in update.model_fields_set else current.voice_id,
                speed=update.speed if update.speed is not None else current.speed,
                version=current.version + 1,
                updated_by=update.by,
                updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(self.path)
            return draft
