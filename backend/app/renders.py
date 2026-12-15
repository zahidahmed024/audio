"""Finished renders kept on disk: the audio file plus a JSON record next to it in data/outputs."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from .config import OUTPUTS_DIR


class RenderNotFound(LookupError):
    pass


def _safe_id(render_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", render_id or ""):
        raise RenderNotFound("Render not found.")
    return render_id


class RenderStore:
    def __init__(self, root: Path = OUTPUTS_DIR):
        self.root = root
        self._lock = threading.Lock()

    def save(self, record: dict) -> None:
        path = self.root / f"{_safe_id(record['id'])}.json"
        tmp = path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)

    def get(self, render_id: str) -> dict:
        path = self.root / f"{_safe_id(render_id)}.json"
        if not path.exists():
            raise RenderNotFound("Render not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self, limit: int = 50) -> list[dict]:
        records = []
        for p in self.root.glob("*.json"):
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if (self.root / r.get("file", "")).exists():
                records.append({k: v for k, v in r.items() if k != "segments"} | {"sentences": len(
                    [s for s in r.get("segments", []) if s.get("kind") == "speech"])})
        records.sort(key=lambda r: r.get("created", 0), reverse=True)
        return records[:limit]

    def audio_path(self, render_id: str) -> Path:
        record = self.get(render_id)
        path = self.root / record["file"]
        if not path.exists():
            raise RenderNotFound("The audio file of this render is missing.")
        return path

    def delete(self, render_id: str) -> None:
        record = self.get(render_id)
        with self._lock:
            (self.root / record["file"]).unlink(missing_ok=True)
            (self.root / f"{render_id}.json").unlink(missing_ok=True)
