"""Background render queue. One worker thread, because only one model fits in memory."""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from . import audio_utils
from .config import OUTPUT_SR, OUTPUTS_DIR
from .engines.base import EngineError
from .render import RenderCancelled, Renderer, RenderOptions, SegmentPlan
from .renders import RenderStore
from .script_parser import Segment

# A task gets progress(done, total) and cancelled() callbacks and returns a JSON-able result.
TaskFn = Callable[[Callable[[int, int], None], Callable[[], bool]], Any]

MAX_JOBS = 100


@dataclass
class Job:
    id: str
    kind: Literal["render", "preview", "listen", "analyze", "transcribe", "library"]
    title: str
    segments: list[Segment]
    options: RenderOptions
    fmt: str
    status: Literal["queued", "running", "done", "error", "cancelled"] = "queued"
    done: int = 0
    total: int = 0
    plans: list[SegmentPlan] = field(default_factory=list)
    error: str | None = None
    output: str | None = None
    duration: float = 0.0
    created: float = field(default_factory=time.time)
    finished: float | None = None
    cancel_requested: bool = False
    meta: dict = field(default_factory=dict)      # render record fields: text, voice, source
    task: TaskFn | None = None
    result: Any = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "status": self.status, "done": self.done,
            "total": self.total, "progress": (self.done / self.total) if self.total else 0.0,
            "error": self.error, "output": self.output, "duration": self.duration, "created": self.created,
            "finished": self.finished, "segments": [p.to_dict() for p in self.plans],
            "source": self.meta.get("source"), "result": self.result,
        }


class JobQueue:
    def __init__(self, renderer: Renderer, renders: RenderStore | None = None):
        self.renderer = renderer
        self.renders = renders or RenderStore()
        self.jobs: dict[str, Job] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True, name="render-worker").start()

    def submit(self, kind: str, title: str, segments: list[Segment], options: RenderOptions, fmt: str,
               meta: dict | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, title=title[:80], segments=segments, options=options,
                  fmt=fmt if fmt in ("wav", "mp3") else "wav",
                  total=sum(1 for s in segments if s.kind == "speech"), meta=meta or {})
        return self._enqueue(job)

    def submit_task(self, kind: str, title: str, task: TaskFn) -> Job:
        """Run any work on the render worker, so it never overlaps with model use for rendering."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, title=title[:80], segments=[], options=RenderOptions(),
                  fmt="wav", task=task)
        return self._enqueue(job)

    def _enqueue(self, job: Job) -> Job:
        with self._lock:
            self.jobs[job.id] = job
            if len(self.jobs) > MAX_JOBS:
                for old in sorted(self.jobs.values(), key=lambda j: j.created)[: len(self.jobs) - MAX_JOBS]:
                    if old.status not in ("queued", "running"):
                        self.jobs.pop(old.id, None)
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)

    def cancel(self, job_id: str) -> Job | None:
        job = self.jobs.get(job_id)
        if job and job.status in ("queued", "running"):
            job.cancel_requested = True
            if job.status == "queued":
                job.status, job.finished = "cancelled", time.time()
        return job

    def _worker(self) -> None:
        while True:
            job = self.jobs.get(self._queue.get())
            if job is None or job.status != "queued":
                continue
            job.status = "running"

            def progress(done, total, plans, job=job):
                job.done, job.total, job.plans = done, total, plans

            try:
                if job.task is not None:
                    def task_progress(done, total, job=job):
                        job.done, job.total = done, total

                    job.result = job.task(task_progress, lambda job=job: job.cancel_requested)
                    job.status = "done"
                    continue
                audio, plans = self.renderer.render(job.segments, job.options, progress,
                                                    cancelled=lambda job=job: job.cancel_requested)
                job.plans = plans
                name = f"{job.id}.{job.fmt}"
                audio_utils.write(audio, OUTPUT_SR, OUTPUTS_DIR / name, fmt=job.fmt)
                job.output, job.duration = name, round(len(audio) / OUTPUT_SR, 2)
                job.status = "done"
                if job.kind == "render":
                    self._record(job)
            except RenderCancelled:
                job.status = "cancelled"
            except (EngineError, audio_utils.AudioError, ValueError, OSError) as exc:
                job.status, job.error = "error", str(exc)
            except Exception as exc:  # engine internals can raise anything; keep the worker alive
                traceback.print_exc()
                job.status, job.error = "error", f"{type(exc).__name__}: {exc}"
            finally:
                job.finished = time.time()

    def _record(self, job: Job) -> None:
        try:
            self.renders.save({
                "id": job.id, "title": job.title, "created": job.created, "duration": job.duration,
                "format": job.fmt, "file": job.output, "speed": job.options.speed,
                "engines": job.options.engines, **job.meta,
                "segments": [p.to_dict() for p in job.plans],
            })
        except OSError:
            traceback.print_exc()
