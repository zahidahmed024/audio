"""FastAPI app: REST API for the studio UI, and the built UI itself."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import FRONTEND_DIST, OUTPUTS_DIR, Settings, load_settings, resolve_device, save_settings
from .emotions import ALIASES, EMOTIONS, PROSODY
from .engines import EngineManager, create_engine
from .engines.base import EngineError
from .jobs import JobQueue
from .langdetect import LANGUAGE_NAMES, LANGUAGES
from .models_registry import CATALOG, ConfirmRequired, ModelError, Registry, hf_login, hf_status
from .render import Renderer, RenderOptions
from .script_parser import Segment, parse
from .voices import SCRIPTS, VoiceError, VoiceStore

app = FastAPI(title="Voice Studio", version="0.1.0")
registry = Registry()
voices = VoiceStore()
manager = EngineManager(lambda: resolve_device(load_settings().device))
renderer = Renderer(registry, manager, voices)
jobs = JobQueue(renderer)


def bad_request(exc: Exception, status: int = 400):
    raise HTTPException(status_code=status, detail=str(exc))


# -- meta -----------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"ok": True, "device": resolve_device(load_settings().device), "loaded_model": manager.loaded_id}


@app.get("/api/meta")
def meta():
    return {
        "languages": [{"code": c, "name": LANGUAGE_NAMES[c]} for c in LANGUAGES],
        "emotions": [{"name": e, "aliases": ALIASES[e]} for e in EMOTIONS],
        "prosody": {k: v.__dict__ for k, v in PROSODY.items()},
        "scripts": SCRIPTS,
    }


@app.get("/api/settings")
def get_settings():
    return load_settings()


@app.put("/api/settings")
def put_settings(settings: Settings):
    if settings.device != load_settings().device:
        manager.unload()
    return save_settings(settings)


# -- text -----------------------------------------------------------------
class ParseRequest(BaseModel):
    text: str = Field(max_length=200_000)
    voice_id: str | None = None
    speaker: str | None = None
    speed: float = 1.0
    engines: dict[str, str] = Field(default_factory=dict)


def _segments(req: ParseRequest) -> list[Segment]:
    s = load_settings()
    return parse(req.text, default_emotion=s.default_emotion, sentence_pause=s.sentence_pause,
                 paragraph_pause=s.paragraph_pause)


def _options(req: ParseRequest) -> RenderOptions:
    return RenderOptions(voice_id=req.voice_id or None, speaker=req.speaker or None,
                         speed=max(0.5, min(2.0, req.speed)), engines=req.engines)


@app.post("/api/parse")
def parse_text(req: ParseRequest):
    segments = _segments(req)
    return {"segments": [p.to_dict() for p in renderer.plan(segments, _options(req))]}


class RenderRequest(ParseRequest):
    format: str | None = None
    title: str | None = None


@app.post("/api/render")
def render(req: RenderRequest):
    segments = _segments(req)
    if not any(s.kind == "speech" for s in segments):
        bad_request(ValueError("Nothing to read: the text is empty."))
    plans = renderer.plan(segments, _options(req))
    errors = [p for p in plans if p.error]
    if errors:
        bad_request(ValueError(f"Segment {errors[0].index + 1}: {errors[0].error}"))
    title = req.title or next(s.text for s in segments if s.kind == "speech")
    job = jobs.submit("render", title, segments, _options(req), req.format or load_settings().output_format)
    return job.to_dict()


class PreviewRequest(ParseRequest):
    index: int


@app.post("/api/preview")
def preview(req: PreviewRequest):
    segments = _segments(req)
    seg = next((s for s in segments if s.index == req.index and s.kind == "speech"), None)
    if seg is None:
        bad_request(ValueError("Segment not found. The text may have changed."))
    seg.pause_after = 0.0
    job = jobs.submit("preview", seg.text, [seg], _options(req), "wav")
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs():
    return [j.to_dict() for j in jobs.list() if j.kind == "render"]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = jobs.cancel(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return job.to_dict()


@app.get("/api/jobs/{job_id}/audio")
def job_audio(job_id: str, download: bool = False):
    job = jobs.get(job_id)
    if not job or not job.output:
        raise HTTPException(404, "Audio not ready.")
    path = OUTPUTS_DIR / job.output
    media = "audio/mpeg" if path.suffix == ".mp3" else "audio/wav"
    filename = f"voice-studio-{job.id}{path.suffix}" if download else None
    return FileResponse(path, media_type=media, filename=filename)


# -- voices ---------------------------------------------------------------
class VoiceCreate(BaseModel):
    name: str
    consent: bool


@app.get("/api/voices")
def list_voices():
    return [v.model_dump() for v in voices.list()]


@app.post("/api/voices")
def create_voice(req: VoiceCreate):
    try:
        return voices.create(req.name, req.consent).model_dump()
    except VoiceError as exc:
        bad_request(exc)


@app.patch("/api/voices/{voice_id}")
def rename_voice(voice_id: str, req: VoiceCreate):
    try:
        return voices.rename(voice_id, req.name).model_dump()
    except VoiceError as exc:
        bad_request(exc, 404)


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    try:
        voices.delete(voice_id)
    except VoiceError as exc:
        bad_request(exc, 404)
    return {"ok": True}


@app.post("/api/voices/{voice_id}/samples")
def add_sample(voice_id: str, file: UploadFile = File(...), emotion: str = Form(...), lang: str = Form(...),
               transcript: str = Form(...)):
    suffix = Path(file.filename or "audio").suffix[:10] or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
        tmp_path = Path(tmp.name)
    try:
        if tmp_path.stat().st_size > 50 * 1024 * 1024:
            bad_request(ValueError("File is too large (over 50 MB)."))
        return voices.add_sample(voice_id, tmp_path, emotion, lang, transcript).model_dump()
    except VoiceError as exc:
        bad_request(exc)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.delete("/api/voices/{voice_id}/samples/{sample_id}")
def delete_sample(voice_id: str, sample_id: str):
    try:
        voices.delete_sample(voice_id, sample_id)
    except VoiceError as exc:
        bad_request(exc, 404)
    return {"ok": True}


@app.get("/api/voices/{voice_id}/samples/{sample_id}/audio")
def sample_audio(voice_id: str, sample_id: str):
    try:
        return FileResponse(voices.sample_path(voice_id, sample_id), media_type="audio/wav")
    except VoiceError as exc:
        bad_request(exc, 404)


# -- models ---------------------------------------------------------------
class InstallRequest(BaseModel):
    repo: str
    languages: list[str] | None = None
    confirm: bool = False
    name: str | None = None


def _model_view(m) -> dict:
    d = m.model_dump()
    try:
        caps = create_engine(m.info()).caps
        d["caps"] = {"cloning": caps.cloning, "emotion_mode": caps.emotion_mode, "speakers": caps.speakers}
    except EngineError:
        d["caps"] = None
    return d


@app.get("/api/models")
def list_models():
    installed = registry.list()
    ids = {m.id for m in installed}
    return {
        "installed": [_model_view(m) for m in installed],
        "catalog": [dict(c.model_dump(), installed=c.id in ids) for c in CATALOG],
        "defaults": load_settings().default_engine,
        "loaded": manager.loaded_id,
    }


@app.get("/api/models/search")
def search_models(q: str = "", lang: str | None = None):
    try:
        return registry.search(q, lang if lang in LANGUAGES else None)
    except Exception as exc:  # network
        bad_request(exc, 502)


@app.get("/api/models/inspect")
def inspect_model(repo: str):
    try:
        return registry.inspect(repo).model_dump()
    except ModelError as exc:
        bad_request(exc)


@app.post("/api/models/install")
def install_model(req: InstallRequest):
    try:
        return registry.install(req.repo, req.languages, req.confirm, req.name).model_dump()
    except ConfirmRequired as exc:
        raise HTTPException(409, {"confirm": exc.reasons})
    except ModelError as exc:
        bad_request(exc)


@app.delete("/api/models/{model_id}")
def remove_model(model_id: str):
    if manager.loaded_id == model_id:
        manager.unload()
    try:
        registry.remove(model_id)
    except ModelError as exc:
        bad_request(exc, 404)
    return {"ok": True}


@app.post("/api/models/unload")
def unload_model():
    manager.unload()
    return {"ok": True}


class TokenRequest(BaseModel):
    token: str


@app.get("/api/hf/status")
def get_hf_status():
    return hf_status()


@app.post("/api/hf/login")
def post_hf_login(req: TokenRequest):
    try:
        return hf_login(req.token)
    except Exception as exc:
        bad_request(ValueError(f"Login failed: {exc}"))


# -- UI -------------------------------------------------------------------
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="ui")
