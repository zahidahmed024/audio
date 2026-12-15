"""FastAPI app: REST API for the studio UI, and the built UI itself."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import FRONTEND_DIST, OUTPUTS_DIR, ProsodyOverride, Settings, load_settings, resolve_device, save_settings
from .emotions import ALIASES, EMOTIONS, PROSODY
from .engines import EngineManager, create_engine
from .engines.base import EngineError
from .jobs import JobQueue
from .langdetect import LANGUAGE_NAMES, LANGUAGES
from .lexicon import LEX_LANGS, Lexicon, LexiconError
from .listen import LISTEN_MODEL_ID, listen_task
from .models_registry import CATALOG, ConfirmRequired, ModelError, Registry, hf_login, hf_status
from .render import Renderer, RenderOptions
from .renders import RenderNotFound, RenderStore
from .script_parser import Segment, parse
from .studio_draft import DraftConflict, DraftStore, DraftUpdate
from .voices import SCRIPTS, VoiceError, VoiceSound, VoiceStore

app = FastAPI(title="Voice Studio", version="0.2.0")
registry = Registry()
voices = VoiceStore()
lexicon = Lexicon()
renders = RenderStore()
drafts = DraftStore()
manager = EngineManager(lambda: resolve_device(load_settings().device))
renderer = Renderer(registry, manager, voices, lexicon)
jobs = JobQueue(renderer, renders)


def bad_request(exc: Exception, status: int = 400):
    raise HTTPException(status_code=status, detail=str(exc))


# -- meta -----------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"ok": True, "device": resolve_device(load_settings().device), "loaded_model": manager.loaded_id,
            "outputs_dir": str(OUTPUTS_DIR.resolve())}


@app.get("/api/meta")
def meta():
    return {
        "languages": [{"code": c, "name": LANGUAGE_NAMES[c]} for c in LANGUAGES],
        "emotions": [{"name": e, "aliases": ALIASES[e]} for e in EMOTIONS],
        "prosody": {k: v.__dict__ for k, v in PROSODY.items()},
        "scripts": SCRIPTS,
        "lexicon_languages": list(LEX_LANGS),
        "listen_model": LISTEN_MODEL_ID,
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
    source: Literal["studio", "claude"] = "studio"


def _voice_name(voice_id: str | None) -> str | None:
    if not voice_id:
        return None
    try:
        return voices.get(voice_id).name
    except VoiceError:
        return None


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
    meta = {"text": req.text, "voice_id": req.voice_id, "voice_name": _voice_name(req.voice_id), "source": req.source}
    job = jobs.submit("render", title, segments, _options(req), req.format or load_settings().output_format, meta)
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


class SayRequest(ParseRequest):
    text: str = Field(max_length=2_000)
    lang: str | None = None           # force a language; otherwise the script decides
    emotion: str | None = None        # mood for the whole phrase
    sound: VoiceSound | None = None   # preview a voice sound before saving it
    mood_effect: ProsodyOverride | None = None  # preview a mood effect before saving it
    force_effect: bool = False        # use the mood effect even if the voice has a sample for the mood
    as_written: bool = False          # ignore the pronunciation list


@app.post("/api/say")
def say(req: SayRequest):
    """Speak a short word or phrase. Used by the word popover, previews and Claude."""
    s = load_settings()
    text = req.text.strip()
    if req.lang in LANGUAGES:
        text = f"[{req.lang}] {text}"
    if req.emotion and req.emotion in EMOTIONS:
        text = f"[{req.emotion}] {text}"
    segments = [seg for seg in parse(text, default_emotion=s.default_emotion) if seg.kind == "speech"]
    if not segments:
        bad_request(ValueError("Nothing to say: the text is empty."))
    for seg in segments:
        seg.pause_after = 0.15
    segments[-1].pause_after = 0.0
    opts = _options(req)
    opts.sound = req.sound
    opts.force_effect = req.force_effect
    opts.use_lexicon = not req.as_written
    if req.mood_effect is not None:
        opts.prosody = {seg.emotion: req.mood_effect for seg in segments}
    plans = renderer.plan(segments, opts)
    errors = [p for p in plans if p.error]
    if errors:
        bad_request(ValueError(errors[0].error))
    job = jobs.submit("preview", req.text.strip(), segments, opts, "wav")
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


@app.get("/api/renders")
def list_renders(limit: int = 50):
    return renders.list(max(1, min(limit, 200)))


@app.get("/api/renders/{render_id}")
def get_render(render_id: str):
    try:
        return renders.get(render_id)
    except RenderNotFound as exc:
        bad_request(exc, 404)


@app.get("/api/renders/{render_id}/audio")
def render_audio(render_id: str, download: bool = False):
    try:
        path = renders.audio_path(render_id)
    except RenderNotFound as exc:
        bad_request(exc, 404)
    media = "audio/mpeg" if path.suffix == ".mp3" else "audio/wav"
    return FileResponse(path, media_type=media, filename=f"voice-studio-{render_id}{path.suffix}" if download else None)


@app.delete("/api/renders/{render_id}")
def delete_render(render_id: str):
    try:
        renders.delete(render_id)
    except RenderNotFound as exc:
        bad_request(exc, 404)
    return {"ok": True}


@app.post("/api/renders/{render_id}/listen")
def listen_render(render_id: str):
    """Transcribe each sentence of a render and compare it with the text (speech-to-text check)."""
    try:
        task = listen_task(render_id, renders, registry, manager)
    except RenderNotFound as exc:
        bad_request(exc, 404)
    except EngineError as exc:
        bad_request(exc, 409)
    return jobs.submit_task("listen", f"Listen to {render_id}", task).to_dict()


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


@app.put("/api/voices/{voice_id}/sound")
def set_voice_sound(voice_id: str, sound: VoiceSound):
    try:
        return voices.set_sound(voice_id, sound).model_dump()
    except VoiceError as exc:
        bad_request(exc, 404)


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


# -- pronunciation --------------------------------------------------------
class LexiconRequest(BaseModel):
    word: str
    say_as: str
    lang: str = "any"


@app.get("/api/lexicon")
def list_lexicon():
    return [e.model_dump() for e in lexicon.list()]


@app.post("/api/lexicon")
def set_lexicon(req: LexiconRequest):
    try:
        return lexicon.set(req.word, req.say_as, req.lang).model_dump()
    except LexiconError as exc:
        bad_request(exc)


@app.delete("/api/lexicon/{entry_id}")
def delete_lexicon(entry_id: str):
    try:
        lexicon.remove(entry_id)
    except LexiconError as exc:
        bad_request(exc, 404)
    return {"ok": True}


# -- shared studio draft ---------------------------------------------------
@app.get("/api/studio")
def get_studio():
    return drafts.get()


@app.put("/api/studio")
def put_studio(update: DraftUpdate):
    try:
        return drafts.put(update)
    except DraftConflict as exc:
        raise HTTPException(409, {"message": str(exc), "current": exc.current.model_dump()})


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
