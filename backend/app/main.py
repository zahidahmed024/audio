"""FastAPI app: REST API for the studio UI, and the built UI itself."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import audio_utils
from .config import FRONTEND_DIST, OUTPUTS_DIR, ProsodyOverride, Settings, load_settings, resolve_device, save_settings
from .emotions import ALIASES, EMOTIONS, PROSODY
from .engines import EngineManager, create_engine
from .credits import credits_for, credits_text
from .engines.base import EngineError, VoiceRef
from .jobs import JobQueue
from .langdetect import LANGUAGE_NAMES, LANGUAGES
from .lexicon import LEX_LANGS, Lexicon, LexiconError
from .licences import LABELS as LICENCE_LABELS, licence_status
from .listen import LISTEN_MODEL_ID, listen_task
from .models_registry import CATALOG, ConfirmRequired, ModelError, Registry, hf_login, hf_status
from .render import Renderer, RenderOptions
from .renders import RenderNotFound, RenderStore
from .script_parser import Segment, parse
from .studio_draft import DraftConflict, DraftStore, DraftUpdate
from .voice_lab import (MAX_UPLOAD_BYTES, TEST_SENTENCES, VAD_SR, AnalyzeOptions, LabError, LabStore, analyze_task,
                        describe, transcribe_task)
from .voice_library import CACHE_LIMIT_MB, MIO_ID, LibraryError, VoiceLibrary, suggest_names
from .voice_library.fetch import MB
from .voices import SCRIPTS, SlotTaken, VoiceError, VoiceSound, VoiceStore

app = FastAPI(title="Voice Studio", version="0.2.0")
registry = Registry()
voices = VoiceStore()
lexicon = Lexicon()
renders = RenderStore()
drafts = DraftStore()
lab = LabStore()
library = VoiceLibrary()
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


def _credits(plans: list, voice_id: str | None) -> list[dict]:
    try:
        profile = voices.get(voice_id) if voice_id else None
    except VoiceError:
        profile = None
    speech = [p for p in plans if (p.kind if hasattr(p, "kind") else p.get("kind")) == "speech"]
    model_ids = [p.model_id if hasattr(p, "model_id") else p.get("model_id") for p in speech]
    uses_voice = any((p.sample if hasattr(p, "sample") else p.get("sample")) for p in speech)
    return credits_for(model_ids, uses_voice, profile, registry)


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
    meta = {"text": req.text, "voice_id": req.voice_id, "voice_name": _voice_name(req.voice_id), "source": req.source,
            "credits": _credits(plans, req.voice_id)}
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


@app.get("/api/renders/{render_id}/credits")
def render_credits(render_id: str):
    """Credit lines to publish with a render (saved when it was made; worked out again for older renders)."""
    try:
        record = renders.get(render_id)
    except RenderNotFound as exc:
        bad_request(exc, 404)
    entries = record.get("credits")
    if entries is None:
        entries = _credits(record.get("segments") or [], record.get("voice_id"))
    return {"entries": entries, "text": credits_text(entries)}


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
    source: str | None = Field(None, max_length=400)
    license: str | None = Field(None, max_length=80)


def _voice_view(v) -> dict:
    d = v.model_dump()
    d["licence_status"] = licence_status(v.license)
    d["licence_label"] = LICENCE_LABELS[d["licence_status"]]
    return d


@app.get("/api/voices")
def list_voices():
    return [_voice_view(v) for v in voices.list()]


@app.post("/api/voices")
def create_voice(req: VoiceCreate):
    try:
        return voices.create(req.name, req.consent, source=req.source, license=req.license).model_dump()
    except VoiceError as exc:
        bad_request(exc)


class VoiceUpdate(BaseModel):
    name: str | None = Field(None, max_length=60)
    description: str | None = Field(None, max_length=120)
    source: str | None = Field(None, max_length=400)
    license: str | None = Field(None, max_length=80)
    engine: str | None = Field(None, max_length=60)   # "" = the language's engine


@app.patch("/api/voices/{voice_id}")
def update_voice(voice_id: str, req: VoiceUpdate):
    if req.engine and registry.get(req.engine) is None:
        bad_request(ValueError(f"Model '{req.engine}' is not installed."))
    try:
        return _voice_view(voices.update_voice(voice_id, req.name, req.description, req.source, req.license,
                                               req.engine))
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


class SampleUpdate(BaseModel):
    transcript: str | None = Field(None, max_length=2000)
    emotion: str | None = None
    lang: str | None = None
    replace: bool = False


class TrimRequest(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)


def _sample_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs).model_dump()
    except SlotTaken as exc:
        bad_request(exc, 409)
    except (VoiceError, audio_utils.AudioError) as exc:
        bad_request(exc)


@app.patch("/api/voices/{voice_id}/samples/{sample_id}")
def update_sample(voice_id: str, sample_id: str, req: SampleUpdate):
    return _sample_call(voices.update_sample, voice_id, sample_id, req.transcript, req.emotion, req.lang, req.replace)


@app.post("/api/voices/{voice_id}/samples/{sample_id}/trim")
def trim_sample(voice_id: str, sample_id: str, req: TrimRequest):
    return _sample_call(voices.trim_sample, voice_id, sample_id, req.start, req.end)


@app.post("/api/voices/{voice_id}/samples/{sample_id}/clean")
def clean_sample(voice_id: str, sample_id: str):
    return _sample_call(voices.clean_sample, voice_id, sample_id)


@app.post("/api/voices/{voice_id}/samples/{sample_id}/reset")
def reset_sample(voice_id: str, sample_id: str):
    return _sample_call(voices.reset_sample, voice_id, sample_id)


@app.post("/api/voices/{voice_id}/samples/{sample_id}/transcribe")
def transcribe_sample(voice_id: str, sample_id: str):
    try:
        path = voices.sample_path(voice_id, sample_id)
        sample = next(x for x in voices.get(voice_id).samples if x.id == sample_id)
        task = transcribe_task(audio_utils.decode(path, VAD_SR), sample.lang, registry, manager)
    except (VoiceError, EngineError) as exc:
        bad_request(exc)
    return jobs.submit_task("transcribe", f"Transcribe sample {sample_id}", task).to_dict()


@app.get("/api/voices/{voice_id}/export")
def export_voice(voice_id: str):
    try:
        data = voices.export_zip(voice_id)
        name = voices.get(voice_id).name
    except VoiceError as exc:
        bad_request(exc, 404)
    ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "voice"
    disposition = f"attachment; filename=\"{ascii_name}.voice.zip\"; filename*=UTF-8''{quote(name)}.voice.zip"
    return Response(data, media_type="application/zip", headers={"Content-Disposition": disposition})


@app.post("/api/voices/import")
def import_voice(file: UploadFile = File(...), consent: bool = Form(...)):
    tmp = _receive_upload(file, 80 * 1024 * 1024)
    try:
        return voices.import_zip(tmp, consent).model_dump()
    except (VoiceError, audio_utils.AudioError) as exc:
        bad_request(exc)
    finally:
        tmp.unlink(missing_ok=True)


# -- voice creator ----------------------------------------------------------
def _receive_upload(file: UploadFile, limit: int) -> Path:
    """Stream an upload to a temporary file, refusing files over limit bytes."""
    suffix = Path(file.filename or "audio").suffix[:10] or ".bin"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        size = 0
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                bad_request(ValueError(f"The file is larger than {limit // (1024 * 1024)} MB."), 413)
            tmp.write(chunk)
    return Path(tmp.name)


def _lab_call(fn, *args, status: int = 400):
    try:
        return fn(*args)
    except (LabError, VoiceError, EngineError, audio_utils.AudioError) as exc:
        bad_request(exc, status)


def _start_analysis(source_id: str, options: AnalyzeOptions) -> dict:
    source = lab.get(source_id)
    source.options = options
    lab.save(source)
    task = _lab_call(analyze_task, source_id, lab, registry, manager)
    job = jobs.submit_task("analyze", f"Analyze {source.name}", task)
    source = lab.get(source_id)
    source.job_id, source.status, source.progress, source.error = job.id, "analyzing", 0.0, None
    lab.save(source)
    return describe(source)


@app.get("/api/lab/sources")
def lab_sources():
    return [describe(s) for s in lab.list()]


@app.post("/api/lab/sources")
def lab_upload(file: UploadFile = File(...), lang: str = Form("auto"), remove_music: bool = Form(False),
               group_speakers: bool = Form(False)):
    try:
        options = AnalyzeOptions(lang=lang, remove_music=remove_music, group_speakers=group_speakers)
    except ValueError as exc:
        bad_request(exc)
    tmp = _receive_upload(file, MAX_UPLOAD_BYTES)
    try:
        source = _lab_call(lab.create, tmp, file.filename or "Recording")
    finally:
        tmp.unlink(missing_ok=True)
    try:
        return _start_analysis(source.id, options)
    except HTTPException:
        lab.delete(source.id)
        raise


@app.get("/api/lab/sources/{source_id}")
def lab_source(source_id: str):
    return describe(_lab_call(lab.get, source_id, status=404))


@app.delete("/api/lab/sources/{source_id}")
def lab_delete(source_id: str):
    _lab_call(lab.delete, source_id, status=404)
    return {"ok": True}


@app.post("/api/lab/sources/{source_id}/analyze")
def lab_reanalyze(source_id: str, options: AnalyzeOptions):
    _lab_call(lab.get, source_id, status=404)
    return _start_analysis(source_id, options)


@app.get("/api/lab/sources/{source_id}/audio")
def lab_audio(source_id: str, track: str = "original"):
    return FileResponse(_lab_call(lab.track_path, source_id, track, status=404), media_type="audio/wav")


@app.get("/api/lab/sources/{source_id}/peaks")
def lab_peaks(source_id: str, start: float = 0.0, end: float = 1e9, bins: int = 1000, track: str = "original"):
    return {"peaks": _lab_call(lab.peaks, source_id, track, start, end, bins)}


class ClipUpdate(BaseModel):
    transcript: str | None = Field(None, max_length=2000)
    lang: Literal["bn", "hi", "en"] | None = None


@app.patch("/api/lab/sources/{source_id}/clips/{clip_id}")
def lab_update_clip(source_id: str, clip_id: str, req: ClipUpdate):
    return _lab_call(lab.update_clip, source_id, clip_id, req.transcript, req.lang).model_dump()


class SelectionRequest(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    track: Literal["original", "voice"] = "original"
    clip_id: str | None = None


class LabTranscribeRequest(SelectionRequest):
    lang: Literal["auto", "bn", "hi", "en"] = "auto"


@app.post("/api/lab/sources/{source_id}/transcribe")
def lab_transcribe(source_id: str, req: LabTranscribeRequest):
    audio16 = _lab_call(lab.region, source_id, req.track, req.start, req.end, VAD_SR)
    lang = req.lang if req.lang != "auto" else (lab.get(source_id).lang or "auto")

    def store(text: str, lang: str, conf: float) -> None:
        if req.clip_id:
            try:
                lab.update_clip(source_id, req.clip_id, text, lang)
            except LabError:
                pass

    task = _lab_call(transcribe_task, audio16, lang, registry, manager, store)
    return jobs.submit_task("transcribe", "Write transcript", task).to_dict()


@app.post("/api/lab/transcribe")
def lab_transcribe_file(file: UploadFile = File(...), lang: str = Form("auto")):
    """Write the transcript of a short recording (the recorder's take)."""
    if lang not in ("auto", "bn", "hi", "en"):
        bad_request(ValueError("Unknown language."))
    tmp = _receive_upload(file, 50 * 1024 * 1024)
    try:
        audio16 = audio_utils.trim_silence(_lab_call(audio_utils.decode, tmp, VAD_SR), VAD_SR)
    finally:
        tmp.unlink(missing_ok=True)
    task = _lab_call(transcribe_task, audio16, lang, registry, manager)
    return jobs.submit_task("transcribe", "Write transcript", task).to_dict()


class TryRequest(SelectionRequest):
    transcript: str = Field("", max_length=2000)
    lang: Literal["bn", "hi", "en"] = "bn"
    clean: bool = False
    engines: dict[str, str] = Field(default_factory=dict)


@app.post("/api/lab/sources/{source_id}/try")
def lab_try(source_id: str, req: TryRequest):
    """Hear the clip's voice say a test sentence, before saving the clip."""
    audio = _lab_call(lab.clip_audio, source_id, req.start, req.end, req.track, req.clean)
    path, sha = lab.write_try_clip(source_id, audio, req.transcript)
    opts = RenderOptions(engines=req.engines, reference=VoiceRef(path=path, transcript=req.transcript,
                                                                 lang=req.lang, emotion="neutral"),
                         reference_sha=sha)
    segments = [seg for seg in parse(f"[{req.lang}] {TEST_SENTENCES[req.lang]}") if seg.kind == "speech"]
    plans = renderer.plan(segments, opts)
    errors = [p for p in plans if p.error]
    if errors:
        bad_request(ValueError(errors[0].error))
    model = registry.engine_for(req.lang, req.engines.get(req.lang))
    if model and model.family == "f5" and not req.transcript.strip():
        bad_request(ValueError(f"{model.name} needs the clip's transcript. Use Write transcript first."))
    for seg in segments:
        seg.pause_after = 0.0
    return jobs.submit("preview", f"Try clip from {lab.get(source_id).name}", segments, opts, "wav").to_dict()


class NewVoice(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    consent: bool
    source: str | None = Field(None, max_length=300)
    license: str | None = Field(None, max_length=80)


class SaveClipRequest(SelectionRequest):
    transcript: str = Field(max_length=2000)
    lang: Literal["bn", "hi", "en"]
    emotion: str
    clean: bool = False
    voice_id: str | None = None
    new_voice: NewVoice | None = None


@app.post("/api/lab/sources/{source_id}/save")
def lab_save(source_id: str, req: SaveClipRequest):
    """Save a clip as a voice sample, in an existing voice or a new one."""
    audio = _lab_call(lab.clip_audio, source_id, req.start, req.end, req.track, req.clean)
    if req.new_voice is None and not req.voice_id:
        bad_request(ValueError("Choose a voice, or name a new one."))
    created = None
    if req.new_voice is not None:
        made = f"made in the voice creator from {lab.get(source_id).name}"
        source = f"{req.new_voice.source.strip()} ({made})" if (req.new_voice.source or "").strip() else made.capitalize()
        created = _lab_call(voices.create, req.new_voice.name, req.new_voice.consent,
                            None, source, req.new_voice.license)
    voice_id = created.id if created else req.voice_id
    try:
        sample = voices.add_sample_audio(voice_id, audio, req.emotion, req.lang, req.transcript)
    except (VoiceError, audio_utils.AudioError) as exc:
        if created:
            voices.delete(created.id)
        bad_request(exc)
    name = voices.get(voice_id).name
    if req.clip_id:
        try:
            lab.update_clip(source_id, req.clip_id, saved_to=f"{name}: {req.emotion}/{req.lang}")
        except LabError:
            pass
    return {"voice_id": voice_id, "voice_name": name, "sample": sample.model_dump()}


# -- voice library --------------------------------------------------------
def _library_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (LibraryError, VoiceError, EngineError, audio_utils.AudioError) as exc:
        bad_request(exc)


def _mio_ready() -> bool:
    m = registry.get(MIO_ID)
    return bool(m and m.status == "ready")


def _library_job(source_id: str) -> dict | None:
    job_id = library.jobs.get(source_id)
    job = jobs.get(job_id) if job_id else None
    return job.to_dict() if job else None


@app.get("/api/library")
def library_sources():
    """The curated sources, whether each is fetched, and the cache use."""
    out = []
    for src in library.catalog.values():
        idx = library.index(src.id)
        out.append({
            **src.model_dump(exclude={"params"}), "licence_name": src.licence_name,
            "fetched": idx is not None, "fetched_at": idx.fetched_at if idx else None,
            "licence_checked": idx.licence_checked if idx else None,
            "speakers": len(idx.speakers) if idx else 0, "mb_read": idx.mb_read if idx else None,
            "budget_mb": src.params.get("budget_mb"), "job": _library_job(src.id),
        })
    return {"sources": out, "mio_ready": _mio_ready(), "cache_mb": round(library.cache_bytes() / MB, 1),
            "cache_limit_mb": CACHE_LIMIT_MB}


@app.post("/api/library/{source_id}/fetch")
def library_fetch(source_id: str):
    """Fetch a source in the background: check its licence, read the takes, build samples."""
    running = _library_job(source_id)
    if running and running["status"] in ("queued", "running"):
        return running
    task = _library_call(library.fetch_task, source_id, registry, manager, voices)
    job = jobs.submit_task("library", f"Fetch voices: {library.source(source_id).name}", task)
    library.jobs[source_id] = job.id
    return job.to_dict()


@app.get("/api/library/{source_id}/speakers")
def library_speakers(source_id: str):
    idx = _library_call(library.index, source_id)
    if idx is None:
        return {"speakers": [], "notes": [], "fetched": False}
    added: dict[str, list[dict]] = {}
    for v in voices.list():
        if v.library and v.library.source == source_id:
            added.setdefault(v.library.speaker, []).append({"id": v.id, "name": v.name})
    names = suggest_names(idx.speakers, {v.name for v in voices.list()})
    return {
        "fetched": True, "fetched_at": idx.fetched_at, "licence_checked": idx.licence_checked, "notes": idx.notes,
        "speakers": [{**sp.model_dump(), "added_as": added.get(sp.id, []), "suggested_name": names.get(sp.id)}
                     for sp in idx.speakers],
    }


@app.get("/api/library/{source_id}/{speaker_id}/{mood}/audio")
def library_audio(source_id: str, speaker_id: str, mood: str):
    path, _, _ = _library_call(library.clip, source_id, speaker_id, mood)
    if not path.exists():
        bad_request(LibraryError("Sample file is missing. Fetch the source again."), 404)
    return FileResponse(path, media_type="audio/wav")


class LibraryTry(BaseModel):
    lang: Literal["bn", "hi", "en"] | None = None
    mood: str | None = None


@app.post("/api/library/{source_id}/{speaker_id}/try")
def library_try(source_id: str, speaker_id: str, req: LibraryTry):
    """Hear the speaker read a test sentence with Indic-Mio, before adding the voice."""
    if not _mio_ready():
        bad_request(ValueError("Install Indic-Mio on the Models page to try library voices."))
    path, clip, sp = _library_call(library.clip, source_id, speaker_id, req.mood)
    lang = req.lang or sp.lang
    opts = RenderOptions(engines={lang: MIO_ID},
                         reference=VoiceRef(path=path, transcript=clip.transcript, lang=sp.lang, emotion="neutral"),
                         reference_sha=clip.sha256)
    segments = [seg for seg in parse(f"[{lang}] {TEST_SENTENCES[lang]}") if seg.kind == "speech"]
    errors = [p for p in renderer.plan(segments, opts) if p.error]
    if errors:
        bad_request(ValueError(errors[0].error))
    for seg in segments:
        seg.pause_after = 0.0
    return jobs.submit("preview", f"Try {sp.label}", segments, opts, "wav").to_dict()


class LibraryAdd(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    consent: bool
    moods: list[str] | None = Field(None, max_length=12)


@app.post("/api/library/{source_id}/{speaker_id}/add")
def library_add(source_id: str, speaker_id: str, req: LibraryAdd):
    """Copy the speaker's samples into a new voice that Indic-Mio always reads."""
    if not _mio_ready():
        bad_request(ValueError("Install Indic-Mio on the Models page first: library voices are read only by it."))
    profile = _library_call(library.add_voice, source_id, speaker_id, req.name, req.consent, voices, req.moods)
    return _voice_view(profile)


@app.delete("/api/library/{source_id}")
def library_remove(source_id: str):
    """Remove a source's fetched samples. Voices already added keep their own copies."""
    running = _library_job(source_id)
    if running and running["status"] in ("queued", "running"):
        bad_request(ValueError("Wait for the fetch to finish, or cancel it, first."))
    _library_call(library.remove, source_id)
    return {"ok": True}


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
        engine = create_engine(m.info())
        caps = engine.caps
        d["caps"] = {"cloning": caps.cloning, "emotion_mode": caps.emotion_mode, "speakers": caps.speakers}
        if hasattr(engine, "storytellers"):
            d["caps"]["storytellers"] = engine.storytellers()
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
