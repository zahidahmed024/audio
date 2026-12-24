"""Voice Studio MCP server: lets Claude write scripts, render them, listen to them and fix pronunciation.

It is a thin client of the running Voice Studio backend (http://127.0.0.1:8000).
It never loads a model itself: the browser UI and Claude share one job queue and
the one model that fits in memory. If the backend is not running, it is started
with ./dev.sh --build.

Run:  uv run --directory backend --extra engines python mcp_server.py
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "http://127.0.0.1:8000"
URL = os.environ.get("VOICE_STUDIO_URL", DEFAULT_URL).rstrip("/")
MAX_WAIT = 300

INSTRUCTIONS = """\
Voice Studio turns stories in Bangla, Hindi and English into audio on this Mac, in cloned voices, with moods.

How to write a script
- Each sentence becomes one segment. Sentences end at . ! ? । ॥ or a line break. A blank line adds a longer pause.
- Language comes from the script of each sentence: Bangla in Bangla letters, Hindi in Devanagari, English in Latin.
  Romanized Bangla or Hindi is read as English. Force a language with [bn], [hi] or [en]; [auto] goes back.
- [mood] sets the mood from there until the next tag. Example: [whisper] সে চুপিচুপি বলল...
- (mood) right after a sentence changes only that sentence. Example: now i am mad at you (angry)
- [normal] goes back to neutral. [pause=1.5] adds 1.5 s of silence.
- Moods: neutral, narration, happy, sad, angry, fear, surprise, whisper, shout, excited, calm.
  Bangla and Hindi mood words work too, such as (রাগ), (गुस्सा), (ফিসফিস করে). list_moods shows all of them.
- Brackets that are not tags, like (see page 2), are read aloud.
- Digits in Bangla and Hindi sentences are read as words (১৯৭১ as উনিশশো একাত্তর, ৳৫০০ as পাঁচশো টাকা,
  ২য় as দ্বিতীয়). check_script shows the result as spoken_as. Write a number as words to read it another way.

Workflow
1. list_voices, and pick a voice whose samples match the story's language.
2. check_script. Fix every error. Read warnings: a voice used for a language it has no sample in, or a mood
   without a sample (then an approximate effect is used).
3. render_story. Rendering is slow on this Mac: voice cloning takes about 3 to 6 seconds per second of audio.
   If it is not finished within wait_seconds, call wait_for_job with the job id.
4. listen to the render (needs the listening model; install_listening downloads it once).
   Scores below 0.75 are flagged. Treat them as hints: names and spelling variants also lower scores.
   Whisper writes Bangla by sound (বসে as বশে, পড়তে as পর্তে), so real recordings of people score
   only about 0.75 to 0.9. Act on a word only when what was heard means something different.
5. For words that are said wrong, set_pronunciation with how the word sounds, in the same script
   (for example "AI" as "এ আই", numbers as words). Then render again: only changed sentences are regenerated.
6. To let the user review first, open_in_studio puts the story in the Studio editor; read_studio returns it,
   including the user's edits.

Do not change the user's voice sound, mood effects or pronunciation list unless the user asks for it or a
listen check shows a word is wrong.
"""

mcp = MCPServer("voice-studio", instructions=INSTRUCTIONS, version="0.2.0", log_level="WARNING")
logging.getLogger("httpx").setLevel(logging.WARNING)


class Studio:
    """HTTP access to the Voice Studio backend, starting it if needed."""

    def __init__(self, client: httpx.AsyncClient | None = None):
        self._client = client
        self._started = False
        self._outputs_dir: str | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=URL, timeout=httpx.Timeout(60.0, connect=3.0))
        return self._client

    async def request(self, method: str, path: str, **kwargs) -> Any:
        try:
            r = await self.client.request(method, path, **kwargs)
        except httpx.ConnectError:
            await self._start_backend()
            r = await self.client.request(method, path, **kwargs)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("confirm") or detail
            raise ToolError(f"Voice Studio: {detail}")
        if r.headers.get("content-type", "").startswith("application/json"):
            return r.json()
        return r.content

    async def _start_backend(self) -> None:
        if self._started or URL != DEFAULT_URL:
            raise ToolError(f"Voice Studio is not running at {URL}. Start it with ./dev.sh in {ROOT}.")
        self._started = True
        log_dir = ROOT / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        extra = ["/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local" / "bin")]
        env["PATH"] = os.pathsep.join([*extra, env.get("PATH", "")])
        with open(log_dir / "server.log", "ab") as log:
            subprocess.Popen([str(ROOT / "dev.sh"), "--build"], cwd=ROOT, stdout=log, stderr=log,
                             stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            await asyncio.sleep(2)
            try:
                if (await self.client.get("/api/health")).status_code == 200:
                    return
            except httpx.HTTPError:
                continue
        raise ToolError(f"Voice Studio did not start within 2 minutes. See {log_dir / 'server.log'}.")

    async def outputs_dir(self) -> Path:
        if self._outputs_dir is None:
            self._outputs_dir = (await self.request("GET", "/api/health"))["outputs_dir"]
        return Path(self._outputs_dir)

    async def voice_id(self, voice: str | None) -> str | None:
        if not voice:
            return None
        voices = await self.request("GET", "/api/voices")
        for v in voices:
            if v["id"] == voice:
                return v["id"]
        matches = [v for v in voices if v["name"].casefold() == voice.strip().casefold()]
        if len(matches) == 1:
            return matches[0]["id"]
        names = ", ".join(v["name"] for v in voices) or "none yet"
        if matches:
            raise ToolError(f"More than one voice is called '{voice}'. Use its id. Voices: {names}.")
        raise ToolError(f"No voice called '{voice}'. Voices: {names}.")

    async def wait(self, job_id: str, wait_seconds: float) -> dict:
        deadline = time.monotonic() + max(0.0, min(float(wait_seconds), MAX_WAIT))
        while True:
            job = await self.request("GET", f"/api/jobs/{job_id}")
            if job["status"] not in ("queued", "running") or time.monotonic() >= deadline:
                return job
            await asyncio.sleep(1.5)


studio = Studio()


def _sound_view(sound: dict | None) -> dict | str:
    changed = {k: v for k, v in (sound or {}).items() if k != "keep_character" and abs(float(v)) > 1e-3}
    if not changed:
        return "natural"
    return {**changed, "keep_character": (sound or {}).get("keep_character", True)}


def _segment_view(s: dict) -> dict:
    view = {"index": s["index"], "text": s["text"], "lang": s["lang"], "mood": s["emotion"]}
    if s.get("spoken") and s["spoken"] != s["text"]:
        view["spoken_as"] = s["spoken"]
    names = {"model_name": "engine", "speaker": "storyteller"}
    for key in ("model_name", "strategy", "sample", "speaker", "error"):
        if s.get(key):
            view[names.get(key, key)] = s[key]
    if s.get("warnings"):
        view["warnings"] = s["warnings"]
    if s.get("cached"):
        view["already_rendered"] = True
    if s.get("end"):
        view["start"], view["end"] = s.get("start", 0.0), s["end"]
    return view


async def _render_result(job: dict) -> dict:
    if job["status"] in ("queued", "running"):
        return {"status": job["status"], "job_id": job["id"], "progress": f"{job['done']} of {job['total']} sentences",
                "next": "Call wait_for_job with this job_id."}
    if job["status"] != "done":
        return {"status": job["status"], "job_id": job["id"], "error": job.get("error")}
    out = await studio.outputs_dir()
    result = {"status": "done", "duration_seconds": job["duration"], "file": str(out / job["output"])}
    if job["kind"] == "render":
        result = {"render_id": job["id"], **result, "url": f"{URL}/api/renders/{job['id']}/audio",
                  "sentences": [_segment_view(s) for s in job["segments"] if s["kind"] == "speech"]}
    return result


# -- reading state -----------------------------------------------------------
@mcp.tool()
async def studio_status() -> dict:
    """Show the processor, the loaded model, the speech engine used for each language, installed models,
    and whether the listening model is installed."""
    health = await studio.request("GET", "/api/health")
    models = await studio.request("GET", "/api/models")
    installed = [{"id": m["id"], "name": m["name"], "languages": m["languages"], "status": m["status"],
                  "progress": round(m.get("progress", 0), 2), "clones_voices": bool(m.get("caps") and m["caps"]["cloning"]),
                  "kind": "listening" if m["family"] == "asr" else "speech",
                  **({"storytellers": {lang: [t["name"] for t in tellers] for lang, tellers in
                                       m["caps"]["storytellers"].items()}}
                     if (m.get("caps") or {}).get("storytellers") else {})} for m in models["installed"]]
    listen = next((m for m in installed if m["kind"] == "listening"), None)
    return {"device": health["device"], "loaded_model": health["loaded_model"],
            "engine_per_language": models["defaults"], "installed_models": installed,
            "listening": listen["status"] if listen else "not installed", "ui": "http://localhost:5173 or " + URL}


@mcp.tool()
async def list_voices() -> dict:
    """List voice profiles with their samples (mood and language), description, sound settings and source."""
    voices = await studio.request("GET", "/api/voices")
    return {"voices": [{"id": v["id"], "name": v["name"], "description": v.get("description"),
             "samples": [f"{s['emotion']}/{s['lang']}" for s in v["samples"]],
             "sound": _sound_view(v.get("sound")),
             "source": v.get("source")} for v in voices]}


@mcp.tool()
async def list_moods() -> dict:
    """List the moods, the words that select them in tags (English, Bangla, Hindi), and the current
    mood effect (speed, pitch, loudness, whisper) used when a voice has no sample for that mood."""
    meta = await studio.request("GET", "/api/meta")
    settings = await studio.request("GET", "/api/settings")
    out = []
    for e in meta["emotions"]:
        effect = settings["prosody"].get(e["name"]) or meta["prosody"].get(e["name"], {})
        out.append({"mood": e["name"], "tag_words": e["aliases"], "effect": effect,
                    "effect_changed": e["name"] in settings["prosody"]})
    return {"moods": out}


@mcp.tool()
async def check_script(text: str, voice: str | None = None, speed: float = 1.0,
                       engines: dict[str, str] | None = None, storyteller: str | None = None) -> dict:
    """Check a script before rendering: how it splits into sentences, and each sentence's language, mood,
    engine, voice sample, pronunciation changes, warnings and errors. Nothing is rendered.

    engines optionally overrides the engine per language, e.g. {"bn": "spring-f5"} (ids from studio_status).
    storyteller picks the reader on engines with ready-made voices (names in studio_status): "Heart", or one
    per language as "en:Heart,hi:Alpha"."""
    body = {"text": text, "voice_id": await studio.voice_id(voice), "speed": speed, "engines": engines or {},
            "speaker": storyteller}
    plan = (await studio.request("POST", "/api/parse", json=body))["segments"]
    speech = [s for s in plan if s["kind"] == "speech"]
    todo = [s for s in speech if not s["cached"] and not s["error"]]
    # Rough: about 13 characters per second of speech; cloning takes about 4.5 s of work per second of audio.
    seconds = [(len(s["spoken"] or s["text"]) / 13.0, 4.5 if s.get("sample") else 0.3) for s in todo]
    est_audio = sum(a for a, _ in seconds)
    est = sum(a * f for a, f in seconds)
    return {"sentences": [_segment_view(s) for s in speech],
            "errors": sum(1 for s in speech if s["error"]), "warnings": sum(len(s["warnings"]) for s in speech),
            "pauses": sum(1 for s in plan if s["kind"] == "pause"),
            "to_render": len(todo), "estimated_audio_seconds": round(est_audio),
            "estimated_render_minutes": round(est / 60, 1)}


# -- rendering -----------------------------------------------------------------
@mcp.tool()
async def render_story(text: str, voice: str | None = None, title: str | None = None, speed: float = 1.0,
                       engines: dict[str, str] | None = None, format: Literal["mp3", "wav"] = "mp3",
                       wait_seconds: float = 100, storyteller: str | None = None) -> dict:
    """Render a script to one audio file. Waits up to wait_seconds (max 300); if it is still running, returns
    a job_id for wait_for_job. When done, returns render_id, the file path, the duration and each sentence's
    start and end time. The render also appears under Recent renders in the Studio page.
    engines and storyteller work as in check_script."""
    body = {"text": text, "voice_id": await studio.voice_id(voice), "speed": speed, "engines": engines or {},
            "format": format, "title": title, "source": "claude", "speaker": storyteller}
    job = await studio.request("POST", "/api/render", json=body)
    return await _render_result(await studio.wait(job["id"], wait_seconds))


@mcp.tool()
async def wait_for_job(job_id: str, wait_seconds: float = 100) -> dict:
    """Wait for a render, say or listen job (max 300 s per call) and return its result."""
    job = await studio.wait(job_id, wait_seconds)
    if job["kind"] == "listen":
        return _listen_result(job)
    return await _render_result(job)


@mcp.tool()
async def cancel_job(job_id: str) -> dict:
    """Cancel a queued or running job."""
    job = await studio.request("POST", f"/api/jobs/{job_id}/cancel")
    return {"job_id": job["id"], "status": job["status"]}


@mcp.tool()
async def list_renders(limit: int = 10) -> dict:
    """List recent finished renders, newest first, made in the Studio or by Claude."""
    out = await studio.outputs_dir()
    renders = await studio.request("GET", "/api/renders", params={"limit": limit})
    return {"renders": [{"render_id": r["id"], "title": r["title"], "voice": r.get("voice_name"), "source": r.get("source"),
             "duration_seconds": r["duration"], "sentences": r.get("sentences"), "file": str(out / r["file"]),
             "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created"]))} for r in renders]}


@mcp.tool()
async def say(text: str, voice: str | None = None, mood: str | None = None, lang: Literal["bn", "hi", "en"] | None = None,
              engines: dict[str, str] | None = None) -> dict:
    """Speak a short word or phrase (up to 2000 characters), for example to test a pronunciation.
    Returns the path of a WAV file. Uses the pronunciation list."""
    body = {"text": text, "voice_id": await studio.voice_id(voice), "emotion": mood, "lang": lang,
            "engines": engines or {}}
    job = await studio.request("POST", "/api/say", json=body)
    return await _render_result(await studio.wait(job["id"], 120))


# -- listening -------------------------------------------------------------------
def _listen_result(job: dict) -> dict:
    if job["status"] in ("queued", "running"):
        return {"status": job["status"], "job_id": job["id"], "progress": f"{job['done']} of {job['total']} sentences",
                "next": "Call wait_for_job with this job_id."}
    if job["status"] != "done":
        return {"status": job["status"], "job_id": job["id"], "error": job.get("error")}
    r = job["result"]
    sentences = sorted(r["sentences"], key=lambda s: (not s["flagged"], s["index"]))
    return {"status": "done", "render_id": r["render_id"], "flagged": r["flagged"],
            "average_score": r["average_score"], "sentences": sentences}


@mcp.tool()
async def listen(render_id: str, wait_seconds: float = 120) -> dict:
    """Listen to a render with speech-to-text. For each sentence: the text the engine was asked to say,
    what was heard, a 0-1 score, and the words that differ. Flagged sentences come first."""
    job = await studio.request("POST", f"/api/renders/{render_id}/listen")
    return _listen_result(await studio.wait(job["id"], wait_seconds))


@mcp.tool()
async def install_listening() -> dict:
    """Download the listening model (Whisper large-v3-turbo, about 1.6 GB, MIT license) once.
    Check progress with studio_status."""
    m = await studio.request("POST", "/api/models/install", json={"repo": "whisper-turbo"})
    return {"model": m["id"], "status": m["status"], "size_mb": m["total_mb"]}


# -- pronunciation ---------------------------------------------------------------
@mcp.tool()
async def list_pronunciations() -> dict:
    """List pronunciation fixes: each word, how it is spoken instead, and its language (or 'any')."""
    return {"fixes": [{"word": e["word"], "say_as": e["say_as"], "lang": e["lang"]}
                      for e in await studio.request("GET", "/api/lexicon")]}


@mcp.tool()
async def set_pronunciation(word: str, say_as: str, lang: Literal["bn", "hi", "en", "any"] = "any") -> dict:
    """Make every story say `word` as `say_as` (whole words only; English ignores case). Write say_as the way
    it sounds, in the script of the language, e.g. word "AI", say_as "এ আই", lang "bn". Replaces an existing
    fix for the same word and language."""
    e = await studio.request("POST", "/api/lexicon", json={"word": word, "say_as": say_as, "lang": lang})
    return {"word": e["word"], "say_as": e["say_as"], "lang": e["lang"]}


@mcp.tool()
async def remove_pronunciation(word: str, lang: Literal["bn", "hi", "en", "any"] = "any") -> dict:
    """Remove a pronunciation fix."""
    for e in await studio.request("GET", "/api/lexicon"):
        if e["word"].casefold() == word.strip().casefold() and e["lang"] == lang:
            await studio.request("DELETE", f"/api/lexicon/{e['id']}")
            return {"removed": e["word"], "lang": lang}
    raise ToolError(f"No pronunciation fix for '{word}' ({lang}).")


# -- sound -------------------------------------------------------------------------
@mcp.tool()
async def set_voice_sound(voice: str, pitch: float | None = None, bass: float | None = None, mid: float | None = None,
                          treble: float | None = None, loudness: float | None = None,
                          keep_character: bool | None = None) -> dict:
    """Change how a voice sounds in every render. pitch in semitones (-6 to 6); bass, mid, treble in dB
    (-12 to 12); loudness in dB (-6 to 6); keep_character keeps the speaker's character when the pitch changes.
    Unset values stay as they are. All zeros means natural."""
    vid = await studio.voice_id(voice)
    current = next(v for v in await studio.request("GET", "/api/voices") if v["id"] == vid)
    sound = dict(current.get("sound") or {})
    for key, value in (("pitch", pitch), ("bass", bass), ("mid", mid), ("treble", treble), ("loudness", loudness),
                       ("keep_character", keep_character)):
        if value is not None:
            sound[key] = value
    updated = await studio.request("PUT", f"/api/voices/{vid}/sound", json=sound)
    return {"voice": updated["name"], "sound": updated["sound"]}


@mcp.tool()
async def set_mood_effect(mood: str, speed: float | None = None, pitch: float | None = None,
                          loudness: float | None = None, whisper: bool | None = None, reset: bool = False) -> dict:
    """Change the effect used for a mood when the voice has no sample for it: speed (0.7-1.3), pitch in
    semitones, loudness in dB, whisper (breathy filter). reset=True goes back to the default."""
    meta = await studio.request("GET", "/api/meta")
    names = [e["name"] for e in meta["emotions"]]
    if mood not in names:
        raise ToolError(f"Unknown mood '{mood}'. Moods: {', '.join(names)}.")
    settings = await studio.request("GET", "/api/settings")
    if reset:
        settings["prosody"].pop(mood, None)
    else:
        effect = dict(settings["prosody"].get(mood) or meta["prosody"].get(mood) or {})
        for key, value in (("speed", speed), ("pitch", pitch), ("gain_db", loudness), ("whisper", whisper)):
            if value is not None:
                effect[key] = value
        settings["prosody"][mood] = effect
    saved = await studio.request("PUT", "/api/settings", json=settings)
    return {"mood": mood, "effect": saved["prosody"].get(mood) or meta["prosody"].get(mood), "reset": reset}


# -- studio editor -------------------------------------------------------------------
@mcp.tool()
async def open_in_studio(text: str, voice: str | None = None, speed: float | None = None) -> dict:
    """Put a story into the Studio editor in the browser, so the user can review, click words to hear them,
    and render it. Replaces the editor text (the user can undo)."""
    body: dict[str, Any] = {"text": text, "by": "claude"}
    if voice:
        body["voice_id"] = await studio.voice_id(voice)
    if speed is not None:
        body["speed"] = speed
    draft = await studio.request("PUT", "/api/studio", json=body)
    return {"version": draft["version"], "ui": "http://localhost:5173 (dev) or " + URL}


@mcp.tool()
async def read_studio() -> dict:
    """Read the story currently in the Studio editor, including the user's edits."""
    draft = await studio.request("GET", "/api/studio")
    name = None
    if draft.get("voice_id"):
        name = next((v["name"] for v in await studio.request("GET", "/api/voices") if v["id"] == draft["voice_id"]), None)
    return {"text": draft["text"], "voice": name, "speed": draft["speed"], "version": draft["version"],
            "last_edited_by": draft["updated_by"], "updated_at": draft["updated_at"]}


if __name__ == "__main__":
    mcp.run()
