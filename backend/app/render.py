"""Render pipeline: route segments to engines, apply emotion, cache, and join the audio."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
import json
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from . import audio_utils
from .config import CACHE_DIR, OUTPUT_SR, ProsodyOverride, Settings, load_settings
from .emotions import PROSODY, Prosody
from .engines import EngineManager, create_engine
from .engines.base import EngineError, SynthRequest, VoiceRef
from .langdetect import LANGUAGE_NAMES
from .licences import licence_status
from .lexicon import Lexicon
from .numbers import spell_numbers
from .models_registry import InstalledModel, Registry
from .script_parser import Segment
from .voices import VoiceError, VoiceProfile, VoiceSound, VoiceStore

CACHE_VERSION = 4
SEGMENT_TARGET_DB = -20.0


class RenderCancelled(Exception):
    pass


@dataclass
class RenderOptions:
    voice_id: str | None = None
    speaker: str | None = None
    speed: float = 1.0
    engines: dict[str, str] = field(default_factory=dict)  # per-language model override
    sound: VoiceSound | None = None          # preview a voice sound without saving it
    prosody: dict[str, ProsodyOverride] = field(default_factory=dict)  # preview mood effects without saving
    force_effect: bool = False               # use the mood effect even when a mood sample exists
    use_lexicon: bool = True                 # False plays words as written, ignoring pronunciation fixes
    reference: VoiceRef | None = None        # try an unsaved clip as the voice (voice creator)
    reference_sha: str | None = None         # content hash of that clip, for the cache key


def storyteller(speakers_by_lang: dict[str, list[str]], lang: str, wanted: str | None) -> str | None:
    """The preset speaker who reads one sentence.

    `wanted` holds one name ("Arjun"), or names bound to languages and separated by commas
    ("bn:Arjun,hi:Rohit"). A bound name counts only for its language. The first name the
    sentence's language has wins; otherwise the language's first speaker. A model without a
    speaker list takes the first name that applies, as given.
    """
    names = speakers_by_lang.get(lang) or []
    for item in (wanted or "").split(","):
        tag, _, name = item.strip().rpartition(":")
        name = name.strip()
        if not name or (tag and tag.strip() != lang):
            continue
        if not names or name in names:
            return name
    return names[0] if names else None


@dataclass
class SegmentPlan:
    index: int
    kind: str
    text: str
    lang: str
    emotion: str
    pause_after: float
    spoken: str = ""              # text after the pronunciation list; what the engine reads
    model_id: str | None = None
    model_name: str | None = None
    strategy: str = "none"        # sample | tag | description | dsp | none
    sample: str | None = None     # "angry/bn" of the voice sample used
    speaker: str | None = None    # storyteller, for engines with preset speakers (Parler, Kokoro, Pocket TTS)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    cached: bool = False
    duration: float = 0.0
    start: float = 0.0            # position in the joined audio, seconds
    end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Work:
    plan: SegmentPlan
    model: InstalledModel | None
    voice: VoiceRef | None
    sample_sha: str | None
    key: str | None = None
    sound: VoiceSound | None = None


def prosody_for(emotion: str, settings: Settings, overrides: dict[str, ProsodyOverride] | None = None) -> Prosody:
    for source in (overrides or {}, settings.prosody):
        if emotion in source:
            return Prosody(**source[emotion].model_dump())
    return PROSODY.get(emotion, Prosody())


class Renderer:
    def __init__(self, registry: Registry, manager: EngineManager, voices: VoiceStore,
                 lexicon: Lexicon | None = None):
        self.registry = registry
        self.manager = manager
        self.voices = voices
        self.lexicon = lexicon or Lexicon()

    # -- planning -----------------------------------------------------------
    def _profile(self, opts: RenderOptions) -> VoiceProfile | None:
        if not opts.voice_id or opts.reference is not None:
            return None
        try:
            return self.voices.get(opts.voice_id)
        except VoiceError:
            return None

    def _model_for(self, seg: Segment, opts: RenderOptions, profile: VoiceProfile | None,
                   plan: SegmentPlan) -> InstalledModel | None:
        """The model for a sentence. A voice tied to one engine (library voices: Indic-Mio) always uses it."""
        if profile is not None and profile.engine:
            m = self.registry.get(profile.engine)
            if m is None or m.status != "ready":
                plan.error = (f"{profile.name} is read only by {m.name if m else profile.engine}. "
                              "Install it on the Models page.")
                return None
            if seg.lang not in m.languages:
                plan.error = f"{m.name} cannot read {LANGUAGE_NAMES.get(seg.lang, seg.lang)}, so {profile.name} cannot either."
                return None
            return m
        model = self.registry.engine_for(seg.lang, opts.engines.get(seg.lang))
        if model is None:
            plan.error = (f"No model installed for {LANGUAGE_NAMES.get(seg.lang, seg.lang)}. "
                          "Install one on the Models page.")
        return model

    @staticmethod
    def _commercial_problem(model: InstalledModel, profile: VoiceProfile | None, uses_sample: bool,
                            plan: SegmentPlan) -> str | None:
        """With 'Commercial use only' on: an error when the model or voice may not be used commercially."""
        off = "Or turn off Commercial use only in Settings."
        if model.commercial is False:
            return f"{model.name} is for non-commercial use only. Choose another model on the Models page. {off}"
        if uses_sample and profile is not None:
            status = licence_status(profile.license)
            if status == "restricted":
                return (f"{profile.name}'s licence ({profile.license}) does not allow commercial use. "
                        f"Choose another voice. {off}")
            if status == "unconfirmed":
                return (f"{profile.name} has no licence that allows commercial use. If it is your own voice, "
                        f"set its licence to My own voice with Edit details on the Voices page. {off}")
            if status == "share-alike":
                plan.warnings.append(f"{profile.name} is share-alike ({profile.license}): audio you publish with it "
                                     "must use the same licence.")
        return None

    def _plan_one(self, seg: Segment, opts: RenderOptions, settings: Settings,
                  profile: VoiceProfile | None = None) -> _Work:
        plan = SegmentPlan(index=seg.index, kind=seg.kind, text=seg.text, lang=seg.lang, emotion=seg.emotion,
                           pause_after=seg.pause_after, spoken=seg.text)
        if seg.kind != "speech":
            return _Work(plan, None, None, None)
        if opts.use_lexicon:
            plan.spoken, _ = self.lexicon.apply(seg.text, seg.lang)
        plan.spoken = spell_numbers(plan.spoken, seg.lang)
        model = self._model_for(seg, opts, profile, plan)
        if model is None:
            return _Work(plan, None, None, None)
        plan.model_id, plan.model_name = model.id, model.name
        probe = create_engine(model.info())
        caps = probe.caps
        unknown = probe.unknown_chars(plan.spoken)
        if unknown:
            plan.warnings.append(f"{model.name} cannot read: {' '.join(sorted(unknown)[:12])}. "
                                 "These letters are skipped.")
        voice, sha = None, None
        emotional = seg.emotion not in ("neutral",)
        if caps.cloning:
            if not opts.voice_id and opts.reference is None:
                plan.error = (f"{model.name} speaks in your voice. Choose a voice in the Voice menu, "
                              "or create one on the Voices page.")
                return _Work(plan, model, None, None)
            # Engines that never read the sample's transcript (Indic-Mio, Pocket TTS) can use a
            # sample in any language.
            tags = caps.emotion_mode == "tags"
            any_lang = not caps.reads_transcript
            try:
                if opts.reference is not None:
                    ref = opts.reference
                    picked = (SimpleNamespace(sha256=opts.reference_sha, emotion=ref.emotion, lang=ref.lang), ref,
                              ref.emotion == seg.emotion)
                else:
                    picked = self.voices.pick(opts.voice_id, seg.emotion, seg.lang,
                                              list(LANGUAGE_NAMES) if any_lang else model.languages)
            except VoiceError as exc:
                plan.error = str(exc)
                return _Work(plan, model, None, None)
            if picked is None:
                plan.error = "The voice profile has no samples yet. Record at least a neutral sample."
                return _Work(plan, model, None, None)
            if settings.commercial_only:
                problem = self._commercial_problem(model, profile, True, plan)
                if problem:
                    plan.error = problem
                    return _Work(plan, model, None, None)
            sample, voice, matched = picked
            sha = sample.sha256
            plan.sample = f"{sample.emotion}/{sample.lang}"
            if tags:
                if probe.emotion_tag(seg.emotion, seg.lang):
                    plan.strategy = "tag"
                elif seg.emotion in ("neutral", "narration"):
                    plan.strategy = "none"
                else:
                    plan.strategy = "dsp" if settings.prosody_fallback else "none"
                    plan.warnings.append(f"{model.name} has no '{seg.emotion}' mood in "
                                         f"{LANGUAGE_NAMES[seg.lang]}. An approximate effect is used.")
            elif matched:
                plan.strategy = "sample"
            else:
                plan.strategy = "dsp" if (settings.prosody_fallback and emotional) else "none"
                if seg.emotion not in ("narration",):
                    plan.warnings.append(f"No '{seg.emotion}' sample. Record one for a real {seg.emotion} voice.")
            if opts.force_effect and emotional:
                plan.strategy = "dsp"
            if not any_lang and sample.lang not in model.languages:
                plan.warnings.append(
                    f"{model.name} cannot read your {LANGUAGE_NAMES[sample.lang]} sample's transcript. "
                    f"Record a {LANGUAGE_NAMES[seg.lang]} sample for this voice, or the result may be garbled.")
            elif not any_lang and sample.lang != seg.lang:
                plan.warnings.append(f"Uses your {LANGUAGE_NAMES[sample.lang]} sample for "
                                     f"{LANGUAGE_NAMES[seg.lang]} text.")
            sound = opts.sound
            if sound is None and opts.reference is None:
                try:
                    sound = self.voices.get(opts.voice_id).sound
                except VoiceError:
                    sound = None
            return _Work(plan, model, voice, sha, sound=None if sound is None or sound.is_flat() else sound)
        if settings.commercial_only:
            problem = self._commercial_problem(model, None, False, plan)
            if problem:
                plan.error = problem
                return _Work(plan, model, None, None)
        if caps.emotion_mode == "description" or caps.speakers:
            plan.speaker = storyteller(model.config.get("speakers") or {}, seg.lang, opts.speaker)
        if caps.emotion_mode == "description":
            plan.strategy = "description"
        else:
            plan.strategy = "dsp" if ((settings.prosody_fallback or opts.force_effect) and emotional) else "none"
            if emotional and seg.emotion != "narration":
                plan.warnings.append(f"{model.name} has no moods of its own; '{seg.emotion}' is an approximate effect.")
        return _Work(plan, model, voice, sha)

    def plan(self, segments: list[Segment], opts: RenderOptions) -> list[SegmentPlan]:
        settings = load_settings()
        profile = self._profile(opts)
        works = [self._plan_one(s, opts, settings, profile) for s in segments]
        for w in works:
            if w.model and not w.plan.error:
                w.key = self._cache_key(w, opts, settings)
                w.plan.cached = (CACHE_DIR / f"{w.key}.wav").exists()
        return [w.plan for w in works]

    def _cache_key(self, w: _Work, opts: RenderOptions, settings: Settings) -> str:
        prosody = prosody_for(w.plan.emotion, settings, opts.prosody)
        payload = {
            "v": CACHE_VERSION, "model": w.model.id, "repo": w.model.repo, "ckpt": w.model.config.get("ckpt"),
            "text": w.plan.spoken, "sound": w.sound.model_dump() if w.sound else None, "lang": w.plan.lang, "emotion": w.plan.emotion, "strategy": w.plan.strategy,
            "sample": w.sample_sha, "speaker": w.plan.speaker,
            "speed": round(opts.speed, 3), "nfe": settings.nfe_step if w.model.family == "f5" else None,
            "prosody": asdict(prosody),
        }
        if self._smooths(w, settings):
            payload["smooth"] = audio_utils.SMOOTH_REV  # added only when used: other keys stay valid
        if w.model.family == "mio":
            from .engines.mio import ENGINE_REV

            payload["engine_rev"] = ENGINE_REV  # only for Mio, so other cached sentences stay valid
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]

    @staticmethod
    def _smooths(w: _Work, settings: Settings) -> bool:
        return settings.voice_cleanup == "all" or (settings.voice_cleanup == "mio" and w.model.family == "mio")

    # -- rendering ----------------------------------------------------------
    def _post(self, result_audio: np.ndarray, sr: int, w: _Work, opts: RenderOptions, native_speed: bool,
              settings: Settings) -> np.ndarray:
        x = audio_utils.resample(result_audio.astype(np.float32), sr, OUTPUT_SR)
        x = audio_utils.trim_silence(x, OUTPUT_SR)
        x = audio_utils.normalize(x, SEGMENT_TARGET_DB)
        if self._smooths(w, settings):
            x = audio_utils.smooth_voice(x, OUTPUT_SR)  # before the mood effect, which adds breath noise
        prosody = prosody_for(w.plan.emotion, settings, opts.prosody)
        speed_scale = 1.0 if native_speed else opts.speed
        if w.plan.strategy == "dsp":
            x = audio_utils.apply_prosody(x, OUTPUT_SR, prosody, speed_scale=speed_scale)
        else:
            if abs(speed_scale - 1.0) > 1e-3:
                x = audio_utils.change_speed(x, OUTPUT_SR, speed_scale)
            if abs(prosody.gain_db) > 1e-3:
                x = x * (10 ** (prosody.gain_db / 20))
        if w.sound is not None:
            x = audio_utils.apply_voice_sound(x, OUTPUT_SR, w.sound)
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 0.98:
            x = x * (0.98 / peak)
        return x.astype(np.float32)

    def render(self, segments: list[Segment], opts: RenderOptions,
               progress: Callable[[int, int, list[SegmentPlan]], None] | None = None,
               cancelled: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, list[SegmentPlan]]:
        settings = load_settings()
        profile = self._profile(opts)
        works = [self._plan_one(s, opts, settings, profile) for s in segments]
        errors = [w.plan for w in works if w.plan.error]
        if errors:
            raise EngineError(f"Segment {errors[0].index + 1}: {errors[0].error}")
        speech = [w for w in works if w.plan.kind == "speech"]
        for w in speech:
            w.key = self._cache_key(w, opts, settings)
        audio: dict[int, np.ndarray] = {}
        done = 0
        total = len(speech)
        plans = [w.plan for w in works]

        # Cached segments first, then one model at a time so each model loads once.
        for w in speech:
            path = CACHE_DIR / f"{w.key}.wav"
            if path.exists():
                audio[w.plan.index], _ = audio_utils.read_wav(path)
                w.plan.cached = True
                w.plan.duration = round(len(audio[w.plan.index]) / OUTPUT_SR, 2)
                done += 1
        if progress:
            progress(done, total, plans)
        order: list[str] = []
        for w in speech:
            if w.plan.index not in audio and w.model.id not in order:
                order.append(w.model.id)
        for model_id in order:
            group = [w for w in speech if w.model.id == model_id and w.plan.index not in audio]
            with self.manager.use(group[0].model.info()) as engine:
                native_speed = engine.caps.native_speed
                for w in group:
                    if cancelled():
                        raise RenderCancelled()
                    # A tag engine adds its mood tag from the emotion. When the effect is used
                    # instead, ask for plain speech so the mood is not applied twice.
                    emotion = w.plan.emotion
                    if w.plan.strategy == "dsp" and engine.caps.emotion_mode == "tags":
                        emotion = "neutral"
                    req = SynthRequest(
                        text=w.plan.spoken, lang=w.plan.lang, emotion=emotion, voice=w.voice,
                        speaker=w.plan.speaker or opts.speaker, speed=opts.speed if native_speed else 1.0,
                        quality_steps=settings.nfe_step,
                    )
                    result = engine.synthesize(req)
                    x = self._post(result.audio, result.sample_rate, w, opts, native_speed, settings)
                    audio_utils.write(x, OUTPUT_SR, CACHE_DIR / f"{w.key}.wav")
                    audio[w.plan.index] = x
                    w.plan.duration = round(len(x) / OUTPUT_SR, 2)
                    done += 1
                    if progress:
                        progress(done, total, plans)

        parts = []
        pos = 0
        for w in works:
            x = audio.get(w.plan.index, np.zeros(0, np.float32))
            parts.append((x, w.plan.pause_after))
            w.plan.start = round(pos / OUTPUT_SR, 3)
            pos += len(x)
            w.plan.end = round(pos / OUTPUT_SR, 3)
            if w.plan.pause_after > 0:
                pos += len(audio_utils.silence(OUTPUT_SR, w.plan.pause_after))
        out = audio_utils.concat(parts, OUTPUT_SR)
        if settings.output_gain_db:
            out = (out * 10 ** (settings.output_gain_db / 20)).astype(np.float32)
        return out, plans
