import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, ApiError, LANG_NAMES, LANGS, waitForJob, type AnalyzeOptions, type LabClip, type LabSource, type Lang,
  type Meta, type ModelsState, type TranscribeResult, type Track, type Voice,
} from "../api";
import VoiceOrigin, { type Origin } from "../components/VoiceOrigin";
import Waveform, { fmtTime, scoreColor, type Range } from "../components/Waveform";
import { useRangePlayer } from "../components/useRangePlayer";
import { EMOTION_LABELS, EMOTION_ORDER } from "../emotions";

interface Props {
  meta: Meta;
  voices: Voice[];
  models: ModelsState;
  refreshVoices: () => Promise<void>;
  refreshModels: () => Promise<void>;
}

const HELPERS = { whisper: "whisper-turbo", demucs: "demucs-htdemucs", speaker: "wespeaker-resnet34" } as const;
const LONG_TAKE_MAX = 10 * 60;

function errorText(e: unknown): string {
  return e instanceof ApiError || e instanceof Error ? e.message : String(e);
}

export default function Creator({ voices, models, refreshVoices, refreshModels }: Props) {
  const [sources, setSources] = useState<LabSource[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [options, setOptions] = useState<AnalyzeOptions>({ lang: "auto", remove_music: false, group_speakers: false });
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSources = useCallback(async () => {
    const list = await api.labSources();
    setSources(list);
    return list;
  }, []);

  useEffect(() => {
    refreshSources().then((list) => setActiveId((id) => id ?? list[0]?.id ?? null)).catch(() => undefined);
  }, [refreshSources]);

  // Follow analyses in progress, and helper models being downloaded.
  const busy = sources.some((s) => s.status === "analyzing");
  const downloading = models.installed.some((m) => m.status === "downloading");
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => refreshSources().catch(() => undefined), 1500);
    return () => clearInterval(t);
  }, [busy, refreshSources]);
  useEffect(() => {
    if (!downloading) return;
    const t = setInterval(() => refreshModels().catch(() => undefined), 1500);
    return () => clearInterval(t);
  }, [downloading, refreshModels]);

  const helper = (id: string) => models.installed.find((m) => m.id === id);
  const ready = (id: string) => helper(id)?.status === "ready";
  const blocked = (options.remove_music && !ready(HELPERS.demucs)) || (options.group_speakers && !ready(HELPERS.speaker));

  async function upload(file: Blob, name: string) {
    setError(null);
    setUploading(true);
    try {
      const s = await api.labUpload(file, name, options);
      await refreshSources();
      setActiveId(s.id);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setUploading(false);
    }
  }

  async function reanalyze(id: string) {
    setError(null);
    try {
      await api.labAnalyze(id, options);
      await refreshSources();
    } catch (e) {
      setError(errorText(e));
    }
  }

  async function remove(id: string) {
    await api.labDelete(id);
    const list = await refreshSources();
    if (activeId === id) setActiveId(list[0]?.id ?? null);
  }

  const active = sources.find((s) => s.id === activeId) ?? null;

  return (
    <div className="creator">
      <aside className="creator-side" aria-label="Recordings">
        <header className="page-head">
          <h1>Voice creator</h1>
          <p>Turn any recording into a voice. The app finds the clearest 5–12 second clips and writes what is said.</p>
        </header>

        <DropZone disabled={uploading || blocked} onFile={(f) => upload(f, f.name)} />
        <LongTake disabled={uploading || blocked} onDone={(blob, name) => upload(blob, name)} />
        {uploading && <p className="muted" role="status">Uploading and reading the file…</p>}

        <fieldset className="creator-options">
          <legend>When analyzing</legend>
          <label className="field">
            <span>Language spoken</span>
            <select value={options.lang} onChange={(e) => setOptions({ ...options, lang: e.target.value as AnalyzeOptions["lang"] })}>
              <option value="auto">Find out automatically</option>
              {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={options.remove_music}
              onChange={(e) => setOptions({ ...options, remove_music: e.target.checked })} />
            <span>Remove background music (songs, videos, reels)</span>
          </label>
          {options.remove_music && <HelperStatus models={models} id={HELPERS.demucs} refresh={refreshModels} />}
          <label className="check">
            <input type="checkbox" checked={options.group_speakers}
              onChange={(e) => setOptions({ ...options, group_speakers: e.target.checked })} />
            <span>Group clips by speaker (interviews, podcasts)</span>
          </label>
          {options.group_speakers && <HelperStatus models={models} id={HELPERS.speaker} refresh={refreshModels} />}
          {!ready(HELPERS.whisper) && (
            <>
              <p className="muted small-text">Transcripts are written by Whisper.</p>
              <HelperStatus models={models} id={HELPERS.whisper} refresh={refreshModels} />
            </>
          )}
        </fieldset>
        {error && <p className="error" role="alert">{error}</p>}

        <h2 className="side-title">Recordings</h2>
        {!sources.length && <p className="empty-note">Nothing here yet. Add a recording above.</p>}
        <ul className="source-list">
          {sources.map((s) => (
            <li key={s.id}>
              <button className={s.id === activeId ? "source-item active" : "source-item"} onClick={() => setActiveId(s.id)}>
                <span className="source-name">{s.name}</span>
                <span className="muted">
                  {fmtTime(s.duration)}
                  {s.status === "analyzing" && ` · analyzing ${Math.round(s.progress * 100)}%`}
                  {s.status === "ready" && ` · ${s.clips.length} clips`}
                  {s.status === "error" && " · failed"}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <section className="creator-main" aria-label="Clips">
        {!active ? (
          <div className="empty">
            <h2>Start with a recording</h2>
            <p>Drop an audio or video file, or record a long take: talk freely, no script needed.</p>
            <p className="muted">Only use voices you own, or voices whose speaker has given you permission.</p>
          </div>
        ) : (
          <SourceEditor key={active.id} source={active} voices={voices} canAnalyze={!blocked}
            onReanalyze={() => reanalyze(active.id)} onDelete={() => remove(active.id)}
            onChanged={refreshSources} onSaved={refreshVoices} />
        )}
      </section>
    </div>
  );
}

function HelperStatus({ models, id, refresh }: { models: ModelsState; id: string; refresh: () => Promise<void> }) {
  const m = models.installed.find((x) => x.id === id);
  const entry = models.catalog.find((c) => c.id === id);
  const [error, setError] = useState<string | null>(null);
  if (m?.status === "ready") return null;
  if (m?.status === "downloading") {
    return <p className="helper-note" role="status">Downloading {entry?.name ?? id}: {Math.round(m.progress * 100)}%</p>;
  }
  return (
    <div className="helper-note">
      <span>Needs {entry?.name ?? id} ({entry?.size_mb ?? "?"} MB, {entry?.license ?? ""}).</span>
      <button className="btn small" onClick={async () => {
        setError(null);
        try { await api.installModel(id); await refresh(); } catch (e) { setError(errorText(e)); }
      }}>{m?.status === "error" ? "Try again" : "Install"}</button>
      {(error || m?.error) && <span className="error">{error ?? m?.error}</span>}
    </div>
  );
}

function DropZone({ disabled, onFile }: { disabled: boolean; onFile: (f: File) => void }) {
  const [over, setOver] = useState(false);
  return (
    <label
      className={`drop-zone${over ? " over" : ""}${disabled ? " disabled" : ""}`}
      onDragOver={(e) => { e.preventDefault(); if (!disabled) setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const f = e.dataTransfer.files?.[0];
        if (f && !disabled) onFile(f);
      }}
    >
      <strong>Drop an audio or video file</strong>
      <span className="muted">or choose one: MP3, WAV, M4A, MP4, MOV… up to 30 minutes</span>
      <input type="file" accept="audio/*,video/*" disabled={disabled}
        onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
    </label>
  );
}

function LongTake({ disabled, onDone }: { disabled: boolean; onDone: (blob: Blob, name: string) => void }) {
  const [state, setState] = useState<"idle" | "recording">("idle");
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const rec = useRef<MediaRecorder | null>(null);
  const timer = useRef<number>(0);

  useEffect(() => () => { clearInterval(timer.current); rec.current?.stream.getTracks().forEach((t) => t.stop()); }, []);

  async function start() {
    setError(null);
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      });
      const mime = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg"].find((m) => MediaRecorder.isTypeSupported(m));
      const r = new MediaRecorder(media, mime ? { mimeType: mime } : undefined);
      const chunks: Blob[] = [];
      r.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      r.onstop = () => {
        clearInterval(timer.current);
        media.getTracks().forEach((t) => t.stop());
        setState("idle");
        const type = r.mimeType || "audio/webm";
        const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
        const stamp = new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
        onDone(new Blob(chunks, { type }), `Recording ${stamp}.${ext}`);
      };
      rec.current = r;
      const t0 = Date.now();
      timer.current = window.setInterval(() => {
        const s = (Date.now() - t0) / 1000;
        setElapsed(s);
        if (s >= LONG_TAKE_MAX && r.state === "recording") r.stop();
      }, 250);
      r.start(1000);
      setElapsed(0);
      setState("recording");
    } catch (e) {
      setError(e instanceof DOMException && e.name === "NotAllowedError"
        ? "Microphone access is blocked. Allow it in the browser's site settings, then try again."
        : `Could not start the microphone: ${errorText(e)}`);
    }
  }

  return (
    <div className="long-take">
      {state === "recording" ? (
        <button className="rec-btn live" onClick={() => rec.current?.stop()}>
          <span className="rec-dot" /> Stop and analyze · {fmtTime(elapsed)}
        </button>
      ) : (
        <button className="rec-btn" onClick={start} disabled={disabled}>
          <span className="rec-dot" /> Record a long take
        </button>
      )}
      <span className="muted small-text">Talk freely for 1–10 minutes. No script needed.</span>
      {error && <p className="error">{error}</p>}
    </div>
  );
}

interface EditorProps {
  source: LabSource;
  voices: Voice[];
  canAnalyze: boolean;
  onReanalyze: () => void;
  onDelete: () => void;
  onChanged: () => Promise<unknown>;
  onSaved: () => Promise<void>;
}

function SourceEditor({ source, voices, canAnalyze, onReanalyze, onDelete, onChanged, onSaved }: EditorProps) {
  const [track, setTrack] = useState<Track>(source.has_voice_track ? "voice" : "original");
  const [selection, setSelection] = useState<Range | null>(null);
  const [activeClip, setActiveClip] = useState<string | null>(null);
  const [speaker, setSpeaker] = useState<number | "all">("all");
  const [minScore, setMinScore] = useState(0);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const player = useRangePlayer(source.status === "ready" || source.status === "error" ? api.labAudioUrl(source.id, track) : null);
  const rows = useRef<Record<string, HTMLLIElement | null>>({});

  useEffect(() => { if (source.has_voice_track) setTrack("voice"); }, [source.has_voice_track]);

  const loadPeaks = useCallback(
    (start: number, end: number, bins: number) => api.labPeaks(source.id, track, start, end, bins).then((r) => r.peaks),
    [source.id, track]);

  const clips = useMemo(() => source.clips
    .filter((c) => (speaker === "all" || c.speaker === speaker) && c.score >= minScore)
    .sort((a, b) => b.score - a.score), [source.clips, speaker, minScore]);

  const matchesClip = selection && source.clips.find((c) => Math.abs(c.start - selection.start) < 0.01 && Math.abs(c.end - selection.end) < 0.01);
  const custom: LabClip | null = selection && !matchesClip && selection.end - selection.start >= 0.5
    ? { id: "custom", start: selection.start, end: selection.end, score: -1, reasons: [], transcript: "",
        lang: source.lang, confidence: null, speaker: null, saved_to: [] }
    : null;

  function pickClip(id: string) {
    const c = source.clips.find((x) => x.id === id);
    if (!c) return;
    setActiveClip(id);
    setSelection({ start: c.start, end: c.end });
    rows.current[id]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  function togglePlay() {
    if (player.playing) player.stop();
    else if (selection) player.playRange(selection.start, selection.end);
    else player.playRange(player.playhead ?? 0, null);
  }

  if (source.status === "analyzing" || source.status === "new") {
    return (
      <div className="analyzing">
        <h2>{source.name}</h2>
        <div className="progress" role="progressbar" aria-valuenow={Math.round(source.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div style={{ width: `${Math.round(source.progress * 100)}%` }} />
          <span>{progressText(source)}</span>
        </div>
        <p className="muted">You can leave this page. Analysis keeps running.</p>
      </div>
    );
  }

  return (
    <div className="source-editor">
      <header className="source-head">
        <div>
          <h2>{source.name}</h2>
          <p className="muted">
            {fmtTime(source.duration)}
            {source.lang && `, ${LANG_NAMES[source.lang]}`}
            {source.speakers.length > 1 && `, ${source.speakers.length} speakers`}
            {source.has_voice_track && ", music removed"}
          </p>
        </div>
        <div className="source-actions">
          <button className="btn ghost" onClick={onReanalyze} disabled={!canAnalyze}
            title="Uses the options on the left">Analyze again</button>
          {confirmDelete ? (
            <span className="confirm">
              Delete this recording and its clips? Saved voice samples stay.
              <button className="btn danger" onClick={onDelete}>Delete</button>
              <button className="btn ghost" onClick={() => setConfirmDelete(false)}>Keep</button>
            </span>
          ) : <button className="btn ghost" onClick={() => setConfirmDelete(true)}>Delete</button>}
        </div>
      </header>
      {source.status === "error" && <p className="error" role="alert">Analysis failed: {source.error}</p>}
      {source.notes.map((n) => <p key={n} className="notice-warn">{n}</p>)}

      {source.has_voice_track && (
        <div className="segmented" role="radiogroup" aria-label="Listen to">
          {(["voice", "original"] as Track[]).map((t) => (
            <button key={t} role="radio" aria-checked={track === t} className={track === t ? "on" : ""} onClick={() => setTrack(t)}>
              {t === "voice" ? "Voice only" : "Original"}
            </button>
          ))}
        </div>
      )}

      <Waveform
        duration={source.duration} loadPeaks={loadPeaks} peaksKey={`${source.id}:${track}`}
        selection={selection} onSelection={(s) => { setSelection(s); setActiveClip(null); }}
        playhead={player.playhead} onSeek={player.seek} onTogglePlay={togglePlay}
        clips={source.clips} activeClipId={activeClip} onClipClick={pickClip}
        label={`Waveform of ${source.name}`}
      />
      <div className="selection-bar">
        <button className="btn" onClick={togglePlay}>{player.playing ? "Stop" : selection ? "Play selection" : "Play"}</button>
        {selection ? (
          <span className="muted">
            {fmtTime(selection.start, true)} – {fmtTime(selection.end, true)} ({(selection.end - selection.start).toFixed(1)} s)
          </span>
        ) : <span className="muted">Drag across the waveform to choose your own clip, or pick one below.</span>}
      </div>

      {custom && (
        <ul className="clip-list">
          <ClipRow key={`custom-${custom.start}-${custom.end}`} clip={custom} source={source} voices={voices} track={track}
            active onPlay={() => player.playRange(custom.start, custom.end)} onChanged={onChanged} onSaved={onSaved} />
        </ul>
      )}

      <div className="clip-filters">
        <h3>Clips, best first</h3>
        {source.speakers.length > 1 && (
          <label className="field inline">
            <span>Speaker</span>
            <select value={speaker} onChange={(e) => setSpeaker(e.target.value === "all" ? "all" : Number(e.target.value))}>
              <option value="all">Everyone</option>
              {source.speakers.map((s) => <option key={s.id} value={s.id}>{s.label} ({Math.round(s.seconds)} s)</option>)}
            </select>
          </label>
        )}
        <label className="field inline">
          <span>Score at least</span>
          <select value={minScore} onChange={(e) => setMinScore(Number(e.target.value))}>
            {[0, 50, 70, 80, 90].map((v) => <option key={v} value={v}>{v}</option>)}
          </select>
        </label>
      </div>
      {!clips.length && <p className="empty-note">No clips match. Lower the score filter, or select a part of the waveform.</p>}
      <ul className="clip-list">
        {clips.map((c) => (
          <ClipRow key={c.id} clip={c} source={source} voices={voices} track={track} active={c.id === activeClip}
            rowRef={(el) => { rows.current[c.id] = el; }}
            onFocusClip={() => pickClip(c.id)} onPlay={() => { pickClip(c.id); player.playRange(c.start, c.end); }}
            onChanged={onChanged} onSaved={onSaved} />
        ))}
      </ul>
    </div>
  );
}

function progressText(s: LabSource): string {
  const pct = Math.round(s.progress * 100);
  const music = s.options.remove_music;
  if (music && pct < 40) return `Removing background music… ${pct}%`;
  if (pct < (music ? 50 : 45)) return `Finding speech… ${pct}%`;
  if (pct < 86) return `Writing transcripts… ${pct}%`;
  return s.options.group_speakers ? `Grouping by speaker… ${pct}%` : `Finishing… ${pct}%`;
}

interface RowProps {
  clip: LabClip;
  source: LabSource;
  voices: Voice[];
  track: Track;
  active: boolean;
  rowRef?: (el: HTMLLIElement | null) => void;
  onFocusClip?: () => void;
  onPlay: () => void;
  onChanged: () => Promise<unknown>;
  onSaved: () => Promise<void>;
}

function ClipRow({ clip, source, voices, track, active, rowRef, onFocusClip, onPlay, onChanged, onSaved }: RowProps) {
  const isCustom = clip.id === "custom";
  const [transcript, setTranscript] = useState(clip.transcript);
  const [lang, setLang] = useState<Lang>(clip.lang ?? source.lang ?? "bn");
  const [busy, setBusy] = useState<null | "transcribe" | "try" | "save">(null);
  const [error, setError] = useState<string | null>(null);
  const [saveOpen, setSaveOpen] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const tryAudio = useRef<HTMLAudioElement | null>(null);
  const sel = { start: clip.start, end: clip.end, track, clip_id: isCustom ? null : clip.id };
  const length = clip.end - clip.start;

  useEffect(() => setTranscript(clip.transcript), [clip.transcript]);
  useEffect(() => () => tryAudio.current?.pause(), []);

  async function persist(text: string) {
    if (isCustom || text === clip.transcript) return;
    try { await api.labUpdateClip(source.id, clip.id, { transcript: text, lang }); await onChanged(); } catch { /* kept locally */ }
  }

  async function writeTranscript() {
    setBusy("transcribe");
    setError(null);
    try {
      const job = await waitForJob((await api.labTranscribe(source.id, sel, lang)).id);
      if (job.status !== "done") throw new Error(job.error ?? "Could not write the transcript.");
      const r = job.result as TranscribeResult;
      setTranscript(r.text);
      setLang(r.lang);
      if (!isCustom) await onChanged();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  async function tryVoice() {
    setBusy("try");
    setError(null);
    try {
      const clean = clip.reasons.includes("Background noise");
      const job = await waitForJob((await api.labTry(source.id, { ...sel, transcript, lang, clean })).id);
      if (job.status !== "done") throw new Error(job.error ?? "The test did not finish.");
      tryAudio.current?.pause();
      tryAudio.current = new Audio(api.jobAudioUrl(job.id));
      await tryAudio.current.play();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <li className={`clip-row${active ? " active" : ""}`} ref={rowRef}>
      <div className="clip-top">
        {isCustom ? <span className="clip-score custom">Your selection</span> : (
          <span className="clip-score" style={{ borderColor: scoreColor(clip.score), color: scoreColor(clip.score) }}
            title="How well this clip should work as a voice sample, out of 100">{clip.score}</span>
        )}
        <button className="link" onClick={onFocusClip ?? onPlay}>{fmtTime(clip.start, true)} · {length.toFixed(1)} s</button>
        {clip.speaker !== null && <span className="chip chip-meta">Speaker {clip.speaker}</span>}
        {clip.reasons.map((r) => <span key={r} className="reason">{r}</span>)}
        <span className="spacer" />
        <button className="btn small" onClick={onPlay}>Play</button>
        <button className="btn small" onClick={tryVoice} disabled={!!busy || length > 15}
          title="Hear this voice read a test sentence with your current engine">
          {busy === "try" ? "Making a test…" : "Try voice"}
        </button>
      </div>
      <label className="clip-transcript">
        <span className="sr-only">Transcript</span>
        <textarea lang={lang} rows={2} value={transcript} placeholder="What is said in this clip"
          onChange={(e) => setTranscript(e.target.value)} onBlur={() => persist(transcript)} />
      </label>
      <div className="clip-bottom">
        <button className="link subtle" onClick={writeTranscript} disabled={!!busy || length > 28}>
          {busy === "transcribe" ? "Writing…" : transcript ? "Write it again" : "Write transcript"}
        </button>
        <select aria-label="Language of the clip" value={lang} onChange={(e) => setLang(e.target.value as Lang)}>
          {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
        </select>
        {clip.saved_to.map((s) => <span key={s} className="saved-badge">Saved: {s}</span>)}
        {notice && <span className="saved-badge" role="status">{notice}</span>}
        <span className="spacer" />
        {!saveOpen && <button className="btn primary small" onClick={() => setSaveOpen(true)} disabled={length > 15}>Save to a voice</button>}
      </div>
      {length > 15 && <p className="muted small-text">Shorten this to 15 seconds or less to use it as a sample.</p>}
      {saveOpen && (
        <SaveForm voices={voices} lang={lang} transcript={transcript} source={source}
          defaultClean={clip.reasons.includes("Background noise")} busy={busy === "save"}
          onCancel={() => setSaveOpen(false)}
          onSave={async (target) => {
            setBusy("save");
            setError(null);
            try {
              const r = await api.labSave(source.id, { ...sel, transcript, lang, ...target });
              setNotice(`Saved to ${r.voice_name} as ${EMOTION_LABELS[target.emotion]}, ${LANG_NAMES[lang]}`);
              setSaveOpen(false);
              await Promise.all([onSaved(), onChanged()]);
            } catch (e) {
              setError(errorText(e));
            } finally {
              setBusy(null);
            }
          }} />
      )}
      {error && <p className="error" role="alert">{error}</p>}
    </li>
  );
}

interface SaveTarget {
  emotion: string;
  clean: boolean;
  voice_id: string | null;
  new_voice: ({ name: string; consent: boolean } & Origin) | null;
}

function SaveForm({ voices, lang, transcript, source, defaultClean, busy, onCancel, onSave }: {
  voices: Voice[]; lang: Lang; transcript: string; source: LabSource; defaultClean: boolean; busy: boolean;
  onCancel: () => void; onSave: (t: SaveTarget) => void;
}) {
  const [voiceId, setVoiceId] = useState<string>(voices[voices.length - 1]?.id ?? "new");
  const [name, setName] = useState("");
  const [consent, setConsent] = useState(false);
  const [origin, setOrigin] = useState<Origin>({ source: "", license: "" });
  const [emotion, setEmotion] = useState("neutral");
  const [clean, setClean] = useState(defaultClean);
  const isNew = voiceId === "new";
  const voice = voices.find((v) => v.id === voiceId);
  const replaces = voice?.samples.find((s) => s.emotion === emotion && s.lang === lang);
  const ok = transcript.trim() && (isNew ? name.trim() && consent : !!voice);

  return (
    <form className="save-form" onSubmit={(e) => {
      e.preventDefault();
      if (ok) onSave({ emotion, clean, voice_id: isNew ? null : voiceId, new_voice: isNew ? { name, consent, ...origin } : null });
    }}>
      <label className="field">
        <span>Voice</span>
        <select value={voiceId} onChange={(e) => setVoiceId(e.target.value)}>
          <option value="new">New voice…</option>
          {voices.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
        </select>
      </label>
      {isNew && (
        <label className="field">
          <span>Name</span>
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={60} placeholder="Voice name" required />
        </label>
      )}
      {isNew && <VoiceOrigin idPrefix={`save-${source.id}`} value={origin} onChange={setOrigin} />}
      <label className="field">
        <span>Mood</span>
        <select value={emotion} onChange={(e) => setEmotion(e.target.value)}>
          {EMOTION_ORDER.map((m) => <option key={m} value={m}>{EMOTION_LABELS[m]}</option>)}
        </select>
      </label>
      <label className="check">
        <input type="checkbox" checked={clean} onChange={(e) => setClean(e.target.checked)} />
        <span>Clean up noise</span>
      </label>
      {isNew && (
        <label className="check wide">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span>This is my voice, or I have the speaker's permission to clone it.</span>
        </label>
      )}
      <div className="save-foot">
        {!transcript.trim() && <span className="muted small-text">Write the transcript first.</span>}
        {replaces && <span className="muted small-text">Replaces {voice?.name}'s {EMOTION_LABELS[emotion]} {LANG_NAMES[lang]} sample.</span>}
        {source.has_voice_track && <span className="muted small-text">Saves the voice-only track when “Voice only” is on.</span>}
        <span className="spacer" />
        <button type="button" className="btn ghost small" onClick={onCancel}>Cancel</button>
        <button className="btn primary small" disabled={!ok || busy}>{busy ? "Saving…" : "Save sample"}</button>
      </div>
    </form>
  );
}
