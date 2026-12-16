import { useCallback, useEffect, useState } from "react";
import { api, ApiError, LANG_NAMES, LANGS, waitForJob, type Lang, type TranscribeResult, type Voice } from "../api";
import { EMOTION_LABELS, EMOTION_ORDER } from "../emotions";
import Waveform, { type Range } from "./Waveform";
import { decodePeaks, peaksFromBuffer, useRangePlayer } from "./useRangePlayer";

interface Props {
  voice: Voice;
  sampleId: string;
  onClose: () => void;
  onChanged: () => Promise<void>;
}

/** Trim, clean, re-transcribe and move a voice sample. */
export default function SampleEditor({ voice, sampleId, onClose, onChanged }: Props) {
  const sample = voice.samples.find((s) => s.id === sampleId);
  const url = sample ? `${api.sampleUrl(voice.id, sample.id)}?v=${sample.sha256.slice(0, 12)}` : null;
  const [buffer, setBuffer] = useState<AudioBuffer | null>(null);
  const [selection, setSelection] = useState<Range | null>(null);
  const [transcript, setTranscript] = useState(sample?.transcript ?? "");
  const [emotion, setEmotion] = useState(sample?.emotion ?? "neutral");
  const [lang, setLang] = useState<Lang>(sample?.lang ?? "bn");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmReplace, setConfirmReplace] = useState(false);
  const [checkText, setCheckText] = useState(false);
  const player = useRangePlayer(url);

  useEffect(() => {
    if (!url) return;
    let live = true;
    decodePeaks(url).then(({ buffer }) => live && (setBuffer(buffer), setSelection(null))).catch(() => undefined);
    return () => { live = false; };
  }, [url]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && !busy) onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, onClose]);

  const loadPeaks = useCallback(async (start: number, end: number, bins: number) =>
    buffer ? peaksFromBuffer(buffer, start, end, bins) : [], [buffer]);

  if (!sample) return null;

  async function run(label: string, fn: () => Promise<unknown>) {
    setBusy(label);
    setError(null);
    try {
      await fn();
      await onChanged();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setConfirmReplace(true);
      else setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  const changed = transcript.trim() !== sample.transcript || emotion !== sample.emotion || lang !== sample.lang;
  const duration = buffer?.duration ?? sample.duration;
  const trimLength = selection ? selection.end - selection.start : duration;

  return (
    <div className="sheet-backdrop" onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose()}>
      <div className="sheet wide" role="dialog" aria-modal="true" aria-labelledby="edit-title">
        <header className="sheet-head">
          <h2 id="edit-title">{voice.name}: {EMOTION_LABELS[sample.emotion]} sample in {LANG_NAMES[sample.lang]}</h2>
          <button className="icon-btn" aria-label="Close" onClick={onClose} disabled={!!busy}>✕</button>
        </header>

        {buffer ? (
          <Waveform duration={duration} loadPeaks={loadPeaks} peaksKey={url ?? ""} selection={selection}
            onSelection={setSelection} playhead={player.playhead} onSeek={player.seek} height={110}
            onTogglePlay={() => player.playing ? player.stop() : player.playRange(selection?.start ?? 0, selection?.end ?? null)}
            label="Sample waveform" />
        ) : <p className="muted">Loading the sample…</p>}

        <div className="editor-row">
          <button className="btn" onClick={() => player.playing ? player.stop() : player.playRange(selection?.start ?? 0, selection?.end ?? null)}>
            {player.playing ? "Stop" : selection ? "Play selection" : "Play"}
          </button>
          <button className="btn" disabled={!selection || !!busy || trimLength < 2.5}
            onClick={() => selection && run("trim", async () => {
              await api.trimSample(voice.id, sample.id, selection.start, selection.end);
              setCheckText(true);
            })}>
            {busy === "trim" ? "Trimming…" : "Keep only the selection"}
          </button>
          <button className="btn" disabled={!!busy} onClick={() => run("clean", () => api.cleanSample(voice.id, sample.id))}
            title="Removes rumble and steady background noise">{busy === "clean" ? "Cleaning…" : "Clean noise"}</button>
          {sample.edited && (
            <button className="btn ghost" disabled={!!busy} onClick={() => run("reset", async () => {
              await api.resetSample(voice.id, sample.id);
              setCheckText(false);
            })}>
              Reset to original
            </button>
          )}
          <span className="muted small-text">{duration.toFixed(1)} s{selection ? `, selection ${trimLength.toFixed(1)} s` : ""}</span>
        </div>
        {sample.warnings.length > 0 && <p className="notice-warn">{sample.warnings.join(" ")}</p>}
        {checkText && (
          <p className="notice-warn" role="status">
            The audio is shorter now. Change the transcript to match what is still said, or use Write it for me.
          </p>
        )}

        <label className="script-label" htmlFor="edit-transcript">Transcript: exactly what is said</label>
        <textarea id="edit-transcript" className="script" lang={lang} rows={3} value={transcript}
          onChange={(e) => { setTranscript(e.target.value); setCheckText(false); }} />
        <div className="editor-row">
          <button className="link subtle" disabled={!!busy} onClick={() => run("transcribe", async () => {
            const job = await waitForJob((await api.transcribeSample(voice.id, sample.id)).id);
            if (job.status !== "done") throw new Error(job.error ?? "Could not write the transcript.");
            setTranscript((job.result as TranscribeResult).text);
            setCheckText(false);
          })}>{busy === "transcribe" ? "Writing…" : "Write it for me"}</button>
          <label className="field">
            <span>Mood</span>
            <select value={emotion} onChange={(e) => { setEmotion(e.target.value); setConfirmReplace(false); }}>
              {EMOTION_ORDER.map((m) => <option key={m} value={m}>{EMOTION_LABELS[m]}</option>)}
            </select>
          </label>
          <label className="field">
            <span>Language</span>
            <select value={lang} onChange={(e) => { setLang(e.target.value as Lang); setConfirmReplace(false); }}>
              {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
            </select>
          </label>
        </div>

        <div className="sheet-foot">
          {confirmReplace && (
            <span className="confirm">
              This voice already has a {EMOTION_LABELS[emotion]} {LANG_NAMES[lang]} sample.
              <button className="btn danger small" onClick={() => run("save", () =>
                api.updateSample(voice.id, sample.id, { transcript, emotion, lang, replace: true }).then(() => setConfirmReplace(false)))}>
                Replace it
              </button>
            </span>
          )}
          <span className="spacer" />
          <button className="btn ghost" onClick={onClose} disabled={!!busy}>Close</button>
          <button className="btn primary" disabled={!changed || !transcript.trim() || !!busy}
            onClick={() => run("save", () => api.updateSample(voice.id, sample.id, { transcript, emotion, lang }))}>
            {busy === "save" ? "Saving…" : "Save changes"}
          </button>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
      </div>
    </div>
  );
}
