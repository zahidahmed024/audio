import { useEffect, useRef, useState } from "react";
import { api, ApiError, LANG_NAMES, waitForJob, type Lang, type Sample, type TranscribeResult } from "../api";
import { EMOTION_LABELS } from "../emotions";

const TIPS: Record<string, string> = {
  neutral: "Read in your normal speaking voice, at a relaxed pace.",
  narration: "Read as if telling a story to a child: expressive and unhurried.",
  whisper: "Whisper without using your voice, close to the microphone. Quiet, but every word clear.",
  angry: "Sound truly annoyed: firm and sharp. Do not shout into the microphone.",
  happy: "Smile while you read. It changes the sound.",
  sad: "Slow down and let your voice drop.",
  fear: "Tense and breathy, a little faster than normal.",
  surprise: "Lift your pitch on the surprising words.",
  shout: "Step back from the microphone before you raise your voice.",
  excited: "High energy, a bit faster than normal.",
  calm: "Soft and slow, like just before sleep.",
};
const MAX_SECONDS = 15;

interface Props {
  voiceId: string;
  lang: Lang;
  emotion: string;
  script: string;
  onSaved: (sample: Sample) => void;
  onClose: () => void;
}

export default function Recorder({ voiceId, lang, emotion, script, onSaved, onClose }: Props) {
  const [transcript, setTranscript] = useState(script);
  const [state, setState] = useState<"idle" | "recording" | "recorded" | "saving">("idle");
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const [take, setTake] = useState<{ blob: Blob; url: string; name: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [writing, setWriting] = useState(false);
  const transcriptNow = useRef(transcript);
  transcriptNow.current = transcript;
  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const raf = useRef<number>(0);
  const ctx = useRef<AudioContext | null>(null);

  useEffect(() => () => stopTracks(), []);
  useEffect(() => () => { if (take) URL.revokeObjectURL(take.url); }, [take]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && state !== "recording") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [state, onClose]);

  function stopTracks() {
    cancelAnimationFrame(raf.current);
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    ctx.current?.close().catch(() => undefined);
    ctx.current = null;
  }

  async function start() {
    setError(null);
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      });
      stream.current = media;
      const mime = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg"].find((m) => MediaRecorder.isTypeSupported(m));
      const rec = new MediaRecorder(media, mime ? { mimeType: mime } : undefined);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      rec.onstop = () => {
        stopTracks();
        const type = rec.mimeType || "audio/webm";
        const blob = new Blob(chunks, { type });
        const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
        const next = { blob, url: URL.createObjectURL(blob), name: `recording.${ext}` };
        setTake(next);
        setState("recorded");
        // The suggested text may still be in the box; only write a transcript when it is empty.
        if (!transcriptNow.current.trim()) void writeTranscript(next);
      };
      recorder.current = rec;

      const audioCtx = new AudioContext();
      ctx.current = audioCtx;
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      audioCtx.createMediaStreamSource(media).connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      const t0 = performance.now();
      const tick = () => {
        analyser.getFloatTimeDomainData(buf);
        let sum = 0;
        for (const v of buf) sum += v * v;
        setLevel(Math.min(1, Math.sqrt(sum / buf.length) * 4));
        const secs = (performance.now() - t0) / 1000;
        setElapsed(secs);
        if (secs >= MAX_SECONDS) rec.state === "recording" && rec.stop();
        else raf.current = requestAnimationFrame(tick);
      };
      rec.start();
      setState("recording");
      setTake(null);
      tick();
    } catch (e) {
      stopTracks();
      setError(e instanceof DOMException && e.name === "NotAllowedError"
        ? "Microphone access is blocked. Allow it in the browser's site settings, then try again."
        : `Could not start the microphone: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  function stop() {
    if (recorder.current?.state === "recording") recorder.current.stop();
  }

  function useFile(file: File | undefined) {
    if (!file) return;
    const next = { blob: file, url: URL.createObjectURL(file), name: file.name };
    setTake(next);
    setState("recorded");
    setElapsed(0);
    // An uploaded file says something other than the suggested text, so write it from the audio.
    setTranscript("");
    void writeTranscript(next);
  }

  async function writeTranscript(target: { blob: Blob; name: string } | null = take) {
    if (!target) return;
    setWriting(true);
    setError(null);
    try {
      const job = await waitForJob((await api.transcribeTake(target.blob, target.name, lang)).id);
      if (job.status !== "done") throw new Error(job.error ?? "Could not write the transcript.");
      const text = (job.result as TranscribeResult).text.trim();
      if (!text) throw new Error("No speech was heard in this take.");
      setTranscript(text);
    } catch (e) {
      setError(`${e instanceof Error ? e.message : String(e)} Type what is said instead.`);
    } finally {
      setWriting(false);
    }
  }

  async function save() {
    if (!take) return;
    setState("saving");
    setError(null);
    try {
      const sample = await api.addSample(voiceId, take.blob, take.name, emotion, lang, transcript);
      onSaved(sample);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      setState("recorded");
    }
  }

  const secs = elapsed.toFixed(1);
  const inRange = elapsed >= 5 && elapsed <= 12;

  return (
    <div className="sheet-backdrop" onMouseDown={(e) => e.target === e.currentTarget && state !== "recording" && onClose()}>
      <div className="sheet" role="dialog" aria-modal="true" aria-labelledby="rec-title">
        <header className="sheet-head">
          <h2 id="rec-title">{EMOTION_LABELS[emotion]} sample in {LANG_NAMES[lang]}</h2>
          <button className="icon-btn" aria-label="Close" onClick={onClose} disabled={state === "recording"}>✕</button>
        </header>
        <p className="tip">{TIPS[emotion]}</p>

        <label className="script-label" htmlFor="rec-script">
          Read this, or say anything. The box must hold exactly what the take says.
        </label>
        <textarea id="rec-script" className="script" lang={lang} value={transcript} rows={3}
          placeholder={writing ? "Listening to the take…" : "What the take says"}
          onChange={(e) => setTranscript(e.target.value)} disabled={state === "recording" || state === "saving" || writing} />
        {take && state !== "recording" && (
          <div className="editor-row">
            <button className="link subtle" onClick={() => writeTranscript()} disabled={writing || state === "saving"}>
              {writing ? "Writing…" : "Write it for me"}
            </button>
            <span className="muted small-text">Whisper listens to the take and writes the transcript. Check it before saving.</span>
          </div>
        )}

        <div className="rec-row">
          {state === "recording" ? (
            <button className="rec-btn live" onClick={stop} aria-label="Stop recording">
              <span className="rec-dot" /> Stop
            </button>
          ) : (
            <button className="rec-btn" onClick={start} disabled={state === "saving"}>
              <span className="rec-dot" /> {take ? "Record again" : "Record"}
            </button>
          )}
          <div className="meter" aria-hidden="true"><div style={{ width: `${Math.round(level * 100)}%` }} /></div>
          <span className={`rec-time${state === "recording" && inRange ? " good" : ""}`} aria-live="polite">
            {state === "recording" || elapsed > 0 ? `${secs} s` : "5–12 s"}
          </span>
        </div>

        {take && state !== "recording" && <audio className="take" controls src={take.url} />}

        <div className="sheet-foot">
          <label className="file-pick">
            Upload a file instead
            <input type="file" accept="audio/*,video/*" onChange={(e) => { useFile(e.target.files?.[0]); e.target.value = ""; }} />
          </label>
          <span className="spacer" />
          <button className="btn ghost" onClick={onClose} disabled={state === "recording"}>Cancel</button>
          <button className="btn primary" onClick={save} disabled={!take || state !== "recorded" || writing || !transcript.trim()}>
            {state === "saving" ? "Saving…" : "Save sample"}
          </button>
        </div>
        {error && <p className="error">{error}</p>}
        {error?.includes("too long") && (
          <p className="muted small-text">For a long recording, use the <a href="#create" onClick={onClose}>Voice creator</a>: it finds the best clips for you.</p>
        )}
      </div>
    </div>
  );
}
