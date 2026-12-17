import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, ApiError, LANG_NAMES, LANGS, waitForJob, type Job, type Lang, type LexEntry, type Meta, type ModelsState,
  type SegmentPlan, type Storyteller, type Voice,
} from "../api";
import MoodRibbon from "../components/MoodRibbon";
import RecentRenders from "../components/RecentRenders";
import TagEditor, { buildAliasMap, type TagEditorHandle } from "../components/TagEditor";
import WordPanel from "../components/WordPanel";
import { EMOTION_LABELS, EMOTION_ORDER, emotionColor, inkOn } from "../emotions";
import { playUrl } from "../speech";
import { useStudioDraft } from "../useStudioDraft";

const STARTER = `[narration] Once upon a time, in a small village by the river, there lived an old storyteller.

[whisper] সে রাতে সবাই ঘুমিয়ে পড়লে, সে চুপিচুপি নদীর ধারে যেত।
কে ওখানে? (ভয়)

राजा ने कहा, मैं तुमसे बहुत नाराज़ हूँ! (गुस्सा)

[pause=1] [happy] And from that day on, the village was never quiet again.`;

function useStored(key: string, initial: string): [string, (v: string) => void] {
  const [value, setValue] = useState(() => localStorage.getItem(key) ?? initial);
  return [value, (v: string) => { setValue(v); localStorage.setItem(key, v); }];
}

const STRATEGY_TEXT: Record<SegmentPlan["strategy"], string> = {
  sample: "your recorded sample",
  tag: "the model's own mood",
  description: "a described tone",
  dsp: "an approximate effect",
  none: "plain voice",
};

function strategyLine(s: SegmentPlan): string {
  if (!s.model_name) return "";
  if (s.strategy === "sample" && s.sample) {
    const [emo, lang] = s.sample.split("/");
    return `${s.model_name}, from your ${(EMOTION_LABELS[emo] ?? emo).toLowerCase()} sample in ${LANG_NAMES[lang as "bn"] ?? lang}`;
  }
  if (s.strategy === "description" && s.speaker) return `${s.model_name}, read by ${s.speaker}`;
  return `${s.model_name}, ${STRATEGY_TEXT[s.strategy]}`;
}

interface Props {
  meta: Meta;
  voices: Voice[];
  models: ModelsState;
}

export default function Studio({ meta, voices, models }: Props) {
  const draft = useStudioDraft(STARTER);
  const { text, setText, voiceId, setVoiceId, speed, setSpeed } = draft;
  // One storyteller per language, stored as {"bn": "Arjun", ...} and sent as "bn:Arjun,hi:Rohit".
  const [tellersRaw, setTellersRaw] = useStored("vs.storytellers", "{}");
  const [tab, setTab] = useState<"sentences" | "renders">("sentences");
  const [rendersKey, setRendersKey] = useState(0);
  const [lexicon, setLexicon] = useState<LexEntry[]>([]);
  const [scope, setScope] = useState<"prefix" | "suffix">("prefix");
  const [plan, setPlan] = useState<SegmentPlan[]>([]);
  const [parseError, setParseError] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [previewing, setPreviewing] = useState<number | null>(null);
  const [planTick, setPlanTick] = useState(0);
  const editor = useRef<TagEditorHandle>(null);
  const listRef = useRef<HTMLOListElement>(null);
  const aliases = useMemo(() => buildAliasMap(meta.emotions), [meta.emotions]);

  const refreshLexicon = useCallback(() => {
    api.lexicon().then(setLexicon).catch(() => {});
    setPlanTick((n) => n + 1);
  }, []);
  useEffect(() => { api.lexicon().then(setLexicon).catch(() => {}); }, []);

  const voice = voices.find((v) => v.id === voiceId) ?? null;
  const tellers = useMemo<Record<string, string>>(() => {
    try { return JSON.parse(tellersRaw) ?? {}; } catch { return {}; }
  }, [tellersRaw]);
  const speaker = Object.entries(tellers).filter(([, n]) => n).map(([l, n]) => `${l}:${n}`).join(",");
  const storytellers = useMemo(() => {
    const byLang: Partial<Record<Lang, Storyteller[]>> = {};
    for (const m of models.installed) {
      if (m.status !== "ready") continue;
      for (const [lang, list] of Object.entries(m.caps?.storytellers ?? {}) as [Lang, Storyteller[]][]) {
        const seen = new Set((byLang[lang] ?? []).map((t) => t.name));
        byLang[lang] = [...(byLang[lang] ?? []), ...list.filter((t) => !seen.has(t.name))];
      }
    }
    return byLang;
  }, [models.installed]);
  const request = { text, voice_id: voice?.id ?? null, speaker: speaker || null, speed };

  useEffect(() => {
    const t = setTimeout(() => {
      api.parse(request)
        .then((r) => { setPlan(r.segments); setParseError(null); })
        .catch((e) => setParseError(e instanceof Error ? e.message : String(e)));
    }, 350);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, voice?.id, speaker, speed, models, planTick]);

  const speech = plan.filter((s) => s.kind === "speech");
  const blocking = speech.find((s) => s.error);
  const tellerLangs = LANGS.filter((l) => speech.some((s) => s.strategy === "description" && s.lang === l)
    && (storytellers[l]?.length ?? 0) > 0);
  // Lines on a cloning engine carry the voice's sample; lines read by a storyteller do not.
  const voiceUnused = !!voice && speech.length > 0 && !speech.some((s) => s.sample);
  const tellerEngines = [...new Set(speech.filter((s) => s.strategy === "description").map((s) => s.model_name))];
  const busy = job?.status === "queued" || job?.status === "running";
  const warnings = speech.reduce((n, s) => n + s.warnings.length, 0);

  function select(index: number) {
    setSelected(index);
    listRef.current?.querySelector(`[data-index="${index}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  async function render() {
    setRenderError(null);
    try {
      const started = await api.render(request);
      setJob(started);
      const done = await waitForJob(started.id, setJob);
      if (done.status === "error") setRenderError(done.error);
      setPlanTick((n) => n + 1);
      setRendersKey((n) => n + 1);
    } catch (e) {
      setRenderError(e instanceof ApiError ? e.message : String(e));
    }
  }

  async function preview(index: number) {
    setPreviewing(index);
    setRenderError(null);
    try {
      const started = await api.preview({ ...request, index });
      const done = await waitForJob(started.id);
      if (done.status === "done") await playUrl(api.jobAudioUrl(done.id));
      else if (done.error) setRenderError(done.error);
      setPlanTick((n) => n + 1);
    } catch (e) {
      setRenderError(e instanceof Error ? e.message : String(e));
    } finally {
      setPreviewing(null);
    }
  }

  return (
    <div className="studio">
      <section className="studio-write" aria-label="Story">
        <header className="page-head">
          <h1>Studio</h1>
          <p>Write in Bangla, Hindi or English. Tags in brackets set the mood.</p>
        </header>

        <div className="tagbar" role="toolbar" aria-label="Insert emotion tag">
          <div className="scope" role="radiogroup" aria-label="Tag applies to">
            <button role="radio" aria-checked={scope === "prefix"} className={scope === "prefix" ? "on" : ""}
              onClick={() => setScope("prefix")} title="Inserts [tag]: applies until the next tag">
              From here on
            </button>
            <button role="radio" aria-checked={scope === "suffix"} className={scope === "suffix" ? "on" : ""}
              onClick={() => setScope("suffix")} title="Inserts (tag) after the sentence: applies to that sentence only">
              This sentence
            </button>
          </div>
          <div className="chips">
            {EMOTION_ORDER.map((e) => {
              const bg = emotionColor(e);
              return (
                <button key={e} className="chip" style={{ background: bg, color: inkOn(bg) }}
                  onClick={() => editor.current?.insert(scope === "prefix" ? `[${e}]` : `(${e})`, scope)}>
                  {EMOTION_LABELS[e]}
                </button>
              );
            })}
            <button className="chip chip-meta" onClick={() => editor.current?.insert("[pause=1]", "prefix")}>Pause</button>
          </div>
        </div>

        {draft.incoming && (
          <div className="banner" role="status">
            <span>{draft.incoming.updated_by === "claude" ? "Claude sent a new version of the story" : "The story was changed in another window"} while you were editing.</span>
            <button className="btn small" onClick={draft.acceptIncoming}>Load the new version</button>
            <button className="btn ghost small" onClick={draft.keepMine}>Keep mine</button>
          </div>
        )}
        {draft.replaced && !draft.incoming && (
          <div className="banner banner-claude" role="status">
            <span>Claude updated the story.</span>
            <button className="btn ghost small" onClick={draft.undoReplace}>Undo</button>
            <button className="btn ghost small" onClick={draft.dismissReplace} aria-label="Dismiss">OK</button>
          </div>
        )}

        <TagEditor ref={editor} value={text} onChange={setText} aliases={aliases}
          placeholder="Once upon a time… [whisper] then write what is whispered."
          wordPanel={(word, close) => (
            <WordPanel word={word.text} lexicon={lexicon} onLexiconChange={refreshLexicon} onClose={close}
              request={{ text: "", voice_id: voice?.id ?? null, speaker: speaker || null, speed }} />
          )} />
        <p className="editor-hint muted">Click a word to hear it, or to fix how it is said.</p>

        <MoodRibbon segments={plan} selected={selected} onSelect={select} />

        <details className="guide">
          <summary>How tags work</summary>
          <dl>
            <dt><code>[whisper]</code> Once upon a time…</dt>
            <dd>Square brackets set the mood from here until the next tag. <code>[normal]</code> goes back to neutral.</dd>
            <dt>now i am mad at you <code>(angry)</code></dt>
            <dd>Round brackets after a sentence change only that sentence. Words in Bangla and Hindi work too: <code>(রাগ)</code>, <code>(गुस्सा)</code>, <code>(ফিসফিস করে)</code>.</dd>
            <dt><code>[pause=1.5]</code></dt>
            <dd>Adds 1.5 seconds of silence.</dd>
            <dt><code>[en]</code> namaste <code>[auto]</code></dt>
            <dd>Forces a language. Otherwise the script of each sentence decides.</dd>
          </dl>
          <p className="muted">Ordinary brackets, like “(see page 2)”, are read aloud as text.</p>
        </details>
      </section>

      <section className="studio-segments" aria-label="Sentences and renders">
        <div className="seg-head" role="tablist" aria-label="Right panel">
          <button role="tab" aria-selected={tab === "sentences"} className={tab === "sentences" ? "tab on" : "tab"}
            onClick={() => setTab("sentences")}>
            {speech.length} {speech.length === 1 ? "sentence" : "sentences"}
          </button>
          <button role="tab" aria-selected={tab === "renders"} className={tab === "renders" ? "tab on" : "tab"}
            onClick={() => setTab("renders")}>
            Recent renders
          </button>
          {tab === "sentences" && warnings > 0 && <span className="warn-count">{warnings} {warnings === 1 ? "note" : "notes"}</span>}
        </div>
        {tab === "renders" ? (
          <div className="seg-list">
            <RecentRenders refreshKey={rendersKey} onUseText={(r) => {
              setText(r.text);
              if (r.voice_id && voices.some((v) => v.id === r.voice_id)) setVoiceId(r.voice_id);
              setTab("sentences");
            }} />
          </div>
        ) : (<>
        {parseError && <p className="error">{parseError}</p>}
        <ol className="seg-list" ref={listRef}>
          {speech.map((s) => {
            const color = emotionColor(s.emotion);
            return (
              <li key={s.index} data-index={s.index}
                className={`seg${selected === s.index ? " selected" : ""}${s.error ? " has-error" : ""}`}
                onClick={() => setSelected(s.index)}>
                <span className="seg-mood" style={{ background: color }} aria-hidden="true" />
                <div className="seg-body">
                  <div className="seg-tags">
                    <span className="seg-emotion">{EMOTION_LABELS[s.emotion] ?? s.emotion}</span>
                    <span className="seg-lang">{LANG_NAMES[s.lang]}</span>
                    {s.cached && <span className="seg-ready" title="Already rendered">ready</span>}
                  </div>
                  <p className="seg-text" lang={s.lang}>{s.text}</p>
                  {s.spoken && s.spoken !== s.text && (
                    <p className="seg-spoken" lang={s.lang}><span>Spoken as</span> {s.spoken}</p>
                  )}
                  {s.error ? <p className="seg-error">{s.error}</p> : <p className="seg-engine">{strategyLine(s)}</p>}
                  {s.warnings.map((w) => <p key={w} className="seg-warn">{w}</p>)}
                </div>
                <button className="icon-btn" disabled={!!s.error || previewing !== null || busy}
                  aria-label={`Play sentence ${s.index + 1}`} title="Play this sentence"
                  onClick={(e) => { e.stopPropagation(); preview(s.index); }}>
                  {previewing === s.index ? <span className="spinner" /> : <PlayIcon />}
                </button>
              </li>
            );
          })}
        </ol>
        </>)}
      </section>

      <footer className="transport">
        <label className="field">
          <span>Voice</span>
          <select value={voice?.id ?? ""} onChange={(e) => setVoiceId(e.target.value)}>
            <option value="">No voice selected</option>
            {voices.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name} ({v.samples.length} samples){v.licence_status && v.licence_status !== "commercial" ? `, ${v.licence_label?.toLowerCase()}` : ""}
              </option>
            ))}
          </select>
        </label>
        {tellerLangs.map((lang) => {
          const list = storytellers[lang] ?? [];
          const current = list.some((t) => t.name === tellers[lang]) ? tellers[lang] : "";
          return (
            <label key={lang} className="field">
              <span>{LANG_NAMES[lang]} storyteller</span>
              <select value={current}
                onChange={(e) => setTellersRaw(JSON.stringify({ ...tellers, [lang]: e.target.value }))}>
                <option value="">Default: {tellerLabel(list[0])}</option>
                {list.map((t) => <option key={t.name} value={t.name}>{tellerLabel(t)}</option>)}
              </select>
            </label>
          );
        })}
        <label className="field field-speed">
          <span>Speed {speed.toFixed(2)}×</span>
          <input type="range" min={0.7} max={1.3} step={0.05} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
        </label>

        <div className="transport-main">
          {busy ? (
            <>
              <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={job!.total} aria-valuenow={job!.done}>
                <div style={{ width: `${Math.round(job!.progress * 100)}%` }} />
              </div>
              <span className="progress-label">Rendering {job!.done} of {job!.total}</span>
              <button className="btn ghost" onClick={() => api.cancelJob(job!.id)}>Cancel</button>
            </>
          ) : (
            <button className="btn primary" disabled={!speech.length || !!blocking} onClick={render}
              title={blocking?.error ?? undefined}>
              Render story
            </button>
          )}
          {job?.status === "done" && job.output && !busy && (
            <div className="result">
              <audio controls src={api.jobAudioUrl(job.id)} />
              <a className="btn ghost" href={api.jobAudioUrl(job.id, true)}>Download</a>
            </div>
          )}
        </div>
        {voiceUnused && (
          <p className="transport-note">
            {voice!.name} is not used: every line is read by {tellerEngines.join(" and ") || "an engine without cloning"}
            {tellerEngines.length ? ", which has its own storytellers" : ""}. To hear {voice!.name}, choose Indic-Mio or
            an F5 engine for the language on the <a href="#models">Models page</a>.
          </p>
        )}
        {(renderError || blocking) && (
          <p className="error transport-error">{renderError ?? `Sentence ${blocking!.index + 1}: ${blocking!.error}`}</p>
        )}
      </footer>
    </div>
  );
}

function tellerLabel(t: Storyteller | undefined): string {
  if (!t) return "";
  return t.gender ? `${t.name} (${t.gender})` : t.name;
}

function PlayIcon() {
  return (
    <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
      <path d="M6 4.5v11l9-5.5z" fill="currentColor" />
    </svg>
  );
}
