import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, ApiError, LANG_NAMES, LANGS, waitForJob,
  type Lang, type LibrarySource, type LibrarySpeaker, type LibraryState, type Voice,
} from "../api";
import { EMOTION_LABELS, emotionColor, inkOn } from "../emotions";

interface Props {
  voices: Voice[];
  refreshVoices: () => Promise<void>;
}

type Gender = "all" | "female" | "male";
type TryState = { lang: Lang; status: "running" | "done" | "error"; url?: string; error?: string };

const errorText = (err: unknown) => (err instanceof ApiError ? err.message : String(err));
const day = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "";
const busy = (s: LibrarySource) => s.job?.status === "queued" || s.job?.status === "running";

export default function Library({ voices, refreshVoices }: Props) {
  const [lib, setLib] = useState<LibraryState | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [speakers, setSpeakers] = useState<LibrarySpeaker[]>([]);
  const [notes, setNotes] = useState<string[]>([]);
  const [gender, setGender] = useState<Gender>("all");
  const [hideAdded, setHideAdded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState(false);
  const [adding, setAdding] = useState<LibrarySpeaker | null>(null);
  const [added, setAdded] = useState<string | null>(null);

  const load = useCallback(async () => {
    const state = await api.library();
    setLib(state);
    return state;
  }, []);

  useEffect(() => {
    load().then((state) => {
      const first = state.sources.find((s) => s.enabled && s.fetched) ?? state.sources.find((s) => s.enabled);
      setSelected((cur) => cur ?? first?.id ?? null);
    }).catch((err) => setError(errorText(err)));
  }, [load]);

  const source = lib?.sources.find((s) => s.id === selected) ?? null;
  const fetching = !!source && busy(source);

  const loadSpeakers = useCallback(async (id: string) => {
    const res = await api.librarySpeakers(id);
    setSpeakers(res.speakers);
    setNotes(res.notes);
  }, []);

  useEffect(() => {
    setConfirmRemove(false);
    setSpeakers([]);
    setNotes([]);
    if (selected) loadSpeakers(selected).catch((err) => setError(errorText(err)));
  }, [selected, loadSpeakers]);

  // While a fetch runs, follow its progress; when it ends, show what it found.
  const anyBusy = lib?.sources.some(busy) ?? false;
  useEffect(() => {
    if (!anyBusy) return;
    const timer = window.setInterval(async () => {
      const state = await load();
      const now = state.sources.find((s) => s.id === selected);
      if (now && !busy(now) && now.job?.status === "done") loadSpeakers(now.id);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [anyBusy, load, loadSpeakers, selected]);

  async function fetchSource() {
    if (!source) return;
    setError(null);
    try {
      await api.libraryFetch(source.id);
      await load();
    } catch (err) {
      setError(errorText(err));
    }
  }

  async function removeSource() {
    if (!source) return;
    try {
      await api.libraryRemove(source.id);
      setConfirmRemove(false);
      setSpeakers([]);
      await load();
    } catch (err) {
      setError(errorText(err));
    }
  }

  const shown = useMemo(() => speakers
    .filter((sp) => gender === "all" || sp.gender === gender)
    .filter((sp) => !hideAdded || sp.added_as.length === 0)
    .sort((a, b) => b.quality - a.quality || a.label.localeCompare(b.label)), [speakers, gender, hideAdded]);

  if (!lib) {
    return <p className="loading">{error ?? "Loading the voice library…"}</p>;
  }

  const offered = lib.sources.filter((s) => s.enabled);
  const notOffered = lib.sources.filter((s) => !s.enabled);

  return (
    <div className="library">
      <aside className="lib-sources" aria-label="Voice sources">
        <header className="page-head">
          <h1>Voice library</h1>
          <p>Voices recorded for datasets whose licence allows commercial use. Hear them, try them, and add the
            ones you like. Indic-Mio reads every library voice, in Bangla, Hindi and English.</p>
        </header>
        <ul className="lib-source-list">
          {offered.map((s) => (
            <li key={s.id}>
              <button type="button" className={s.id === selected ? "lib-source active" : "lib-source"}
                aria-current={s.id === selected ? "true" : undefined} onClick={() => setSelected(s.id)}>
                <span className="lib-source-name">{s.name}</span>
                <span className="lib-source-meta">{s.languages.map((l) => LANG_NAMES[l]).join(", ")}, {s.licence_name}</span>
                {busy(s) ? (
                  <span className="progress" aria-label={`Fetching, ${Math.round((s.job?.progress ?? 0) * 100)}%`}>
                    <span style={{ width: `${Math.round((s.job?.progress ?? 0) * 100)}%` }} />
                  </span>
                ) : s.fetched ? (
                  <span className="lib-source-state ok">{s.speakers} {s.speakers === 1 ? "voice" : "voices"}</span>
                ) : s.job?.status === "error" ? (
                  <span className="lib-source-state error">Fetch failed</span>
                ) : (
                  <span className="lib-source-state">{s.access === "gated" ? "Needs access on Hugging Face" : "Not fetched"}</span>
                )}
              </button>
            </li>
          ))}
        </ul>
        {notOffered.length > 0 && (
          <details className="lib-not-offered">
            <summary>Not offered ({notOffered.length})</summary>
            <ul>
              {notOffered.map((s) => (
                <li key={s.id}><strong>{s.name}.</strong> {s.disabled_reason}</li>
              ))}
            </ul>
          </details>
        )}
        <p className="small muted lib-cache">
          Samples use {lib.cache_mb} MB of the {lib.cache_limit_mb} MB set aside. Voices you add keep their own copy.
        </p>
      </aside>

      <section className="lib-main" aria-label={source ? `${source.name} voices` : "Voices"}>
        {!lib.mio_ready && (
          <p className="warn-box">Install Indic-Mio on the <a href="#models">Models page</a> to try or add library voices.</p>
        )}
        {source && (
          <header className="lib-head">
            <div className="lib-head-text">
              <h2>{source.name}</h2>
              <p>{source.description}</p>
              <p className="license">
                <span className="flag lic-commercial">{source.licence_name}</span>
                <a href={source.licence_page} target="_blank" rel="noreferrer">Licence page</a>
                <a href={source.home} target="_blank" rel="noreferrer">About the dataset</a>
                {source.licence_checked && <span>Licence checked on Hugging Face on {day(source.licence_checked)}</span>}
              </p>
              <p className="small muted">Credit saved with every voice you add: {source.credit.replace("{speaker}", "…")}</p>
            </div>
            <div className="lib-head-actions">
              {fetching ? (
                <>
                  <span className="progress-label">Fetching {Math.round((source.job?.progress ?? 0) * 100)}%</span>
                  <button type="button" className="btn small" onClick={() => source.job && api.cancelJob(source.job.id).then(load)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button type="button" className={source.fetched ? "btn small" : "btn primary"} onClick={fetchSource}>
                  {source.fetched ? "Fetch again" : "Fetch voices"}
                </button>
              )}
              {source.fetched && !fetching && (confirmRemove ? (
                <span className="confirm">
                  Remove the fetched samples?
                  <button type="button" className="btn small danger" onClick={removeSource}>Remove</button>
                  <button type="button" className="btn small ghost" onClick={() => setConfirmRemove(false)}>Keep</button>
                </span>
              ) : (
                <button type="button" className="btn small ghost" onClick={() => setConfirmRemove(true)}>Remove samples</button>
              ))}
            </div>
          </header>
        )}

        {error && <p className="error" role="alert">{error}</p>}
        {source?.job?.status === "error" && !fetching && <p className="error" role="alert">{source.job.error}</p>}
        {added && <p className="notice" role="status">{added}</p>}

        {source && !source.fetched && !fetching && (
          <div className="empty">
            <h3>Nothing fetched yet</h3>
            <p className="muted">
              {source.download_note ?? `Reads at most ${source.budget_mb} MB from Hugging Face and keeps only short samples.`}
              {" "}The licence on Hugging Face is checked first; nothing is read if it has changed.
            </p>
            {source.access === "gated" && (
              <p className="muted">
                This dataset asks you to request access. Open <a href={source.home} target="_blank" rel="noreferrer">its page</a> while
                signed in to Hugging Face, read its terms, and request access if you agree. Then fetch.
              </p>
            )}
          </div>
        )}

        {speakers.length > 0 && (
          <>
            <div className="lib-filters">
              <div className="scope" role="group" aria-label="Show">
                {(["all", "female", "male"] as Gender[]).map((g) => (
                  <button key={g} type="button" aria-pressed={gender === g} className={gender === g ? "on" : ""}
                    onClick={() => setGender(g)}>
                    {g === "all" ? "All" : g === "female" ? "Female" : "Male"}
                  </button>
                ))}
              </div>
              <label className="check">
                <input type="checkbox" checked={hideAdded} onChange={(e) => setHideAdded(e.target.checked)} />
                Hide voices already added
              </label>
              <span className="muted small">{shown.length} of {speakers.length}</span>
            </div>
            {notes.map((n) => <p key={n} className="small muted">{n}</p>)}
            <ul className="lib-grid">
              {shown.map((sp) => (
                <SpeakerCard key={sp.id} source={source!} speaker={sp} mioReady={lib.mio_ready}
                  onAdd={() => { setAdded(null); setAdding(sp); }} />
              ))}
            </ul>
          </>
        )}
      </section>

      {adding && source && (
        <AddSheet source={source} speaker={adding} voices={voices} onClose={() => setAdding(null)}
          onAdded={async (v) => {
            setAdding(null);
            setAdded(`Added ${v.name} to your voices. Choose it in the Studio's Voice menu.`);
            await Promise.all([refreshVoices(), loadSpeakers(source.id)]);
          }} />
      )}
    </div>
  );
}

function describe(sp: LibrarySpeaker): string {
  const parts: string[] = [];
  if (sp.gender) parts.push(sp.gender === "female" ? "Female" : "Male");
  parts.push(LANG_NAMES[sp.lang]);
  if (sp.pitch_hz) parts.push(`${Math.round(sp.pitch_hz)} Hz`);
  return parts.join(", ") + (sp.gender_estimated ? " (gender guessed from pitch)" : "");
}

function SpeakerCard({ source, speaker: sp, mioReady, onAdd }: {
  source: LibrarySource;
  speaker: LibrarySpeaker;
  mioReady: boolean;
  onAdd: () => void;
}) {
  const [playing, setPlaying] = useState<string | null>(null);
  const [tryLang, setTryLang] = useState<Lang>(sp.lang);
  const [trial, setTrial] = useState<TryState | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);

  useEffect(() => () => audio.current?.pause(), []);

  function play(mood: string) {
    audio.current?.pause();
    if (playing === mood) { setPlaying(null); return; }
    const a = new Audio(api.libraryAudioUrl(source.id, sp.id, mood));
    a.onended = () => setPlaying(null);
    audio.current = a;
    setPlaying(mood);
    a.play().catch(() => setPlaying(null));
  }

  async function tryVoice() {
    audio.current?.pause();
    setPlaying(null);
    setTrial({ lang: tryLang, status: "running" });
    try {
      const job = await api.libraryTry(source.id, sp.id, tryLang);
      const done = await waitForJob(job.id);
      if (done.status !== "done") throw new Error(done.error ?? "The test sentence could not be made.");
      setTrial({ lang: tryLang, status: "done", url: api.jobAudioUrl(done.id) });
    } catch (err) {
      setTrial({ lang: tryLang, status: "error", error: errorText(err) });
    }
  }

  const same = sp.sounds_like && sp.sounds_like.similarity >= 0.7;
  return (
    <li className="lib-card">
      <div className="lib-card-head">
        <h3>{sp.label}</h3>
        <span className={sp.quality >= 80 ? "lib-quality good" : "lib-quality"} title={sp.notes.join(". ") || "Clean studio sound"}>
          Quality {sp.quality}
        </span>
      </div>
      <p className="small muted">{describe(sp)}</p>

      <div className="mood-strip" role="group" aria-label="Samples by mood">
        {sp.clips.map((c) => {
          const color = emotionColor(c.mood);
          const on = playing === c.mood;
          return (
            <button key={c.mood} type="button" className={on ? "mood-key on" : "mood-key"}
              style={{ background: color, color: inkOn(color) }}
              aria-pressed={on} aria-label={`${on ? "Stop" : "Play"} ${EMOTION_LABELS[c.mood] ?? c.mood} sample, ${c.duration.toFixed(1)} s`}
              title={c.transcript}
              onClick={() => play(c.mood)}>
              <span aria-hidden="true">{on ? "■" : "▶"}</span> {EMOTION_LABELS[c.mood] ?? c.mood}
            </button>
          );
        })}
      </div>

      {sp.added_as.length > 0 ? (
        <p className="small lib-added">Added as {sp.added_as.map((v) => v.name).join(", ")}. <a href="#voices">Open Voices</a></p>
      ) : sp.sounds_like ? (
        <p className="small lib-like">
          {same ? `Probably already in your voices as ${sp.sounds_like.name}` : `Sounds a little like ${sp.sounds_like.name}`}
          {" "}({Math.round(sp.sounds_like.similarity * 100)}% alike)
        </p>
      ) : null}

      <div className="lib-card-actions">
        <label className="sr-only" htmlFor={`try-${sp.id}`}>Language of the test sentence</label>
        <select id={`try-${sp.id}`} value={tryLang} onChange={(e) => setTryLang(e.target.value as Lang)} disabled={!mioReady}>
          {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
        </select>
        <button type="button" className="btn small" disabled={!mioReady || trial?.status === "running"} onClick={tryVoice}>
          {trial?.status === "running" ? <><span className="spinner" aria-hidden="true" /> Making</> : "Try"}
        </button>
        <span className="spacer" />
        <button type="button" className="btn small primary" disabled={!mioReady} onClick={onAdd}>Add to my voices</button>
      </div>
      {trial?.status === "done" && trial.url && (
        <audio className="take" src={trial.url} controls autoPlay aria-label={`${sp.label} reading a ${LANG_NAMES[trial.lang]} test sentence`} />
      )}
      {trial?.status === "error" && <p className="error small" role="alert">{trial.error}</p>}
    </li>
  );
}

function AddSheet({ source, speaker: sp, voices, onClose, onAdded }: {
  source: LibrarySource;
  speaker: LibrarySpeaker;
  voices: Voice[];
  onClose: () => void;
  onAdded: (v: Voice) => void;
}) {
  const [name, setName] = useState(sp.suggested_name ?? "");
  const [moods, setMoods] = useState<string[]>(sp.clips.map((c) => c.mood));
  const [consent, setConsent] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const taken = voices.some((v) => v.name.trim().toLowerCase() === name.trim().toLowerCase());

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      onAdded(await api.libraryAdd(source.id, sp.id, { name: name.trim(), consent, moods }));
    } catch (err) {
      setError(errorText(err));
      setSaving(false);
    }
  }

  return (
    <div className="sheet-backdrop" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <form className="sheet" role="dialog" aria-modal="true" aria-labelledby="add-title" onSubmit={save}>
        <div className="sheet-head">
          <h2 id="add-title">Add {sp.label}</h2>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>×</button>
        </div>
        <label className="field">
          <span>Name</span>
          <input value={name} maxLength={60} autoFocus onChange={(e) => setName(e.target.value)} />
          {taken && <span className="small" style={{ color: "var(--warn)" }}>You already have a voice with this name.</span>}
        </label>
        <fieldset className="lang-pick lib-moods">
          <legend className="script-label">Moods to add</legend>
          {sp.clips.map((c) => (
            <label key={c.mood} className="check">
              <input type="checkbox" checked={moods.includes(c.mood)}
                onChange={(e) => setMoods(e.target.checked ? [...moods, c.mood] : moods.filter((m) => m !== c.mood))} />
              {EMOTION_LABELS[c.mood] ?? c.mood}
            </label>
          ))}
        </fieldset>
        <p className="small muted">
          The voice is saved with its source and licence ({source.licence_name}) and always read by Indic-Mio.
          Credit the dataset where you publish audio made with it; Copy credits under Recent renders gives the line.
        </p>
        <label className="check">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span>I have read the {source.licence_name} terms and will credit {source.name} when I publish audio made with this voice.</span>
        </label>
        {error && <p className="error" role="alert">{error}</p>}
        <div className="sheet-foot">
          <span className="spacer" />
          <button type="button" className="btn ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn primary" disabled={!consent || !name.trim() || moods.length === 0 || saving}>
            {saving ? "Adding…" : "Add voice"}
          </button>
        </div>
      </form>
    </div>
  );
}
