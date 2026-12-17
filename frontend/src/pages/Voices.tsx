import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, LANG_NAMES, LANGS, type Lang, type Meta, type ModelsState, type Voice } from "../api";
import Recorder from "../components/Recorder";
import SampleEditor from "../components/SampleEditor";
import VoiceOrigin, { type Origin } from "../components/VoiceOrigin";
import SoundPanel from "../components/SoundPanel";
import { EMOTION_LABELS, EMOTION_ORDER, emotionColor } from "../emotions";

type Gender = "female" | "male" | "other";

const GENDER_LABELS: Record<Gender, string> = { female: "Female", male: "Male", other: "Other" };

// Voices have no gender field: the description starts with it, as in "Male, Bangla (Bangladesh)".
function voiceGender(v: Voice): Gender {
  const d = (v.description ?? "").toLowerCase();
  if (/\bfemale\b/.test(d)) return "female";
  if (/\bmale\b/.test(d)) return "male";
  return "other";
}

interface Props {
  meta: Meta;
  voices: Voice[];
  models: ModelsState;
  refresh: () => Promise<void>;
}

export default function Voices({ meta, voices, models, refresh }: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(voices[0]?.id ?? null);
  const [name, setName] = useState("");
  const [consent, setConsent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recording, setRecording] = useState<{ lang: Lang; emotion: string } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [details, setDetails] = useState<({ name: string; description: string; engine: string } & Origin) | null>(null);
  const [origin, setOrigin] = useState<Origin>({ source: "", license: "My own voice" });
  const [gender, setGender] = useState<Gender | "all">("all");
  const [langFilter, setLangFilter] = useState<Lang | "all">("all");
  const [commercialOnly, setCommercialOnly] = useState(false);
  const player = useRef<HTMLAudioElement | null>(null);
  const listBox = useRef<HTMLDivElement | null>(null);

  const voice = voices.find((v) => v.id === selectedId) ?? voices[0] ?? null;
  useEffect(() => { setConfirmDelete(false); setDetails(null); setEditing(null); }, [voice?.id]);

  const genderCounts = useMemo(() => {
    const counts: Record<Gender, number> = { female: 0, male: 0, other: 0 };
    for (const v of voices) counts[voiceGender(v)] += 1;
    return counts;
  }, [voices]);
  const voiceLangs = LANGS.filter((l) => voices.some((v) => v.samples.some((s) => s.lang === l)));
  const shown = voices.filter((v) =>
    (gender === "all" || voiceGender(v) === gender)
    && (langFilter === "all" || v.samples.some((s) => s.lang === langFilter))
    && (!commercialOnly || v.licence_status === "commercial"));
  const filtered = gender !== "all" || langFilter !== "all" || commercialOnly;

  function clearFilters() {
    setGender("all");
    setLangFilter("all");
    setCommercialOnly(false);
  }

  // Keep the chosen voice in view inside the scrolling list, without moving the page.
  useEffect(() => {
    const box = listBox.current;
    const item = box?.querySelector<HTMLElement>(".voice-item.active");
    if (!box || !item) return;
    if (item.offsetTop < box.scrollTop) box.scrollTop = item.offsetTop - 4;
    else if (item.offsetTop + item.offsetHeight > box.scrollTop + box.clientHeight) {
      box.scrollTop = item.offsetTop + item.offsetHeight - box.clientHeight + 4;
    }
  }, [voice?.id, shown.length]);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      const v = await api.createVoice(name, consent, origin);
      clearFilters();
      await refresh();
      setSelectedId(v.id);
      setName("");
      setConsent(false);
      setOrigin({ source: "", license: "My own voice" });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  async function removeVoice() {
    if (!voice) return;
    await api.deleteVoice(voice.id);
    setSelectedId(null);
    await refresh();
  }

  async function saveDetails(e: React.FormEvent) {
    e.preventDefault();
    if (!voice || !details) return;
    await api.updateVoice(voice.id, details);
    setDetails(null);
    await refresh();
  }

  function play(sampleId: string) {
    if (!voice) return;
    player.current?.pause();
    player.current = new Audio(api.sampleUrl(voice.id, sampleId));
    player.current.play();
  }

  const cloningModels = models.installed.filter((m) => m.status === "ready" && m.caps?.cloning);
  const pinnedModel = voice?.engine ? models.installed.find((m) => m.id === voice.engine && m.status === "ready") : undefined;

  // Which languages actually use recorded samples, given the engines chosen on the Models page.
  const engineNote = LANGS.map((lang) => {
    const id = models.defaults[lang];
    const m = models.installed.find((x) => x.id === id && x.status === "ready");
    return { lang, model: m, clones: !!m?.caps?.cloning };
  });

  return (
    <div className="voices">
      <aside className="voice-list" aria-label="Voices">
        <header className="page-head">
          <h1>Voices</h1>
          <p>Record short samples. The engine copies your voice, and the mood of each sample.</p>
        </header>
        {voices.length > 0 && (
          <div className="voice-filters">
            <div className="scope" role="group" aria-label="Show voices">
              <button type="button" aria-pressed={gender === "all"} className={gender === "all" ? "on" : ""}
                onClick={() => setGender("all")}>
                All <span className="count">{voices.length}</span>
              </button>
              {(["female", "male", "other"] as Gender[])
                .filter((g) => genderCounts[g] > 0 || gender === g)
                .map((g) => (
                  <button key={g} type="button" aria-pressed={gender === g} className={gender === g ? "on" : ""}
                    title={g === "other" ? "Voices whose description does not say Male or Female" : undefined}
                    onClick={() => setGender(g)}>
                    {GENDER_LABELS[g]} <span className="count">{genderCounts[g]}</span>
                  </button>
                ))}
            </div>
            <div className="voice-filters-row">
              {voiceLangs.length > 1 && (
                <label className="voice-filter-lang">
                  <span className="sr-only">Language</span>
                  <select value={langFilter} onChange={(e) => setLangFilter(e.target.value as Lang | "all")}>
                    <option value="all">All languages</option>
                    {voiceLangs.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
                  </select>
                </label>
              )}
              <label className="check">
                <input type="checkbox" checked={commercialOnly} onChange={(e) => setCommercialOnly(e.target.checked)} />
                <span>Commercial use OK</span>
              </label>
            </div>
            {filtered && (
              <p className="voice-filters-count muted">
                {shown.length} of {voices.length} voices
                <button type="button" className="btn ghost small" onClick={clearFilters}>Show all</button>
              </p>
            )}
          </div>
        )}
        <div className="voice-scroll" ref={listBox}>
        {filtered && shown.length === 0 && (
          <p className="voice-none muted">No voice matches these filters.</p>
        )}
        <ul>
          {shown.map((v) => (
            <li key={v.id}>
              <button className={voice?.id === v.id ? "voice-item active" : "voice-item"} onClick={() => setSelectedId(v.id)}>
                <span className="voice-item-name">
                  {v.name}
                  {v.description && <span className="voice-item-desc">{v.description}</span>}
                  {v.licence_status && v.licence_status !== "commercial" && (
                    <span className={`flag lic-${v.licence_status} voice-item-flag`}>{v.licence_label}</span>
                  )}
                </span>
                <span className="muted">{v.samples.length} {v.samples.length === 1 ? "sample" : "samples"}</span>
              </button>
            </li>
          ))}
        </ul>
        </div>
        <form className="new-voice" onSubmit={create}>
          <h2>New voice</h2>
          <label className="field">
            <span>Name</span>
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="My voice" maxLength={60} required />
          </label>
          <VoiceOrigin idPrefix="new" value={origin} onChange={setOrigin} />
          <label className="check">
            <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            <span>This is my voice, or I have the speaker's permission to clone it.</span>
          </label>
          <button className="btn primary" disabled={!name.trim() || !consent}>Create voice</button>
          {error && <p className="error">{error}</p>}
          <p className="muted small-text">Have a recording already? <a href="#create">Make a voice from it</a>.</p>
        </form>
        <ImportVoice onImported={async (v) => { clearFilters(); await refresh(); setSelectedId(v.id); }} />
      </aside>

      <section className="voice-detail" aria-label="Samples">
        {!voice ? (
          <div className="empty">
            <h2>No voices yet</h2>
            <p>Create a voice on the left, then record a neutral sample in each language you write in.</p>
          </div>
        ) : (
          <>
            <header className="voice-head">
              {details ? (
                <form className="details-form" onSubmit={saveDetails}>
                  <label className="field">
                    <span>Name</span>
                    <input value={details.name} maxLength={60} required
                      onChange={(e) => setDetails({ ...details, name: e.target.value })} />
                  </label>
                  <label className="field">
                    <span>Description</span>
                    <input value={details.description} maxLength={120} placeholder="For example: Male, Bangla, calm"
                      onChange={(e) => setDetails({ ...details, description: e.target.value })} />
                  </label>
                  <VoiceOrigin idPrefix="edit" value={details} onChange={(o) => setDetails({ ...details, ...o })} />
                  <label className="field">
                    <span>Read by</span>
                    <select value={details.engine} onChange={(e) => setDetails({ ...details, engine: e.target.value })}>
                      <option value="">The language's model (Models page)</option>
                      {cloningModels.map((m) => <option key={m.id} value={m.id}>Always {m.name}</option>)}
                      {details.engine && !cloningModels.some((m) => m.id === details.engine) && (
                        <option value={details.engine}>Always {details.engine} (not installed)</option>
                      )}
                    </select>
                  </label>
                  <span className="voice-tools">
                    <button className="btn primary small">Save</button>
                    <button type="button" className="btn ghost small" onClick={() => setDetails(null)}>Cancel</button>
                  </span>
                </form>
              ) : (
                <div>
                  <h2>{voice.name}</h2>
                  {voice.description && <p className="muted">{voice.description}</p>}
                  {voice.license && (
                    <p className="voice-source">
                      Licence: {voice.license}{" "}
                      {voice.licence_status && <span className={`flag lic-${voice.licence_status}`}>{voice.licence_label}</span>}
                    </p>
                  )}
                  {voice.engine && (
                    <p className="voice-source">
                      Always read by {models.installed.find((m) => m.id === voice.engine)?.name ?? voice.engine}
                      {voice.library ? ", as a voice library voice." : "."}
                    </p>
                  )}
                  {voice.source && <p className="voice-source">{voice.source}</p>}
                  {!voice.license && !voice.source && (
                    <p className="voice-source">No source or licence recorded. Add them with Edit details.</p>
                  )}
                </div>
              )}
              <span className="voice-tools">
                {!details && <button className="btn ghost" onClick={() => setDetails({ name: voice.name, description: voice.description ?? "", source: voice.source ?? "", license: voice.license ?? "", engine: voice.engine ?? "" })}>Edit details</button>}
                <a className="btn ghost" href={api.exportVoiceUrl(voice.id)} download>Export</a>
              </span>
              {confirmDelete ? (
                <span className="confirm">
                  Delete this voice and all its samples?
                  <button className="btn danger" onClick={removeVoice}>Delete voice</button>
                  <button className="btn ghost" onClick={() => setConfirmDelete(false)}>Keep</button>
                </span>
              ) : (
                <button className="btn ghost" onClick={() => setConfirmDelete(true)}>Delete voice</button>
              )}
            </header>

            {voice.engine ? (
              <p className="engine-notes">
                {pinnedModel
                  ? `${pinnedModel.name} reads this voice in ${pinnedModel.languages.map((l) => LANG_NAMES[l]).join(", ")}, whatever the language of its samples. One sample per mood is enough.`
                  : `This voice is read only by ${voice.engine}, which is not installed. Install it on the Models page, or change Read by with Edit details.`}
              </p>
            ) : (
            <ul className="engine-notes">
              {engineNote.map(({ lang, model, clones }) => (
                <li key={lang}>
                  <strong>{LANG_NAMES[lang]}:</strong>{" "}
                  {!model ? "no engine installed yet." : clones
                    ? `${model.name} clones this voice. Record ${LANG_NAMES[lang]} samples: it reads only ${model.languages.map((l) => LANG_NAMES[l]).join(" and ")}.`
                    : `${model.name} has its own voice, so samples are not used.`}
                </li>
              ))}
            </ul>
            )}
            {notice && <p className="notice" role="status">{notice}</p>}

            <table className="sample-grid">
              <thead>
                <tr>
                  <th scope="col">Mood</th>
                  {LANGS.map((l) => <th key={l} scope="col">{LANG_NAMES[l]}</th>)}
                </tr>
              </thead>
              <tbody>
                {EMOTION_ORDER.map((emotion) => (
                  <tr key={emotion} className={emotion === "neutral" ? "row-key" : undefined}>
                    <th scope="row">
                      <span className="mood-dot" style={{ background: emotionColor(emotion) }} aria-hidden="true" />
                      {EMOTION_LABELS[emotion]}
                      {emotion === "neutral" && <span className="muted"> start here</span>}
                    </th>
                    {LANGS.map((lang) => {
                      const s = voice.samples.find((x) => x.emotion === emotion && x.lang === lang);
                      return (
                        <td key={lang}>
                          {s ? (
                            <div className="cell filled">
                              <button className="link" onClick={() => play(s.id)} aria-label={`Play ${EMOTION_LABELS[emotion]} ${LANG_NAMES[lang]} sample`}>
                                Play {s.duration.toFixed(1)} s
                              </button>
                              {s.warnings.length > 0 && <span className="cell-warn" title={s.warnings.join("\n")}>check</span>}
                              <button className="link subtle" onClick={() => setEditing(s.id)}>Edit</button>
                              <button className="link subtle" onClick={() => setRecording({ lang, emotion })}>Redo</button>
                              <button className="link subtle" onClick={async () => { await api.deleteSample(voice.id, s.id); await refresh(); }}>Remove</button>
                            </div>
                          ) : (
                            <button className="cell empty-cell" onClick={() => setRecording({ lang, emotion })}>Record</button>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>

            <SoundPanel voice={voice} models={models} onSaved={refresh} />
          </>
        )}
      </section>

      {editing && voice && (
        <SampleEditor voice={voice} sampleId={editing} onClose={() => setEditing(null)} onChanged={refresh} />
      )}

      {recording && voice && (
        <Recorder
          voiceId={voice.id}
          lang={recording.lang}
          emotion={recording.emotion}
          script={meta.scripts[recording.lang]?.[recording.emotion] ?? ""}
          onClose={() => setRecording(null)}
          onSaved={async (sample) => {
            setRecording(null);
            setNotice(sample.warnings.length ? `Saved. ${sample.warnings.join(" ")}` : `Saved ${EMOTION_LABELS[sample.emotion]} sample in ${LANG_NAMES[sample.lang]}.`);
            await refresh();
          }}
        />
      )}
    </div>
  );
}

function ImportVoice({ onImported }: { onImported: (v: Voice) => Promise<void> }) {
  const [file, setFile] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const v = await api.importVoice(file, consent);
      setFile(null);
      setConsent(false);
      await onImported(v);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="import-voice" onSubmit={submit}>
      <h2>Import a voice</h2>
      <label className="field">
        <span>Voice file (.voice.zip, made with Export)</span>
        <input type="file" accept=".zip,application/zip" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className="check">
        <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
        <span>I have the speaker's permission to use this voice.</span>
      </label>
      <button className="btn" disabled={!file || !consent || busy}>{busy ? "Importing…" : "Import voice"}</button>
      {error && <p className="error">{error}</p>}
    </form>
  );
}
