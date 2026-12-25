import { useEffect, useState } from "react";
import {
  api, ApiError, LANG_NAMES, LANGS, type CatalogEntry, type InstalledModel, type Inspection, type Lang,
  type ModelsState, type SearchHit,
} from "../api";

interface Props {
  models: ModelsState;
  refresh: () => Promise<void>;
}

function langList(langs: Lang[]) {
  return langs.map((l) => LANG_NAMES[l]).join(", ");
}

/** Models that support other features and never speak. */
const HELPERS: Record<string, string> = {
  asr: "Speech-to-text. Writes transcripts for voice samples, and lets Claude check how words were said.",
  separator: "Separates a voice from background music. The voice creator uses it for “Remove background music”.",
  speaker: "Tells voices apart. The voice creator uses it for “Group by speaker”.",
};
const isHelper = (family: string | null) => !!family && family in HELPERS;

function sizeText(mb: number) {
  return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.round(mb)} MB`;
}

function whatText(family: string | null, languages: Lang[]) {
  if (family === "asr") return `Listens to ${langList(languages)}.`;
  if (isHelper(family)) return "Helper, does not speak.";
  return `Speaks ${langList(languages)}.`;
}

function capsText(m: InstalledModel): string {
  if (m.family && m.family in HELPERS) return HELPERS[m.family];
  if (!m.caps) return "";
  if (m.caps.cloning && m.caps.emotion_mode === "tags") return "Clones your voice from a sample; moods come from the model";
  if (m.caps.cloning) return "Clones your voice and its mood from samples";
  if (m.caps.emotion_mode === "description") return "Preset storyteller voices; mood from a description";
  if (m.caps.speakers.length) return `${m.caps.speakers.length} ready-made storytellers; mood is an approximate effect`;
  return "One fixed voice; mood is an approximate effect";
}

export default function Models({ models, refresh }: Props) {
  const [error, setError] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<string | null>(null);
  const downloading = models.installed.some((m) => m.status === "downloading");

  useEffect(() => {
    if (!downloading) return;
    const t = setInterval(() => refresh().catch(() => undefined), 1500);
    return () => clearInterval(t);
  }, [downloading, refresh]);

  async function setDefault(lang: Lang, id: string) {
    const s = await api.settings();
    s.default_engine = { ...s.default_engine, [lang]: id };
    await api.saveSettings(s);
    await refresh();
  }

  async function install(repo: string, languages?: Lang[], confirm = false) {
    setError(null);
    try {
      await api.installModel(repo, languages, confirm);
      await refresh();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        setError("This model needs your confirmation. Use “Add from Hugging Face” below to review and confirm it.");
      } else setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function remove(id: string) {
    setConfirmRemove(null);
    await api.removeModel(id);
    await refresh();
  }

  const ready = models.installed.filter((m) => m.status === "ready" && !isHelper(m.family));
  const engines = models.installed.filter((m) => !isHelper(m.family));
  const helpers = models.installed.filter((m) => isHelper(m.family));
  const available = models.catalog.filter((c) => !c.installed);

  return (
    <div className="models">
      <header className="page-head">
        <h1>Models</h1>
        <p>Speech engines run on this Mac. Pick one per language, and add more from Hugging Face.</p>
      </header>

      <section aria-labelledby="h-engines">
        <h2 id="h-engines">Engine for each language</h2>
        <div className="engine-pick">
          {LANGS.map((lang) => {
            const options = ready.filter((m) => m.languages.includes(lang));
            return (
              <label key={lang} className="field">
                <span>{LANG_NAMES[lang]}</span>
                <select value={models.defaults[lang] ?? ""} disabled={!options.length}
                  onChange={(e) => setDefault(lang, e.target.value)}>
                  {!options.length && <option value="">Install a model first</option>}
                  {options.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                </select>
              </label>
            );
          })}
        </div>
        {models.loaded && <p className="muted">In memory now: {models.installed.find((m) => m.id === models.loaded)?.name ?? models.loaded}</p>}
      </section>

      {error && <p className="error" role="alert">{error}</p>}

      <section aria-labelledby="h-installed">
        <h2 id="h-installed">Installed</h2>
        {!engines.length && <p className="muted">No speech engine yet. Start with a model from the list below.</p>}
        {[engines, helpers].map((group, i) => group.length > 0 && (
        <ul key={i} className="model-rows" aria-label={i ? "Helpers" : "Speech engines"}>
          {i === 1 && <li className="model-group">Helpers: they do not speak, but power listening and the voice creator.</li>}
          {group.map((m) => (
            <li key={m.id} className="model-row">
              <div className="model-main">
                <h3>{m.name}</h3>
                <p className="muted">{whatText(m.family, m.languages)} From {m.repo}</p>
                <p>{capsText(m)}</p>
                <p className="license">
                  License: {m.license}
                  {m.commercial === false && <span className="flag">personal use only</span>}
                </p>
                {m.status === "downloading" && (
                  <div className="progress small" role="progressbar" aria-valuenow={Math.round(m.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                    <div style={{ width: `${Math.round(m.progress * 100)}%` }} />
                    <span>Downloading {Math.round(m.progress * 100)}% of {Math.round(m.total_mb)} MB</span>
                  </div>
                )}
                {m.status === "error" && <p className="error">{m.error}</p>}
              </div>
              <div className="model-actions">
                {m.status === "error" && <button className="btn" onClick={() => install(m.repo, m.languages, true)}>Retry</button>}
                {confirmRemove === m.id ? (
                  <>
                    <button className="btn danger" onClick={() => remove(m.id)}>Remove files</button>
                    <button className="btn ghost" onClick={() => setConfirmRemove(null)}>Keep</button>
                  </>
                ) : (
                  <button className="btn ghost" onClick={() => setConfirmRemove(m.id)}>Remove</button>
                )}
              </div>
            </li>
          ))}
        </ul>
        ))}
      </section>

      <section aria-labelledby="h-catalog">
        <h2 id="h-catalog">Recommended</h2>
        <ul className="model-rows">
          {available.map((c) => <CatalogRow key={c.id} entry={c} onInstall={() => install(c.id)} />)}
        </ul>
      </section>

      <HubSearch onInstall={install} />
      <HfAccount />
    </div>
  );
}

function CatalogRow({ entry: c, onInstall }: { entry: CatalogEntry; onInstall: () => void }) {
  return (
    <li className={`model-row${c.supported ? "" : " unsupported"}`}>
      <div className="model-main">
        <h3>{c.name}</h3>
        <p className="muted">{whatText(c.family, c.languages)} {sizeText(c.size_mb)} from {c.repo}</p>
        <p>{c.description}</p>
        <p className="license">
          License: {c.license}
          {!c.commercial && <span className="flag">personal use only</span>}
          {c.gated && <span className="flag gate">needs Hugging Face login</span>}
          {c.heavy && <span className="flag">large</span>}
        </p>
      </div>
      <div className="model-actions">
        {c.supported ? <button className="btn" onClick={onInstall}>Install</button> : <span className="muted">Not supported yet</span>}
      </div>
    </li>
  );
}

function HubSearch({ onInstall }: { onInstall: (repo: string, langs?: Lang[], confirm?: boolean) => Promise<void> }) {
  const [query, setQuery] = useState("");
  const [lang, setLang] = useState<"" | Lang>("bn");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [langs, setLangs] = useState<Lang[]>([]);
  const [confirmed, setConfirmed] = useState(false);

  async function search(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setHits(await api.searchModels(query, lang || undefined));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function inspect(repo: string) {
    setError(null);
    setInspection(null);
    setConfirmed(false);
    try {
      const r = await api.inspectModel(repo);
      setInspection(r);
      setLangs(r.languages.filter((l) => LANGS.includes(l)));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <section aria-labelledby="h-hub" className="hub">
      <h2 id="h-hub">Add from Hugging Face</h2>
      <p className="muted">Search free text-to-speech models, or paste a model name like <code>SPRINGLab/F5-Hindi-24KHz</code>.
        Supported kinds: F5-TTS checkpoints (voice cloning), Parler-TTS, and VITS models such as MMS.</p>
      <form className="hub-form" onSubmit={search}>
        <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search, e.g. bengali f5" aria-label="Search models" />
        <select value={lang} onChange={(e) => setLang(e.target.value as Lang | "")} aria-label="Language">
          <option value="">Any language</option>
          {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
        </select>
        <button className="btn" disabled={busy}>{busy ? "Searching…" : "Search"}</button>
        <button type="button" className="btn ghost" disabled={!query.includes("/")} onClick={() => inspect(query.trim())}>
          Check this name
        </button>
      </form>
      {error && <p className="error">{error}</p>}

      {inspection && (
        <div className="inspection" aria-live="polite">
          <h3>{inspection.repo}</h3>
          {inspection.supported ? (
            <>
              <p>Kind: {inspection.family === "f5" ? "F5-TTS voice cloning" : inspection.family === "mio" ? "MioTTS voice cloning with mood tags" : inspection.family === "parler" ? "Parler-TTS" : inspection.family === "kokoro" ? "Kokoro (ready-made voices)" : inspection.family === "pocket" ? "Pocket TTS" : inspection.family === "chatterbox" ? "Chatterbox voice cloning" : inspection.family === "pokka" ? "Pokka voice cloning" : inspection.family === "qwentts" ? "Qwen3-TTS voice cloning (GGUF)" : "Transformers TTS (fixed voice)"}
. {inspection.size_mb} MB. License: {inspection.license}.{inspection.gated ? " Needs Hugging Face login." : ""}</p>
              <fieldset className="lang-pick">
                <legend>Languages it speaks</legend>
                {LANGS.map((l) => (
                  <label key={l} className="check">
                    <input type="checkbox" checked={langs.includes(l)}
                      onChange={(e) => setLangs(e.target.checked ? [...langs, l] : langs.filter((x) => x !== l))} />
                    {LANG_NAMES[l]}
                  </label>
                ))}
              </fieldset>
              {inspection.needs_confirm.length > 0 && (
                <div className="warn-box">
                  {inspection.needs_confirm.map((r) => <p key={r}>{r}</p>)}
                  <label className="check">
                    <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
                    I trust this model's author and want to install it.
                  </label>
                </div>
              )}
              <button className="btn primary" disabled={!langs.length || (inspection.needs_confirm.length > 0 && !confirmed)}
                onClick={() => onInstall(inspection.catalog_id ?? inspection.repo, langs, confirmed).then(() => setInspection(null))}>
                Install {inspection.repo.split("/")[1]}
              </button>
            </>
          ) : (
            <p className="error">{inspection.reason}</p>
          )}
        </div>
      )}

      {hits && (
        <ul className="hits">
          {!hits.length && <li className="muted">No text-to-speech models found. Try other words or any language.</li>}
          {hits.map((h) => (
            <li key={h.repo}>
              <button className="link" onClick={() => inspect(h.repo)}>{h.repo}</button>
              <span className="muted">{h.downloads.toLocaleString()} downloads{h.languages.length ? `, ${langList(h.languages)}` : ""}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function HfAccount() {
  const [status, setStatus] = useState<{ logged_in: boolean; user: string | null } | null>(null);
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.hfStatus().then(setStatus).catch(() => setStatus({ logged_in: false, user: null })); }, []);

  async function login(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      setStatus(await api.hfLogin(token));
      setToken("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <section aria-labelledby="h-hf" className="hf">
      <h2 id="h-hf">Hugging Face account</h2>
      {status?.logged_in ? (
        <p>Logged in as <strong>{status.user}</strong>. For gated models such as IndicF5, also accept the terms on the model's page once.</p>
      ) : (
        <>
          <p className="muted">IndicF5 and Indic Parler-TTS are free but gated. Create a read token at
            {" "}<a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">huggingface.co/settings/tokens</a>,
            accept the terms on <a href="https://huggingface.co/ai4bharat/IndicF5" target="_blank" rel="noreferrer">the IndicF5 page</a>, then paste the token here.
            It is saved only on this Mac, in Hugging Face's usual token file.</p>
          <form className="hub-form" onSubmit={login}>
            <input type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder="hf_…" aria-label="Hugging Face token" autoComplete="off" />
            <button className="btn" disabled={!token.trim()}>Log in</button>
          </form>
        </>
      )}
      {error && <p className="error">{error}</p>}
    </section>
  );
}
