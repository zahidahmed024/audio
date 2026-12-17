import { useCallback, useEffect, useState } from "react";
import { api, type Meta, type ModelsState, type Voice } from "./api";
import Studio from "./pages/Studio";
import Voices from "./pages/Voices";
import Creator from "./pages/Creator";
import Library from "./pages/Library";
import Models from "./pages/Models";
import SettingsPage from "./pages/Settings";

type Page = "studio" | "voices" | "create" | "library" | "models" | "settings";
const PAGES: { id: Page; label: string; hint: string }[] = [
  { id: "studio", label: "Studio", hint: "Write and listen" },
  { id: "voices", label: "Voices", hint: "Record and edit voices" },
  { id: "create", label: "Voice creator", hint: "From any recording" },
  { id: "library", label: "Voice library", hint: "Free voices to add" },
  { id: "models", label: "Models", hint: "Speech engines" },
  { id: "settings", label: "Settings", hint: "Quality and output" },
];

function currentPage(): Page {
  const id = window.location.hash.replace("#", "") as Page;
  return PAGES.some((p) => p.id === id) ? id : "studio";
}

export default function App() {
  const [page, setPage] = useState<Page>(currentPage);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [voices, setVoices] = useState<Voice[]>([]);
  const [models, setModels] = useState<ModelsState | null>(null);
  const [offline, setOffline] = useState(false);

  const refreshVoices = useCallback(async () => setVoices(await api.voices()), []);
  const refreshModels = useCallback(async () => setModels(await api.models()), []);

  useEffect(() => {
    const onHash = () => setPage(currentPage());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    Promise.all([api.meta().then(setMeta), refreshVoices(), refreshModels()])
      .then(() => setOffline(false))
      .catch(() => setOffline(true));
  }, [refreshVoices, refreshModels]);

  if (offline) {
    return (
      <main className="offline">
        <h1>The studio engine is not running</h1>
        <p>Start it from the project folder, then reload this page:</p>
        <pre>./dev.sh</pre>
      </main>
    );
  }

  return (
    <div className="shell">
      <nav className="rail" aria-label="Main">
        <div className="brand" aria-hidden="true">
          <svg viewBox="0 0 32 32" width="30" height="30">
            <rect width="32" height="32" rx="8" fill="var(--ink)" />
            <path d="M8 18v-4M13 22V10M18 20v-8M23 17v-2" stroke="var(--turmeric)" strokeWidth="2.6" strokeLinecap="round" />
          </svg>
          <span>Voice Studio</span>
        </div>
        {PAGES.map((p) => (
          <a
            key={p.id}
            href={`#${p.id}`}
            className={page === p.id ? "rail-link active" : "rail-link"}
            aria-current={page === p.id ? "page" : undefined}
          >
            <span className="rail-label">{p.label}</span>
            <span className="rail-hint">{p.hint}</span>
          </a>
        ))}
      </nav>
      <main className="page">
        {!meta || !models ? (
          <p className="loading">Loading…</p>
        ) : page === "studio" ? (
          <Studio meta={meta} voices={voices} models={models} />
        ) : page === "voices" ? (
          <Voices meta={meta} voices={voices} models={models} refresh={refreshVoices} />
        ) : page === "create" ? (
          <Creator meta={meta} voices={voices} models={models} refreshVoices={refreshVoices} refreshModels={refreshModels} />
        ) : page === "library" ? (
          <Library voices={voices} refreshVoices={refreshVoices} />
        ) : page === "models" ? (
          <Models models={models} refresh={refreshModels} />
        ) : (
          <SettingsPage meta={meta} models={models} voices={voices} refreshModels={refreshModels} />
        )}
      </main>
    </div>
  );
}
