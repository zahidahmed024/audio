import { useEffect, useRef, useState } from "react";
import { api, ApiError, LANG_NAMES, type Lang, type LexEntry, type TextRequest } from "../api";
import { langOf, sayAndPlay } from "../speech";

interface Props {
  word: string;
  lexicon: LexEntry[];
  request: TextRequest;       // the Studio's voice, speed and engines
  onLexiconChange: () => void;
  onClose: () => void;
}

/** Panel over a clicked word: hear it, and fix how it is said everywhere. */
export default function WordPanel({ word, lexicon, request, onLexiconChange, onClose }: Props) {
  const lang: Lang = langOf(word);
  const key = word.normalize("NFC").toLocaleLowerCase();
  const entry = lexicon.find((e) => e.word.toLocaleLowerCase() === key && e.lang === lang)
    ?? lexicon.find((e) => e.word.toLocaleLowerCase() === key && e.lang === "any");
  const [sayAs, setSayAs] = useState(entry?.say_as ?? "");
  const [busy, setBusy] = useState<"play" | "written" | "save" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const playRef = useRef<HTMLButtonElement>(null);

  useEffect(() => setSayAs(entry?.say_as ?? ""), [entry?.say_as, word]);

  async function run(kind: "play" | "written" | "save", fn: () => Promise<void>) {
    setBusy(kind);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  const say = (asWritten: boolean) => sayAndPlay({ ...request, text: word, lang, as_written: asWritten });

  return (
    <div className="word-panel-body">
      <div className="word-panel-head">
        <span className="word-panel-word" lang={lang}>{word}</span>
        <span className="muted">{LANG_NAMES[lang]}</span>
        <button className="icon-btn close" aria-label="Close" onClick={onClose}>×</button>
      </div>
      <div className="word-panel-row">
        <button ref={playRef} className="btn primary" disabled={busy !== null} onClick={() => run("play", () => say(false))}>
          {busy === "play" ? <span className="spinner" /> : <PlayIcon />} Play
        </button>
        {entry && (
          <button className="btn ghost" disabled={busy !== null} onClick={() => run("written", () => say(true))}
            title="Ignore the pronunciation fix">
            {busy === "written" ? <span className="spinner" /> : <PlayIcon />} As written
          </button>
        )}
      </div>
      <form
        className="word-panel-fix"
        onSubmit={(e) => {
          e.preventDefault();
          run("save", async () => {
            await api.setLexicon(word, sayAs, entry?.lang ?? lang);
            onLexiconChange();
            await sayAndPlay({ ...request, text: word, lang });
          });
        }}
      >
        <label className="field">
          <span>Say it as</span>
          <input value={sayAs} onChange={(e) => setSayAs(e.target.value)} lang={lang}
            placeholder={lang === "en" ? "e.g. A I" : lang === "bn" ? "যেমন: এ আই" : "जैसे: ए आई"} />
        </label>
        <div className="word-panel-row">
          <button className="btn" disabled={busy !== null || !sayAs.trim() || sayAs.trim() === entry?.say_as}>
            {busy === "save" ? <span className="spinner" /> : null} Save fix
          </button>
          {entry && (
            <button type="button" className="btn ghost" disabled={busy !== null}
              onClick={() => run("save", async () => { await api.deleteLexicon(entry.id); setSayAs(""); onLexiconChange(); })}>
              Remove fix
            </button>
          )}
        </div>
        <p className="muted small">
          {entry ? `Every story says “${entry.word}” as “${entry.say_as}”.` : "Write how it sounds. The fix applies to every story."}
        </p>
      </form>
      {error && <p className="error small" role="alert">{error}</p>}
    </div>
  );
}

function PlayIcon() {
  return (
    <svg viewBox="0 0 20 20" width="14" height="14" aria-hidden="true">
      <path d="M6 4.5v11l9-5.5z" fill="currentColor" />
    </svg>
  );
}
