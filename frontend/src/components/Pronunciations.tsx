import { useEffect, useState } from "react";
import { api, ApiError, LANG_NAMES, type LexEntry, type LexLang } from "../api";
import { langOf, sayAndPlay } from "../speech";

const LANG_LABEL: Record<LexLang, string> = { ...LANG_NAMES, any: "Any language" };

interface Props {
  voiceId: string | null;
  voiceName: string | null;
}

/** Words the engines say wrong, and how to write them so they come out right. */
export default function Pronunciations({ voiceId, voiceName }: Props) {
  const [entries, setEntries] = useState<LexEntry[] | null>(null);
  const [word, setWord] = useState("");
  const [sayAs, setSayAs] = useState("");
  const [lang, setLang] = useState<LexLang>("any");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => api.lexicon().then(setEntries).catch((e) => setError(String(e)));
  useEffect(() => { load(); }, []);

  async function run(key: string, fn: () => Promise<unknown>) {
    setBusy(key);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  const play = (e: LexEntry, asWritten: boolean) => {
    const l = e.lang === "any" ? langOf(e.word) : e.lang;
    return sayAndPlay({ text: e.word, lang: l, voice_id: voiceId, as_written: asWritten });
  };

  return (
    <section aria-labelledby="h-pron" className="settings-section">
      <h2 id="h-pron">Pronunciation</h2>
      <p className="muted">
        When a word comes out wrong, write it the way it sounds. Every story uses the fix. You can also click a word
        in the Studio editor. {voiceName ? `Plays with the Studio voice, ${voiceName}.` : "Choose a voice in the Studio to hear fixes in that voice."}
      </p>

      <form className="pron-form" onSubmit={(e) => {
        e.preventDefault();
        run("add", async () => {
          await api.setLexicon(word, sayAs, lang);
          setWord("");
          setSayAs("");
          await load();
        });
      }}>
        <label className="field">
          <span>Word</span>
          <input value={word} onChange={(e) => setWord(e.target.value)} placeholder="AI" required />
        </label>
        <label className="field">
          <span>Say it as</span>
          <input value={sayAs} onChange={(e) => setSayAs(e.target.value)} placeholder="এ আই" required />
        </label>
        <label className="field">
          <span>Language</span>
          <select value={lang} onChange={(e) => setLang(e.target.value as LexLang)}>
            {(["any", "bn", "hi", "en"] as LexLang[]).map((l) => <option key={l} value={l}>{LANG_LABEL[l]}</option>)}
          </select>
        </label>
        <button className="btn primary" disabled={busy !== null || !word.trim() || !sayAs.trim()}>Add fix</button>
      </form>
      {error && <p className="error" role="alert">{error}</p>}

      {entries && entries.length > 0 ? (
        <table className="pron-table">
          <thead>
            <tr><th scope="col">Word</th><th scope="col">Said as</th><th scope="col">Language</th><th scope="col"><span className="sr-only">Actions</span></th></tr>
          </thead>
          <tbody>
            {entries.map((e) => (
              <tr key={e.id}>
                <td className="script">{e.word}</td>
                <td className="script">{e.say_as}</td>
                <td>{LANG_LABEL[e.lang]}</td>
                <td className="pron-actions">
                  <button className="link" disabled={busy !== null} onClick={() => run(`w${e.id}`, () => play(e, true))}>
                    {busy === `w${e.id}` ? <span className="spinner" /> : "Play as written"}
                  </button>
                  <button className="link" disabled={busy !== null} onClick={() => run(`f${e.id}`, () => play(e, false))}>
                    {busy === `f${e.id}` ? <span className="spinner" /> : "Play fixed"}
                  </button>
                  <button className="link subtle" disabled={busy !== null}
                    onClick={() => run(`d${e.id}`, async () => { await api.deleteLexicon(e.id); await load(); })}>
                    Remove
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : entries ? (
        <p className="empty-note">No fixes yet.</p>
      ) : null}
    </section>
  );
}
