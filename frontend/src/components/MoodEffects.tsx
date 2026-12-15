import { useState } from "react";
import { ApiError, LANG_NAMES, LANGS, type Lang, type ModelsState, type ProsodyOverride } from "../api";
import { EMOTION_LABELS, EMOTION_ORDER, emotionColor } from "../emotions";
import { cloningEngines, PREVIEW_TEXT, sayAndPlay } from "../speech";

interface Props {
  defaults: Record<string, ProsodyOverride>;
  overrides: Record<string, ProsodyOverride>;
  onChange: (emotion: string, value: ProsodyOverride | null) => void;
  voiceId: string | null;
  models: ModelsState;
}

const same = (a: ProsodyOverride, b: ProsodyOverride) =>
  a.speed === b.speed && a.pitch === b.pitch && a.gain_db === b.gain_db && a.whisper === b.whisper;

function signed(v: number, digits = 1) {
  return `${v > 0 ? "+" : ""}${v.toFixed(digits)}`;
}

/** The effect used for a mood when a voice has no sample for it. */
export default function MoodEffects({ defaults, overrides, onChange, voiceId, models }: Props) {
  const [lang, setLang] = useState<Lang>("bn");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const moods = EMOTION_ORDER.filter((e) => e !== "neutral" && defaults[e]);

  async function tryMood(emotion: string, effect: ProsodyOverride) {
    setBusy(emotion);
    setError(null);
    try {
      await sayAndPlay({
        text: PREVIEW_TEXT[lang], lang, emotion, voice_id: voiceId, mood_effect: effect, force_effect: true,
        engines: voiceId ? cloningEngines(models, lang) : {},
      });
    } catch (e) {
      setError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  return (
    <section aria-labelledby="h-moods" className="settings-section">
      <h2 id="h-moods">Mood effects</h2>
      <p className="muted">
        Used when a voice has no sample for that mood. Loudness also applies when it has one.
      </p>
      <label className="field inline-field">
        <span>Try in</span>
        <select value={lang} onChange={(e) => setLang(e.target.value as Lang)}>
          {LANGS.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
        </select>
      </label>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="mood-table" role="table" aria-label="Mood effects">
        <div className="mood-row mood-row-head" role="row">
          <span role="columnheader">Mood</span>
          <span role="columnheader">Speed</span>
          <span role="columnheader">Pitch</span>
          <span role="columnheader">Loudness</span>
          <span role="columnheader">Breathy</span>
          <span role="columnheader"><span className="sr-only">Actions</span></span>
        </div>
        {moods.map((e) => {
          const base = defaults[e];
          const value = overrides[e] ?? base;
          const set = (patch: Partial<ProsodyOverride>) => {
            const next = { ...value, ...patch };
            onChange(e, same(next, base) ? null : next);
          };
          return (
            <div key={e} className="mood-row" role="row">
              <span role="cell" className="mood-name">
                <span className="mood-dot" style={{ background: emotionColor(e) }} aria-hidden="true" />
                {EMOTION_LABELS[e] ?? e}
              </span>
              <label role="cell" className="mood-slider">
                <input type="range" min={0.7} max={1.3} step={0.01} value={value.speed}
                  aria-label={`${EMOTION_LABELS[e]} speed`} onChange={(ev) => set({ speed: Number(ev.target.value) })} />
                <output>{value.speed.toFixed(2)}×</output>
              </label>
              <label role="cell" className="mood-slider">
                <input type="range" min={-4} max={4} step={0.5} value={value.pitch}
                  aria-label={`${EMOTION_LABELS[e]} pitch in semitones`} onChange={(ev) => set({ pitch: Number(ev.target.value) })} />
                <output>{signed(value.pitch)} st</output>
              </label>
              <label role="cell" className="mood-slider">
                <input type="range" min={-10} max={6} step={0.5} value={value.gain_db}
                  aria-label={`${EMOTION_LABELS[e]} loudness in dB`} onChange={(ev) => set({ gain_db: Number(ev.target.value) })} />
                <output>{signed(value.gain_db)} dB</output>
              </label>
              <label role="cell" className="mood-check">
                <input type="checkbox" checked={value.whisper} aria-label={`${EMOTION_LABELS[e]} breathy whisper filter`}
                  onChange={(ev) => set({ whisper: ev.target.checked })} />
              </label>
              <span role="cell" className="mood-actions">
                <button className="link" disabled={busy !== null} onClick={() => tryMood(e, value)}>
                  {busy === e ? <span className="spinner" /> : "Try"}
                </button>
                {overrides[e] && <button className="link subtle" onClick={() => onChange(e, null)}>Reset</button>}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
