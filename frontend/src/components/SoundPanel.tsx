import { useEffect, useState } from "react";
import { api, ApiError, FLAT_SOUND, LANG_NAMES, type Lang, type ModelsState, type Voice, type VoiceSound } from "../api";
import { cloningEngines, PREVIEW_TEXT, sayAndPlay } from "../speech";

const PRESETS: { name: string; sound: VoiceSound }[] = [
  { name: "Natural", sound: FLAT_SOUND },
  { name: "Deeper", sound: { ...FLAT_SOUND, pitch: -2, bass: 3, treble: -1 } },
  { name: "Brighter", sound: { ...FLAT_SOUND, pitch: 1, mid: 2, treble: 3 } },
  { name: "Warm narrator", sound: { ...FLAT_SOUND, pitch: -1, bass: 2, mid: -1, treble: -2 } },
  { name: "Radio", sound: { ...FLAT_SOUND, bass: -8, mid: 5, treble: -6 } },
];

const SLIDERS: { key: keyof Omit<VoiceSound, "keep_character">; label: string; min: number; max: number; step: number; unit: string }[] = [
  { key: "pitch", label: "Pitch", min: -6, max: 6, step: 0.5, unit: "semitones" },
  { key: "bass", label: "Bass", min: -12, max: 12, step: 1, unit: "dB" },
  { key: "mid", label: "Middle", min: -12, max: 12, step: 1, unit: "dB" },
  { key: "treble", label: "Treble", min: -12, max: 12, step: 1, unit: "dB" },
  { key: "loudness", label: "Loudness", min: -6, max: 6, step: 0.5, unit: "dB" },
];

const same = (a: VoiceSound, b: VoiceSound) =>
  SLIDERS.every(({ key }) => a[key] === b[key]) && a.keep_character === b.keep_character;

function signed(v: number) {
  return v > 0 ? `+${v}` : String(v);
}

interface Props {
  voice: Voice;
  models: ModelsState;
  onSaved: () => Promise<void>;
}

/** Tone and equalizer for one voice. Applied after the voice is generated, in every story. */
export default function SoundPanel({ voice, models, onSaved }: Props) {
  const saved = voice.sound ?? FLAT_SOUND;
  const [sound, setSound] = useState<VoiceSound>(saved);
  const [busy, setBusy] = useState<"preview" | "save" | null>(null);
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const langs = [...new Set(voice.samples.map((s) => s.lang))];
  const [lang, setLang] = useState<Lang>(langs[0] ?? "en");

  useEffect(() => {
    setSound(voice.sound ?? FLAT_SOUND);
    setLang(voice.samples[0]?.lang ?? "en");
    setMessage(null);
  }, [voice.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const changed = !same(sound, saved);

  async function preview() {
    setBusy("preview");
    setMessage(null);
    try {
      await sayAndPlay({ text: PREVIEW_TEXT[lang], voice_id: voice.id, lang, sound, engines: cloningEngines(models, lang) });
    } catch (e) {
      setMessage({ kind: "error", text: e instanceof ApiError || e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    setBusy("save");
    try {
      await api.setVoiceSound(voice.id, sound);
      await onSaved();
      setMessage({ kind: "ok", text: "Saved. New renders use this sound." });
    } catch (e) {
      setMessage({ kind: "error", text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="sound-panel" aria-labelledby="h-sound">
      <div className="sound-head">
        <h3 id="h-sound">Sound</h3>
        <div className="presets" role="group" aria-label="Presets">
          {PRESETS.map((p) => (
            <button key={p.name} className={same(sound, p.sound) ? "preset on" : "preset"} onClick={() => setSound(p.sound)}>
              {p.name}
            </button>
          ))}
        </div>
      </div>
      <div className="sound-sliders">
        {SLIDERS.map(({ key, label, min, max, step, unit }) => (
          <label key={key} className="field sound-slider">
            <span>{label} <output>{signed(sound[key])} {unit}</output></span>
            <input type="range" min={min} max={max} step={step} value={sound[key]}
              onChange={(e) => setSound({ ...sound, [key]: Number(e.target.value) })} />
          </label>
        ))}
      </div>
      <label className="check">
        <input type="checkbox" checked={sound.keep_character}
          onChange={(e) => setSound({ ...sound, keep_character: e.target.checked })} />
        <span>Keep the speaker's character when the pitch changes. Turn off to sound like a bigger or smaller person.</span>
      </label>
      <div className="actions">
        {langs.length > 1 && (
          <select value={lang} onChange={(e) => setLang(e.target.value as Lang)} aria-label="Preview language">
            {langs.map((l) => <option key={l} value={l}>{LANG_NAMES[l]}</option>)}
          </select>
        )}
        <button className="btn" disabled={busy !== null || !voice.samples.length} onClick={preview}>
          {busy === "preview" && <span className="spinner" />} Preview
        </button>
        <button className="btn primary" disabled={busy !== null || !changed} onClick={save}>
          {busy === "save" && <span className="spinner" />} Save sound
        </button>
        {changed && <button className="btn ghost" onClick={() => setSound(saved)}>Undo changes</button>}
        {message && <span role="status" className={message.kind === "error" ? "error small" : "muted small"}>{message.text}</span>}
      </div>
    </section>
  );
}
