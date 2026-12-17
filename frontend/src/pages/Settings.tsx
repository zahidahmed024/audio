import { useEffect, useState } from "react";
import { api, type Meta, type ModelsState, type Settings, type Voice } from "../api";
import MoodEffects from "../components/MoodEffects";
import Pronunciations from "../components/Pronunciations";
import { EMOTION_LABELS, EMOTION_ORDER, emotionColor } from "../emotions";

interface Props {
  meta: Meta;
  models: ModelsState;
  voices: Voice[];
  refreshModels: () => Promise<void>;
}

export default function SettingsPage({ meta, models, voices, refreshModels }: Props) {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [saved, setSaved] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [device, setDevice] = useState<string>("");
  const [studioVoice, setStudioVoice] = useState<string | null>(null);

  useEffect(() => {
    api.settings().then(setSettings);
    api.health().then((h) => setDevice(h.device));
    api.studio().then((d) => setStudioVoice(d.voice_id)).catch(() => {});
  }, []);
  const voiceName = voices.find((v) => v.id === studioVoice)?.name ?? null;

  if (!settings) return <p className="loading">Loading…</p>;

  function update<K extends keyof Settings>(key: K, value: Settings[K]) {
    setSettings((s) => (s ? { ...s, [key]: value } : s));
    setSaved(false);
    setDirty(true);
  }

  async function save() {
    setSettings(await api.saveSettings(settings!));
    setSaved(true);
    setDirty(false);
    api.health().then((h) => setDevice(h.device));
  }

  return (
    <div className="settings">
      <header className="page-head">
        <h1>Settings</h1>
        <p>Rendering runs on this Mac{device ? ` (${device === "mps" ? "Apple GPU" : device.toUpperCase()})` : ""}.</p>
      </header>

      <div className="form-grid">
        <label className="field">
          <span>Voice cloning quality</span>
          <select value={settings.nfe_step} onChange={(e) => update("nfe_step", Number(e.target.value))}>
            <option value={16}>Fast: about 3 seconds of work per second of speech</option>
            <option value={32}>Best: about twice as slow</option>
          </select>
        </label>
        <label className="field">
          <span>Processor</span>
          <select value={settings.device} onChange={(e) => update("device", e.target.value)}>
            <option value="auto">Automatic (Apple GPU if available)</option>
            <option value="mps">Apple GPU</option>
            <option value="cpu">CPU only</option>
          </select>
        </label>
        <label className="field">
          <span>Download format</span>
          <select value={settings.output_format} onChange={(e) => update("output_format", e.target.value as "wav" | "mp3")}>
            <option value="mp3">MP3 (small)</option>
            <option value="wav">WAV (lossless)</option>
          </select>
        </label>
        <label className="field">
          <span>Clean and smooth voices</span>
          <select value={settings.voice_cleanup}
            onChange={(e) => update("voice_cleanup", e.target.value as "off" | "mio" | "all")}>
            <option value="mio">Indic-Mio only</option>
            <option value="all">Every engine</option>
            <option value="off">Off</option>
          </select>
          <small className="muted">Removes background noise between words and softens harsh highs and "s" sounds.</small>
        </label>
        <label className="field">
          <span>Volume</span>
          <select value={settings.output_gain_db} onChange={(e) => update("output_gain_db", Number(e.target.value))}>
            <option value={0}>Loud (0 dB)</option>
            <option value={-2}>Slightly softer (−2 dB)</option>
            <option value={-4}>Softer (−4 dB)</option>
            <option value={-6}>Quiet (−6 dB)</option>
            <option value={-8}>Quieter (−8 dB)</option>
          </select>
        </label>
        <label className="field">
          <span>Mood when no tag is set</span>
          <select value={settings.default_emotion} onChange={(e) => update("default_emotion", e.target.value)}>
            {EMOTION_ORDER.map((e) => <option key={e} value={e}>{EMOTION_LABELS[e]}</option>)}
          </select>
        </label>
        <label className="field">
          <span>Pause between sentences: {settings.sentence_pause.toFixed(2)} s</span>
          <input type="range" min={0} max={1.5} step={0.05} value={settings.sentence_pause}
            onChange={(e) => update("sentence_pause", Number(e.target.value))} />
        </label>
        <label className="field">
          <span>Pause between paragraphs: {settings.paragraph_pause.toFixed(2)} s</span>
          <input type="range" min={0} max={3} step={0.1} value={settings.paragraph_pause}
            onChange={(e) => update("paragraph_pause", Number(e.target.value))} />
        </label>
        <label className="check wide">
          <input type="checkbox" checked={settings.prosody_fallback} onChange={(e) => update("prosody_fallback", e.target.checked)} />
          <span>When there is no sample for a mood, approximate it with speed, pitch and loudness changes
            (and a breathy filter for whisper).</span>
        </label>
        <label className="check wide">
          <input type="checkbox" checked={settings.commercial_only} onChange={(e) => update("commercial_only", e.target.checked)} />
          <span>Commercial use only. Stop a render when its model is for non-commercial use, or when the voice has no
            licence that allows commercial use. Set your own voices to "My own voice" with Edit details on the Voices page.</span>
        </label>
      </div>
      <div className="actions">
        <button className="btn primary" onClick={save}>Save settings</button>
        <button className="btn ghost" onClick={() => api.unload().then(refreshModels)}>Free memory</button>
        {saved && <span role="status" className="muted">Saved.</span>}
      </div>

      <MoodEffects
        defaults={meta.prosody}
        overrides={settings.prosody}
        voiceId={voiceName ? studioVoice : null}
        models={models}
        onChange={(emotion, value) => {
          const next = { ...settings.prosody };
          if (value) next[emotion] = value;
          else delete next[emotion];
          update("prosody", next);
        }}
      />
      <div className="actions">
        <button className="btn primary" disabled={!dirty} onClick={save}>Save settings</button>
        {dirty ? <span className="muted">Unsaved changes.</span> : saved && <span role="status" className="muted">Saved.</span>}
      </div>

      <Pronunciations voiceId={voiceName ? studioVoice : null} voiceName={voiceName} />

      <section aria-labelledby="h-words" className="tag-words">
        <h2 id="h-words">Words you can use in tags</h2>
        <p className="muted">Any of these work inside <code>[ ]</code> or <code>( )</code>.</p>
        <dl>
          {meta.emotions.map((e) => (
            <div key={e.name} className="tag-word-row">
              <dt><span className="mood-dot" style={{ background: emotionColor(e.name) }} aria-hidden="true" />{EMOTION_LABELS[e.name] ?? e.name}</dt>
              <dd>{e.aliases.join(", ")}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
