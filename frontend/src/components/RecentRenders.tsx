import { useEffect, useState } from "react";
import { api, type RenderRecord } from "../api";

interface Props {
  refreshKey: number;
  onUseText: (r: RenderRecord) => void;
}

function clock(seconds: number): string {
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function when(created: number): string {
  const mins = Math.round((Date.now() / 1000 - created) / 60);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const d = new Date(created * 1000);
  const today = new Date().toDateString() === d.toDateString();
  return today ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : d.toLocaleDateString();
}

/** Finished renders from the Studio and from Claude, newest first. */
export default function RecentRenders({ refreshKey, onUseText }: Props) {
  const [renders, setRenders] = useState<RenderRecord[] | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<{ id: string; text: string } | null>(null);

  async function copyCredits(id: string) {
    try {
      const { text } = await api.renderCredits(id);
      await navigator.clipboard.writeText(text);
      setCopied({ id, text: "Credits copied." });
    } catch (err) {
      setCopied({ id, text: `Could not copy credits: ${err instanceof Error ? err.message : String(err)}` });
    }
    window.setTimeout(() => setCopied((c) => (c?.id === id ? null : c)), 4000);
  }

  useEffect(() => {
    let live = true;
    const load = () => {
      if (document.hidden) return;
      api.renders().then((r) => { if (live) { setRenders(r); setError(null); } })
        .catch((e) => live && setError(String(e)));
    };
    load();
    const id = window.setInterval(load, 5000);
    return () => { live = false; window.clearInterval(id); };
  }, [refreshKey]);

  if (error) return <p className="error">{error}</p>;
  if (!renders) return <p className="muted">Loading…</p>;
  if (!renders.length) {
    return <p className="empty-note">No renders yet. Render a story, or ask Claude to make one.</p>;
  }

  return (
    <ul className="render-list">
      {renders.map((r) => (
        <li key={r.id} className="render-row">
          <div className="render-head">
            <span className="render-title">{r.title}</span>
            {r.source === "claude" && <span className="by-claude">by Claude</span>}
          </div>
          <p className="render-meta">
            {[r.voice_name ?? "no voice", clock(r.duration), `${r.sentences} ${r.sentences === 1 ? "sentence" : "sentences"}`, when(r.created)].join(", ")}
          </p>
          <audio controls preload="none" src={api.renderAudioUrl(r.id)} aria-label={`Play ${r.title}`} />
          <div className="render-actions">
            <a className="link" href={api.renderAudioUrl(r.id, true)}>Download</a>
            <button className="link" onClick={() => onUseText(r)}>Use this text</button>
            <button className="link" onClick={() => copyCredits(r.id)}
              title="Copy the voice's source and licence, and the speech model, to paste where you publish">Copy credits</button>
            {copied?.id === r.id && <span className="muted small" role="status">{copied.text}</span>}
            {confirm === r.id ? (
              <span className="confirm">
                Delete this render?
                <button className="btn danger small" onClick={async () => {
                  await api.deleteRender(r.id);
                  setConfirm(null);
                  setRenders((list) => list?.filter((x) => x.id !== r.id) ?? null);
                }}>Delete</button>
                <button className="btn ghost small" onClick={() => setConfirm(null)}>Keep</button>
              </span>
            ) : (
              <button className="link subtle" onClick={() => setConfirm(r.id)}>Delete</button>
            )}
          </div>
        </li>
      ))}
    </ul>
  );
}
