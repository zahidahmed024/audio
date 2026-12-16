import { useCallback, useEffect, useRef, useState } from "react";

export interface Range { start: number; end: number }

export interface WaveClip {
  id: string;
  start: number;
  end: number;
  score: number;
  speaker: number | null;
}

interface Props {
  duration: number;
  /** Min/max pairs for `bins` equal parts of [start, end]. */
  loadPeaks: (start: number, end: number, bins: number) => Promise<[number, number][]>;
  /** Change it to reload the peaks (for example when the track changes). */
  peaksKey: string;
  selection: Range | null;
  onSelection: (sel: Range | null) => void;
  playhead: number | null;
  onSeek?: (t: number) => void;
  onTogglePlay?: () => void;
  clips?: WaveClip[];
  activeClipId?: string | null;
  onClipClick?: (id: string) => void;
  label: string;
  height?: number;
}

const LANE = 24;
const RULER = 18;
const HANDLE_PX = 7;
const TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];

export function scoreColor(score: number): string {
  return score >= 80 ? "#2f7d5b" : score >= 60 ? "#d4961c" : "#c23b2e";
}

export function fmtTime(t: number, fine = false): string {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  const sec = fine ? s.toFixed(2).padStart(5, "0") : Math.floor(s).toString().padStart(2, "0");
  return `${m}:${sec}`;
}

/** Zoomable waveform with a selection, a playhead and an optional lane of clips. */
export default function Waveform({
  duration, loadPeaks, peaksKey, selection, onSelection, playhead, onSeek, onTogglePlay,
  clips, activeClipId, onClipClick, label, height = 132,
}: Props) {
  const wrap = useRef<HTMLDivElement | null>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const [width, setWidth] = useState(600);
  const [view, setView] = useState<Range>({ start: 0, end: duration });
  const [peaks, setPeaks] = useState<{ view: Range; data: [number, number][] } | null>(null);
  const drag = useRef<{ mode: "new" | "start" | "end"; anchor: number; x0: number; moved: boolean } | null>(null);
  const lane = clips ? LANE : 0;
  const total = RULER + height + lane;

  useEffect(() => setView({ start: 0, end: duration }), [duration, peaksKey]);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.max(200, Math.floor(el.clientWidth))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Peaks for the visible range, fetched after the view stops changing.
  useEffect(() => {
    let live = true;
    const v = view;
    const t = setTimeout(() => {
      loadPeaks(v.start, v.end, width).then((data) => live && setPeaks({ view: v, data })).catch(() => undefined);
    }, 90);
    return () => { live = false; clearTimeout(t); };
  }, [view, width, peaksKey, loadPeaks]);

  const span = Math.max(0.05, view.end - view.start);
  const toX = useCallback((t: number) => ((t - view.start) / span) * width, [view.start, span, width]);
  const toT = useCallback((x: number) => Math.min(duration, Math.max(0, view.start + (x / width) * span)),
    [view.start, span, width, duration]);

  // Drawing.
  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = width * dpr;
    c.height = total * dpr;
    const g = c.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, total);
    g.fillStyle = "#ffffff";
    g.fillRect(0, RULER, width, height);

    // Ruler.
    const step = TICKS.find((s) => (s / span) * width >= 70) ?? 600;
    g.fillStyle = "#8c91ad";
    g.font = "11px Avenir Next, system-ui, sans-serif";
    g.textBaseline = "top";
    for (let t = Math.ceil(view.start / step) * step; t <= view.end; t += step) {
      const x = toX(t);
      g.fillRect(x, RULER - 5, 1, 5);
      g.fillText(step < 1 ? `${t.toFixed(1)} s` : fmtTime(t), x + 3, 2);
    }

    // Selection under the wave.
    if (selection) {
      const a = toX(selection.start);
      const b = toX(selection.end);
      g.fillStyle = "rgba(212, 150, 28, 0.22)";
      g.fillRect(a, RULER, b - a, height);
    }

    // Wave: scale the stored view onto the current one, so zooming stays smooth until new peaks arrive.
    const mid = RULER + height / 2;
    g.fillStyle = "#1e2456";
    g.fillRect(0, mid, width, 1);
    if (peaks && peaks.data.length) {
      const pv = peaks.view;
      const n = peaks.data.length;
      const pw = ((pv.end - pv.start) / span) * width / n;
      const x0 = toX(pv.start);
      g.fillStyle = "rgba(30, 36, 86, 0.82)";
      for (let i = 0; i < n; i++) {
        const [lo, hi] = peaks.data[i];
        const x = x0 + i * pw;
        if (x + pw < 0 || x > width) continue;
        const top = mid - Math.min(1, hi) * (height / 2 - 4);
        const bottom = mid - Math.max(-1, lo) * (height / 2 - 4);
        g.fillRect(x, top, Math.max(1, pw - (pw > 2 ? 0.5 : 0)), Math.max(1, bottom - top));
      }
    }

    // Selection edges.
    if (selection) {
      g.fillStyle = "#a8730c";
      for (const t of [selection.start, selection.end]) {
        const x = toX(t);
        g.fillRect(x - 1, RULER, 2, height);
        g.fillRect(x - 4, RULER, 8, 6);
      }
    }

    // Clip lane.
    if (clips) {
      const y = RULER + height + 3;
      g.textBaseline = "middle";
      for (const clip of clips) {
        const a = toX(clip.start);
        const b = toX(clip.end);
        if (b < 0 || a > width) continue;
        g.fillStyle = scoreColor(clip.score);
        g.globalAlpha = clip.id === activeClipId ? 1 : 0.55;
        g.fillRect(a, y, Math.max(2, b - a - 1), LANE - 6);
        g.globalAlpha = 1;
        if (clip.id === activeClipId) {
          g.strokeStyle = "#1e2456";
          g.lineWidth = 2;
          g.strokeRect(a, y, Math.max(2, b - a - 1), LANE - 6);
        }
        if (b - a > 30) {
          g.fillStyle = "#ffffff";
          g.fillText(clip.speaker ? `S${clip.speaker} · ${clip.score}` : `${clip.score}`, a + 4, y + (LANE - 6) / 2);
        }
      }
    }

    // Playhead.
    if (playhead !== null && playhead >= view.start && playhead <= view.end) {
      g.fillStyle = "#c23b2e";
      g.fillRect(toX(playhead) - 1, RULER, 2, height);
    }
  }, [width, total, height, view, span, toX, peaks, selection, clips, activeClipId, playhead]);

  // Zoom with the wheel (around the pointer); pan with Shift + wheel or a sideways swipe.
  const zoomAround = useCallback((center: number, factor: number) => {
    setView((v) => {
      const s = Math.min(duration, Math.max(0.2, (v.end - v.start) * factor));
      let start = center - (center - v.start) * (s / (v.end - v.start));
      start = Math.max(0, Math.min(duration - s, start));
      return { start, end: start + s };
    });
  }, [duration]);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = c.getBoundingClientRect();
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        const d = ((e.shiftKey ? e.deltaY : e.deltaX) / width) * span;
        setView((v) => {
          const s = v.end - v.start;
          const start = Math.max(0, Math.min(duration - s, v.start + d));
          return { start, end: start + s };
        });
      } else {
        zoomAround(toT(e.clientX - rect.left), Math.exp(e.deltaY * 0.0025));
      }
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, [width, span, duration, toT, zoomAround]);

  function onPointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (clips && y > RULER + height) {
      const t = toT(x);
      const hit = clips.find((c) => t >= c.start && t <= c.end);
      if (hit) onClipClick?.(hit.id);
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    let mode: "new" | "start" | "end" = "new";
    if (selection && Math.abs(x - toX(selection.start)) <= HANDLE_PX) mode = "start";
    else if (selection && Math.abs(x - toX(selection.end)) <= HANDLE_PX) mode = "end";
    drag.current = { mode, anchor: toT(x), x0: x, moved: false };
  }

  function onPointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const d = drag.current;
    const c = e.currentTarget;
    if (!d) {
      const near = selection && (Math.abs(x - toX(selection.start)) <= HANDLE_PX || Math.abs(x - toX(selection.end)) <= HANDLE_PX);
      c.style.cursor = near ? "ew-resize" : "crosshair";
      return;
    }
    if (Math.abs(x - d.x0) > 3) d.moved = true;
    if (!d.moved) return;
    const t = toT(x);
    if (d.mode === "new") onSelection({ start: Math.min(d.anchor, t), end: Math.max(d.anchor, t) });
    else if (selection && d.mode === "start") onSelection({ start: Math.min(t, selection.end - 0.05), end: selection.end });
    else if (selection && d.mode === "end") onSelection({ start: selection.start, end: Math.max(t, selection.start + 0.05) });
  }

  function onPointerUp(e: React.PointerEvent<HTMLCanvasElement>) {
    const d = drag.current;
    drag.current = null;
    if (d && !d.moved) {
      const rect = e.currentTarget.getBoundingClientRect();
      onSeek?.(toT(e.clientX - rect.left));
    }
  }

  function onKeyDown(e: React.KeyboardEvent) {
    const nudge = e.altKey ? 0.01 : 0.05;
    if (e.key === " ") { e.preventDefault(); onTogglePlay?.(); }
    else if (e.key === "[" && playhead !== null) {
      onSelection({ start: playhead, end: Math.max(playhead + 0.05, selection?.end ?? playhead + 5) });
    } else if (e.key === "]" && playhead !== null) {
      onSelection({ start: Math.min(playhead - 0.05, selection?.start ?? Math.max(0, playhead - 5)), end: playhead });
    } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && selection) {
      e.preventDefault();
      const d = e.key === "ArrowLeft" ? -nudge : nudge;
      if (e.shiftKey) onSelection({ start: selection.start, end: Math.max(selection.start + 0.05, selection.end + d) });
      else onSelection({ start: Math.max(0, selection.start + d), end: Math.min(duration, selection.end + d) });
    } else if (e.key === "+" || e.key === "=") zoomAround(selection ? (selection.start + selection.end) / 2 : view.start + span / 2, 0.6);
    else if (e.key === "-") zoomAround(view.start + span / 2, 1.6);
    else if (e.key === "0") setView({ start: 0, end: duration });
  }

  const zoomed = span < duration - 0.01;

  return (
    <div className="waveform" ref={wrap}>
      <canvas
        ref={canvas}
        style={{ width: "100%", height: total }}
        tabIndex={0}
        role="application"
        aria-label={`${label}. Drag to select. Space plays. Square brackets set the start and end at the playhead. Arrow keys move the selection; Shift with arrows moves its end. Plus and minus zoom, 0 shows everything.`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onKeyDown={onKeyDown}
      />
      <div className="wave-zoom">
        <button className="icon-btn small" aria-label="Zoom out" onClick={() => zoomAround(view.start + span / 2, 1.6)} disabled={!zoomed}>−</button>
        <input
          type="range" aria-label="Scroll the waveform" min={0} max={Math.max(0, duration - span)} step={0.01}
          value={view.start} disabled={!zoomed}
          onChange={(e) => { const start = Number(e.target.value); setView({ start, end: start + span }); }}
        />
        <button className="icon-btn small" aria-label="Zoom in" onClick={() => zoomAround(selection ? (selection.start + selection.end) / 2 : view.start + span / 2, 0.6)}>+</button>
        <button className="link subtle" onClick={() => setView({ start: 0, end: duration })} disabled={!zoomed}>Show all</button>
      </div>
    </div>
  );
}
