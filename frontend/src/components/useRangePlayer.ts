import { useCallback, useEffect, useRef, useState } from "react";

/** Plays parts of one audio file and reports the playhead, for the waveform editors. */
export function useRangePlayer(url: string | null) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const stopAt = useRef<number | null>(null);
  const raf = useRef(0);
  const [playing, setPlaying] = useState(false);
  const [playhead, setPlayhead] = useState<number | null>(null);

  const stop = useCallback(() => {
    audio.current?.pause();
    cancelAnimationFrame(raf.current);
    setPlaying(false);
  }, []);

  useEffect(() => {
    stop();
    setPlayhead(null);
    if (!url) { audio.current = null; return; }
    const a = new Audio(url);
    a.preload = "auto";
    a.onended = () => stop();
    audio.current = a;
    return () => { a.pause(); a.src = ""; };
  }, [url, stop]);

  const tick = useCallback(() => {
    const a = audio.current;
    if (!a) return;
    setPlayhead(a.currentTime);
    if (stopAt.current !== null && a.currentTime >= stopAt.current) {
      a.pause();
      setPlaying(false);
      return;
    }
    raf.current = requestAnimationFrame(tick);
  }, []);

  const playRange = useCallback((start: number, end: number | null) => {
    const a = audio.current;
    if (!a) return;
    cancelAnimationFrame(raf.current);
    a.currentTime = start;
    stopAt.current = end;
    a.play().then(() => { setPlaying(true); raf.current = requestAnimationFrame(tick); }).catch(() => setPlaying(false));
  }, [tick]);

  const seek = useCallback((t: number) => {
    if (audio.current) audio.current.currentTime = t;
    setPlayhead(t);
  }, []);

  useEffect(() => () => cancelAnimationFrame(raf.current), []);

  return { playing, playhead, playRange, stop, seek };
}

/** Peaks of a short audio file, computed in the browser (voice samples are at most 15 s). */
export async function decodePeaks(url: string): Promise<{ buffer: AudioBuffer; duration: number }> {
  const data = await (await fetch(url)).arrayBuffer();
  const ctx = new AudioContext();
  try {
    const buffer = await ctx.decodeAudioData(data);
    return { buffer, duration: buffer.duration };
  } finally {
    ctx.close().catch(() => undefined);
  }
}

export function peaksFromBuffer(buffer: AudioBuffer, start: number, end: number, bins: number): [number, number][] {
  const ch = buffer.getChannelData(0);
  const sr = buffer.sampleRate;
  const a = Math.max(0, Math.floor(start * sr));
  const b = Math.min(ch.length, Math.ceil(end * sr));
  const out: [number, number][] = [];
  const n = Math.max(1, Math.min(bins, b - a));
  for (let i = 0; i < n; i++) {
    const s = a + Math.floor(((b - a) * i) / n);
    const e = a + Math.floor(((b - a) * (i + 1)) / n);
    let lo = 0, hi = 0;
    for (let k = s; k < e; k++) {
      const v = ch[k];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    out.push([lo, hi]);
  }
  return out;
}
