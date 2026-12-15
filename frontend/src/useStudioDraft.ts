// The Studio text, voice and speed, kept on the server so Claude and the browser edit one draft.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type StudioDraft } from "./api";

const SAVE_DELAY = 800;
const POLL_EVERY = 2000;

export interface DraftState {
  loaded: boolean;
  text: string;
  voiceId: string;
  speed: number;
  setText: (v: string) => void;
  setVoiceId: (v: string) => void;
  setSpeed: (v: number) => void;
  /** A newer version from Claude arrived while the user had unsaved edits. */
  incoming: StudioDraft | null;
  acceptIncoming: () => void;
  keepMine: () => void;
  /** Claude replaced the text; previous text kept for Undo. */
  replaced: { previous: string } | null;
  undoReplace: () => void;
  dismissReplace: () => void;
}

export function useStudioDraft(starter: string): DraftState {
  const [loaded, setLoaded] = useState(false);
  const [text, setTextState] = useState(() => localStorage.getItem("vs.text") ?? starter);
  const [voiceId, setVoiceState] = useState(() => localStorage.getItem("vs.voice") ?? "");
  const [speed, setSpeedState] = useState(1);
  const [incoming, setIncoming] = useState<StudioDraft | null>(null);
  const [replaced, setReplaced] = useState<{ previous: string } | null>(null);

  const version = useRef(0);
  const dirty = useRef(false);
  const saving = useRef(false);
  const saveSeq = useRef(0);
  const timer = useRef<number | undefined>(undefined);
  const latest = useRef({ text, voiceId, speed });
  latest.current = { text, voiceId, speed };

  const apply = useCallback((d: StudioDraft) => {
    version.current = d.version;
    setTextState(d.text);
    setVoiceState(d.voice_id ?? "");
    setSpeedState(d.speed || 1);
  }, []);

  const save = useCallback(async (force = false) => {
    window.clearTimeout(timer.current);
    if (saving.current) {
      timer.current = window.setTimeout(() => save(force), 200);
      return;
    }
    saving.current = true;
    saveSeq.current += 1;
    const sent = { ...latest.current };
    try {
      const d = await api.saveStudio({
        text: sent.text, voice_id: sent.voiceId || null, speed: sent.speed,
        base_version: force ? undefined : version.current,
      });
      version.current = d.version;
      const now = latest.current;
      dirty.current = now.text !== sent.text || now.voiceId !== sent.voiceId || now.speed !== sent.speed;
      if (dirty.current) timer.current = window.setTimeout(() => save(), SAVE_DELAY);
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        const current = (e.detail as { current?: StudioDraft })?.current;
        if (current) setIncoming(current);
      }
    } finally {
      saving.current = false;
    }
  }, []);

  const touch = useCallback(() => {
    dirty.current = true;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => save(), SAVE_DELAY);
  }, [save]);

  // First load: take the server draft, or move the old browser-only text to the server.
  useEffect(() => {
    api.studio().then((d) => {
      if (d.version === 0) {
        dirty.current = true;
        save(true);
      } else {
        apply(d);
      }
      setLoaded(true);
    }).catch(() => setLoaded(true));
  }, [apply, save]);

  // Watch for changes made elsewhere (Claude, another tab).
  useEffect(() => {
    if (!loaded) return;
    const tick = async () => {
      if (document.hidden || saving.current) return;
      const seq = saveSeq.current;
      let d: StudioDraft;
      try {
        d = await api.studio();
      } catch {
        return;
      }
      if (seq !== saveSeq.current || saving.current || d.version <= version.current) return;
      if (dirty.current) {
        setIncoming((cur) => (cur?.version === d.version ? cur : d));
        return;
      }
      const previous = latest.current.text;
      apply(d);
      if (d.updated_by === "claude" && d.text !== previous) setReplaced({ previous });
    };
    const id = window.setInterval(tick, POLL_EVERY);
    return () => window.clearInterval(id);
  }, [loaded, apply]);

  useEffect(() => () => window.clearTimeout(timer.current), []);

  return {
    loaded, text, voiceId, speed,
    setText: (v) => { setTextState(v); setReplaced(null); touch(); },
    setVoiceId: (v) => { setVoiceState(v); localStorage.setItem("vs.voice", v); touch(); },
    setSpeed: (v) => { setSpeedState(v); touch(); },
    incoming,
    acceptIncoming: () => {
      if (!incoming) return;
      const previous = latest.current.text;
      dirty.current = false;
      apply(incoming);
      setIncoming(null);
      setReplaced({ previous });
    },
    keepMine: () => {
      if (!incoming) return;
      version.current = incoming.version;
      setIncoming(null);
      save();
    },
    replaced,
    undoReplace: () => {
      if (!replaced) return;
      setTextState(replaced.previous);
      setReplaced(null);
      touch();
    },
    dismissReplace: () => setReplaced(null),
  };
}
