import { forwardRef, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { emotionColor, inkOn } from "../emotions";

// Mirrors backend/app/script_parser.py closely enough for highlighting.
// The segment list (from the backend) is the source of truth.
const TAG_RE = /\[([^[\]\n]{0,80})\]|\s*[-–—]?\s*\(([^()\n]{0,120})\)/g;
const META_TAG = /^(\/.*|auto|bn|hi|en|bangla|bengali|hindi|english|বাংলা|हिंदी|हिन्दी|(pause|break|wait|বিরতি|থামো|विराम|रुको)\s*[=:]?\s*[\d.]*\s*(ms|s|sec|seconds?)?)$/i;
const FILLER = new Set(
  ("in a an the with voice tone mood way manner very slightly little bit more really so too and kind of sound sounding " +
    "স্বরে গলায় ভাবে করে খুব একটু সুরে आवाज़ आवाज में से सुर बहुत थोड़ा हुए स्वर").split(" "),
);

export type AliasMap = Map<string, string>;

export function buildAliasMap(emotions: { name: string; aliases: string[] }[]): AliasMap {
  const map: AliasMap = new Map();
  for (const e of emotions) for (const a of e.aliases) map.set(a.normalize("NFC").toLowerCase(), e.name);
  return map;
}

export function matchEmotion(content: string, aliases: AliasMap): string | null {
  const first = content.split(/[/,|;]+/).find((p) => p.trim());
  if (!first) return null;
  let text = first.normalize("NFC").toLowerCase().trim().replace(/^[\s\-–—:.!?।]+|[\s\-–—:.!?।]+$/g, "");
  if (!text) return null;
  if (aliases.has(text)) return aliases.get(text)!;
  let found: string | null = null;
  const multi = [...aliases.keys()].filter((a) => a.includes(" ")).sort((a, b) => b.length - a.length);
  for (const a of multi) {
    if (text.includes(a)) {
      found ??= aliases.get(a)!;
      text = text.replaceAll(a, " ");
    }
  }
  for (const token of text.split(/\s+/).filter(Boolean)) {
    if (aliases.has(token)) found ??= aliases.get(token)!;
    else if (!FILLER.has(token)) return null;
  }
  return found;
}

function highlight(text: string, aliases: AliasMap): ReactNode[] {
  const out: ReactNode[] = [];
  let pos = 0;
  let key = 0;
  for (const m of text.matchAll(TAG_RE)) {
    const start = m.index ?? 0;
    if (start > pos) out.push(text.slice(pos, start));
    const raw = m[0];
    if (m[1] !== undefined) {
      const content = m[1].trim();
      const emotion = matchEmotion(content, aliases);
      if (emotion) {
        const bg = emotionColor(emotion);
        out.push(<mark key={key++} className="tag tag-prefix" style={{ background: bg, color: inkOn(bg) }}>{raw}</mark>);
      } else if (META_TAG.test(content)) {
        out.push(<mark key={key++} className="tag tag-meta">{raw}</mark>);
      } else out.push(raw);
    } else {
      const emotion = matchEmotion(m[2] ?? "", aliases);
      if (emotion) {
        const lead = raw.match(/^\s*/)?.[0] ?? "";
        if (lead) out.push(lead);
        const color = emotionColor(emotion);
        out.push(
          <mark key={key++} className="tag tag-suffix" style={{ borderColor: color, background: `${color}33` }}>
            {raw.slice(lead.length)}
          </mark>,
        );
      } else out.push(raw);
    }
    pos = start + raw.length;
  }
  if (pos < text.length) out.push(text.slice(pos));
  out.push("\n ");
  return out;
}

/** Ranges of the text that are recognized tags, so clicking inside a tag does not offer a word. */
function tagRanges(text: string, aliases: AliasMap): [number, number][] {
  const out: [number, number][] = [];
  for (const m of text.matchAll(TAG_RE)) {
    const content = (m[1] ?? m[2] ?? "").trim();
    if (matchEmotion(content, aliases) || (m[1] !== undefined && META_TAG.test(content))) {
      out.push([m.index ?? 0, (m.index ?? 0) + m[0].length]);
    }
  }
  return out;
}

const WORD_CH = /[\p{L}\p{M}\p{N}'’-]/u;

export interface ActiveWord {
  text: string;
  start: number;
  end: number;
}

export function wordAt(text: string, from: number, to = from): ActiveWord | null {
  let s = from;
  let e = from;
  while (s > 0 && WORD_CH.test(text[s - 1])) s--;
  while (e < text.length && WORD_CH.test(text[e])) e++;
  while (s < e && /['’-]/.test(text[s])) s++;
  while (e > s && /['’-]/.test(text[e - 1])) e--;
  if (e <= s || to > e || !/[\p{L}\p{N}]/u.test(text.slice(s, e))) return null;
  return { text: text.slice(s, e), start: s, end: e };
}

export interface TagEditorHandle {
  insert: (snippet: string, mode: "prefix" | "suffix") => void;
  focus: () => void;
}

interface Props {
  value: string;
  onChange: (v: string) => void;
  aliases: AliasMap;
  placeholder?: string;
  /** Content of the panel shown over a clicked word. */
  wordPanel?: (word: ActiveWord, close: () => void) => ReactNode;
}

const PANEL_W = 300;

const TagEditor = forwardRef<TagEditorHandle, Props>(function TagEditor({ value, onChange, aliases, placeholder, wordPanel }, ref) {
  const area = useRef<HTMLTextAreaElement>(null);
  const backdrop = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const measure = useRef<HTMLDivElement>(null);
  const anchor = useRef<HTMLSpanElement>(null);
  const [word, setWord] = useState<ActiveWord | null>(null);
  const [spot, setSpot] = useState<{ x: number; y: number; below: boolean } | null>(null);
  const [scrollTick, setScrollTick] = useState(0);
  const click = useRef<{ x: number; y: number } | null>(null);
  const marks = useMemo(() => highlight(value, aliases), [value, aliases]);

  const close = () => { setWord(null); setSpot(null); };

  function pickWord(e: React.MouseEvent) {
    const el = area.current;
    if (!el || !wordPanel) return;
    click.current = { x: e.clientX, y: e.clientY };
    const found = wordAt(value, el.selectionStart, el.selectionEnd);
    const inTag = found && tagRanges(value, aliases).some(([a, b]) => found.start >= a && found.end <= b);
    if (!found || inTag) return close();
    setWord(found);
  }

  // Place the panel over the word: a hidden copy of the text, laid out exactly like the textarea, gives its box.
  useLayoutEffect(() => {
    if (!word || !measure.current || !anchor.current || !area.current || !box.current) return setSpot(null);
    measure.current.scrollTop = area.current.scrollTop;
    const a = anchor.current.getBoundingClientRect();
    const b = box.current.getBoundingClientRect();
    const c = click.current;
    click.current = null;
    // A click past the end of a line puts the caret after the last word: only open on the word itself.
    if (c && (c.x < a.left - 4 || c.x > a.right + 4 || c.y < a.top - 4 || c.y > a.bottom + 4)) {
      setWord(null);
      return setSpot(null);
    }
    const top = a.top - b.top;
    if (a.bottom < b.top || a.top > b.bottom) return setSpot(null);
    const x = Math.min(Math.max(a.left - b.left + a.width / 2, PANEL_W / 2 + 4), b.width - PANEL_W / 2 - 4);
    const below = top < 190;
    setSpot({ x, y: below ? a.bottom - b.top + 8 : top - 8, below });
  }, [word, scrollTick, value]);

  // The text changed elsewhere (Claude, undo): close the panel if its word moved.
  useEffect(() => {
    if (word && value.slice(word.start, word.end) !== word.text) close();
  }, [value]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!word) return;
    const onDown = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) close(); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") { close(); area.current?.focus(); } };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [word]);

  useImperativeHandle(ref, () => ({
    focus: () => area.current?.focus(),
    insert(snippet, mode) {
      const el = area.current;
      if (!el) return;
      const start = el.selectionStart ?? value.length;
      let end = el.selectionEnd ?? start;
      let insertAt = start;
      let piece = snippet;
      if (mode === "suffix") {
        // Put the tag after the sentence that holds the cursor, before its end punctuation.
        const after = value.slice(end);
        const stop = after.search(/[.!?।॥\n]/);
        insertAt = stop === -1 ? value.length : end + stop;
        end = insertAt;
        piece = ` ${snippet}`;
      } else {
        const before = value.slice(0, start);
        piece = (before && !/\s$/.test(before) ? " " : "") + snippet + " ";
      }
      const next = value.slice(0, insertAt) + piece + value.slice(end);
      onChange(next);
      requestAnimationFrame(() => {
        el.focus();
        const caret = insertAt + piece.length;
        el.setSelectionRange(caret, caret);
      });
    },
  }));

  return (
    <div className="editor" ref={box}>
      <div className="editor-backdrop" ref={backdrop} aria-hidden="true">
        {marks}
      </div>
      {word && (
        <div className="editor-backdrop editor-measure" ref={measure} aria-hidden="true">
          {value.slice(0, word.start)}
          <span ref={anchor}>{value.slice(word.start, word.end)}</span>
          {value.slice(word.end)}
          {"\n "}
        </div>
      )}
      <textarea
        ref={area}
        className="editor-input"
        value={value}
        spellCheck={false}
        placeholder={placeholder}
        aria-label="Story text"
        aria-describedby={wordPanel ? "editor-word-hint" : undefined}
        onChange={(e) => { onChange(e.target.value); close(); }}
        onMouseUp={pickWord}
        onKeyDown={(e) => { if (word && !["Shift", "Tab"].includes(e.key)) close(); }}
        onScroll={(e) => {
          if (backdrop.current) backdrop.current.scrollTop = e.currentTarget.scrollTop;
          if (word) setScrollTick((n) => n + 1);
        }}
      />
      {wordPanel && <span id="editor-word-hint" hidden>Click a word to hear it or fix how it is said.</span>}
      {word && spot && wordPanel && (
        <div
          className={`word-panel${spot.below ? " below" : ""}`}
          style={{ left: spot.x, top: spot.y, width: PANEL_W }}
          role="dialog"
          aria-label={`Word ${word.text}`}
          onKeyDown={(e) => { if (e.key === "Escape") { close(); area.current?.focus(); } }}
        >
          {wordPanel(word, () => { close(); area.current?.focus(); })}
        </div>
      )}
    </div>
  );
});

export default TagEditor;
