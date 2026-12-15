import { forwardRef, useImperativeHandle, useMemo, useRef, type ReactNode } from "react";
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

export interface TagEditorHandle {
  insert: (snippet: string, mode: "prefix" | "suffix") => void;
  focus: () => void;
}

interface Props {
  value: string;
  onChange: (v: string) => void;
  aliases: AliasMap;
  placeholder?: string;
}

const TagEditor = forwardRef<TagEditorHandle, Props>(function TagEditor({ value, onChange, aliases, placeholder }, ref) {
  const area = useRef<HTMLTextAreaElement>(null);
  const backdrop = useRef<HTMLDivElement>(null);
  const marks = useMemo(() => highlight(value, aliases), [value, aliases]);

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
    <div className="editor">
      <div className="editor-backdrop" ref={backdrop} aria-hidden="true">
        {marks}
      </div>
      <textarea
        ref={area}
        className="editor-input"
        value={value}
        spellCheck={false}
        placeholder={placeholder}
        aria-label="Story text"
        onChange={(e) => onChange(e.target.value)}
        onScroll={(e) => {
          if (backdrop.current) backdrop.current.scrollTop = e.currentTarget.scrollTop;
        }}
      />
    </div>
  );
});

export default TagEditor;
