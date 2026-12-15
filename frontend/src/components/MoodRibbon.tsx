import type { SegmentPlan } from "../api";
import { EMOTION_LABELS, emotionColor } from "../emotions";

interface Props {
  segments: SegmentPlan[];
  selected: number | null;
  onSelect: (index: number) => void;
}

/** The story as a strip of blocks: colour = emotion, width = length. */
export default function MoodRibbon({ segments, selected, onSelect }: Props) {
  if (!segments.length) return <div className="ribbon ribbon-empty">Your story's moods appear here as you write.</div>;
  return (
    <div className="ribbon" role="list" aria-label="Story moods">
      {segments.map((s) => {
        if (s.kind === "pause") {
          return <span key={s.index} className="ribbon-gap" style={{ flexGrow: Math.max(1, s.pause_after * 12) }} />;
        }
        const weight = s.duration > 0 ? s.duration * 14 : Math.max(4, [...s.text].length);
        const label = `${s.index + 1}. ${EMOTION_LABELS[s.emotion] ?? s.emotion}: ${s.text}`;
        return (
          <button
            key={s.index}
            role="listitem"
            className={`ribbon-block${selected === s.index ? " selected" : ""}${s.error ? " has-error" : ""}`}
            style={{ flexGrow: weight, background: emotionColor(s.emotion) }}
            title={label}
            aria-label={label}
            onClick={() => onSelect(s.index)}
          />
        );
      })}
    </div>
  );
}
