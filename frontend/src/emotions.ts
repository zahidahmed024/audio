// Emotion colours for the mood ribbon, tag highlights and badges.
// Hues are spread so neighbouring segments stay distinguishable; neutral is the paper-grey baseline.

export const EMOTION_COLORS: Record<string, string> = {
  neutral: "#B9BDCF",
  narration: "#7C86B8",
  calm: "#5FA8A0",
  happy: "#E3B43C",
  excited: "#E8853A",
  surprise: "#C98BD8",
  sad: "#4F78B8",
  fear: "#7D6A9E",
  angry: "#C9463A",
  shout: "#A3243B",
  whisper: "#9DB6C9",
};

export const EMOTION_LABELS: Record<string, string> = {
  neutral: "Neutral",
  narration: "Narration",
  calm: "Calm",
  happy: "Happy",
  excited: "Excited",
  surprise: "Surprise",
  sad: "Sad",
  fear: "Fear",
  angry: "Angry",
  shout: "Shout",
  whisper: "Whisper",
};

export const EMOTION_ORDER = [
  "neutral", "narration", "whisper", "happy", "sad", "angry", "fear", "surprise", "shout", "excited", "calm",
];

export function emotionColor(name: string): string {
  return EMOTION_COLORS[name] ?? EMOTION_COLORS.neutral;
}

/** Dark text on light emotion colours, light text on dark ones. */
export function inkOn(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return lum > 0.6 ? "#1E2456" : "#FFFFFF";
}
