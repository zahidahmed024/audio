// Speak short text through the backend and play it. One shared player, so clips never overlap.
import { api, waitForJob, type Lang, type ModelsState, type SayRequest } from "./api";

let player: HTMLAudioElement | null = null;

export function stopPlayback() {
  player?.pause();
}

export function playUrl(url: string): Promise<void> {
  player?.pause();
  player = new Audio(url);
  return player.play();
}

/** Render a short phrase with /api/say, wait for it, and play it. Throws with the server's message on failure. */
export async function sayAndPlay(req: SayRequest): Promise<void> {
  const started = await api.say(req);
  const done = await waitForJob(started.id);
  if (done.status !== "done") throw new Error(done.error ?? "Could not make the audio.");
  await playUrl(api.jobAudioUrl(done.id));
}

/** Language of a word from its script. */
export function langOf(text: string): Lang {
  if (/[ঀ-৿]/.test(text)) return "bn";
  if (/[ऀ-ॿ]/.test(text)) return "hi";
  return "en";
}

/**
 * Engine override that makes a voice preview actually use the voice: the language's engine if it clones,
 * otherwise any ready cloning model for that language. Returns {} when nothing better is installed.
 */
export function cloningEngines(models: ModelsState, lang: Lang): Partial<Record<Lang, string>> {
  const ready = models.installed.filter((m) => m.status === "ready" && m.family !== "asr" && m.languages.includes(lang));
  const current = ready.find((m) => m.id === models.defaults[lang]);
  if (current?.caps?.cloning) return {};
  const cloning = ready.find((m) => m.caps?.cloning);
  return cloning ? { [lang]: cloning.id } : {};
}

export const PREVIEW_TEXT: Record<Lang, string> = {
  bn: "একদিন এক রাজা ছিল। সে খুব একা ছিল।",
  hi: "एक दिन एक राजा था। वह बहुत अकेला था।",
  en: "Once upon a time there was a lonely king.",
};
