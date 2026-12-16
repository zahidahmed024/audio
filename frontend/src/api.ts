// Typed client for the Voice Studio backend (FastAPI, proxied at /api).

export type Lang = "bn" | "hi" | "en";

export interface SegmentPlan {
  index: number;
  kind: "speech" | "pause";
  text: string;
  lang: Lang;
  emotion: string;
  pause_after: number;
  model_id: string | null;
  model_name: string | null;
  strategy: "sample" | "tag" | "description" | "dsp" | "none";
  sample: string | null;
  warnings: string[];
  error: string | null;
  cached: boolean;
  duration: number;
  spoken: string;
  start: number;
  end: number;
}

export interface Job {
  id: string;
  kind: "render" | "preview" | "listen";
  title: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  done: number;
  total: number;
  progress: number;
  error: string | null;
  output: string | null;
  duration: number;
  created: number;
  finished: number | null;
  segments: SegmentPlan[];
  source: "studio" | "claude" | null;
}

export interface VoiceSound {
  pitch: number;
  bass: number;
  mid: number;
  treble: number;
  loudness: number;
  keep_character: boolean;
}

export const FLAT_SOUND: VoiceSound = { pitch: 0, bass: 0, mid: 0, treble: 0, loudness: 0, keep_character: true };

export interface ProsodyOverride {
  speed: number;
  pitch: number;
  gain_db: number;
  whisper: boolean;
}

export type LexLang = Lang | "any";

export interface LexEntry {
  id: string;
  word: string;
  say_as: string;
  lang: LexLang;
}

export interface RenderRecord {
  id: string;
  title: string;
  created: number;
  duration: number;
  format: string;
  file: string;
  text: string;
  voice_id: string | null;
  voice_name: string | null;
  source: "studio" | "claude";
  sentences: number;
}

export interface StudioDraft {
  text: string;
  voice_id: string | null;
  speed: number;
  version: number;
  updated_by: "user" | "claude";
  updated_at: string;
}

export interface SayRequest extends TextRequest {
  lang?: Lang | null;
  emotion?: string | null;
  sound?: VoiceSound | null;
  mood_effect?: ProsodyOverride | null;
  force_effect?: boolean;
  as_written?: boolean;
}

export interface Sample {
  id: string;
  emotion: string;
  lang: Lang;
  transcript: string;
  file: string;
  duration: number;
  rms_db: number;
  warnings: string[];
  created: string;
}

export interface Voice {
  id: string;
  name: string;
  consent: boolean;
  created: string;
  description: string | null;
  source: string | null;
  sound: VoiceSound;
  samples: Sample[];
}

export interface Meta {
  languages: { code: Lang; name: string }[];
  emotions: { name: string; aliases: string[] }[];
  prosody: Record<string, ProsodyOverride>;
  scripts: Record<Lang, Record<string, string>>;
}

export interface InstalledModel {
  id: string;
  repo: string;
  name: string;
  family: string;
  languages: Lang[];
  license: string;
  commercial: boolean | null;
  status: "downloading" | "ready" | "error";
  progress: number;
  total_mb: number;
  error: string | null;
  source: "catalog" | "custom";
  caps: { cloning: boolean; emotion_mode: string; speakers: string[] } | null;
}

export interface CatalogEntry {
  id: string;
  repo: string;
  name: string;
  family: string;
  languages: Lang[];
  license: string;
  commercial: boolean;
  size_mb: number;
  description: string;
  gated: boolean;
  heavy: boolean;
  supported: boolean;
  installed: boolean;
}

export interface ModelsState {
  installed: InstalledModel[];
  catalog: CatalogEntry[];
  defaults: Partial<Record<Lang, string>>;
  loaded: string | null;
}

export interface Inspection {
  repo: string;
  family: string | null;
  supported: boolean;
  reason: string | null;
  languages: Lang[];
  license: string;
  gated: boolean;
  size_mb: number;
  needs_confirm: string[];
  catalog_id: string | null;
}

export interface SearchHit {
  repo: string;
  downloads: number;
  likes: number;
  languages: Lang[];
  catalog_id: string | null;
}

export interface Settings {
  default_engine: Partial<Record<Lang, string>>;
  device: string;
  output_format: "wav" | "mp3";
  sentence_pause: number;
  paragraph_pause: number;
  default_emotion: string;
  nfe_step: number;
  prosody_fallback: boolean;
  prosody: Record<string, ProsodyOverride>;
  voice_cleanup: "off" | "mio" | "all";
  output_gain_db: number;
}

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : `Request failed (${status})`);
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method };
  if (body instanceof FormData) {
    init.body = body;
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  const res = await fetch(`/api${path}`, init);
  const data = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" && data && "detail" in data ? (data as { detail: unknown }).detail : data;
    throw new ApiError(res.status, Array.isArray(detail) ? "Invalid request." : detail);
  }
  return data as T;
}

export interface TextRequest {
  text: string;
  voice_id?: string | null;
  speaker?: string | null;
  speed?: number;
  engines?: Partial<Record<Lang, string>>;
}

export const api = {
  meta: () => request<Meta>("GET", "/meta"),
  health: () => request<{ ok: boolean; device: string; loaded_model: string | null }>("GET", "/health"),
  settings: () => request<Settings>("GET", "/settings"),
  saveSettings: (s: Settings) => request<Settings>("PUT", "/settings", s),

  parse: (req: TextRequest) => request<{ segments: SegmentPlan[] }>("POST", "/parse", req),
  render: (req: TextRequest & { format?: string }) => request<Job>("POST", "/render", req),
  preview: (req: TextRequest & { index: number }) => request<Job>("POST", "/preview", req),
  say: (req: SayRequest) => request<Job>("POST", "/say", req),
  job: (id: string) => request<Job>("GET", `/jobs/${id}`),
  jobs: () => request<Job[]>("GET", "/jobs"),
  cancelJob: (id: string) => request<Job>("POST", `/jobs/${id}/cancel`),
  jobAudioUrl: (id: string, download = false) => `/api/jobs/${id}/audio${download ? "?download=true" : ""}`,

  voices: () => request<Voice[]>("GET", "/voices"),
  createVoice: (name: string, consent: boolean) => request<Voice>("POST", "/voices", { name, consent }),
  deleteVoice: (id: string) => request<{ ok: boolean }>("DELETE", `/voices/${id}`),
  addSample: (voiceId: string, file: Blob, filename: string, emotion: string, lang: Lang, transcript: string) => {
    const form = new FormData();
    form.append("file", file, filename);
    form.append("emotion", emotion);
    form.append("lang", lang);
    form.append("transcript", transcript);
    return request<Sample>("POST", `/voices/${voiceId}/samples`, form);
  },
  deleteSample: (voiceId: string, sampleId: string) =>
    request<{ ok: boolean }>("DELETE", `/voices/${voiceId}/samples/${sampleId}`),
  sampleUrl: (voiceId: string, sampleId: string) => `/api/voices/${voiceId}/samples/${sampleId}/audio`,
  setVoiceSound: (voiceId: string, sound: VoiceSound) => request<Voice>("PUT", `/voices/${voiceId}/sound`, sound),

  lexicon: () => request<LexEntry[]>("GET", "/lexicon"),
  setLexicon: (word: string, say_as: string, lang: LexLang) =>
    request<LexEntry>("POST", "/lexicon", { word, say_as, lang }),
  deleteLexicon: (id: string) => request<{ ok: boolean }>("DELETE", `/lexicon/${id}`),

  renders: (limit = 30) => request<RenderRecord[]>("GET", `/renders?limit=${limit}`),
  deleteRender: (id: string) => request<{ ok: boolean }>("DELETE", `/renders/${id}`),
  renderAudioUrl: (id: string, download = false) => `/api/renders/${id}/audio${download ? "?download=true" : ""}`,

  studio: () => request<StudioDraft>("GET", "/studio"),
  saveStudio: (d: { text: string; voice_id: string | null; speed: number; base_version?: number }) =>
    request<StudioDraft>("PUT", "/studio", { ...d, by: "user" }),

  models: () => request<ModelsState>("GET", "/models"),
  searchModels: (q: string, lang?: string) =>
    request<SearchHit[]>("GET", `/models/search?q=${encodeURIComponent(q)}${lang ? `&lang=${lang}` : ""}`),
  inspectModel: (repo: string) => request<Inspection>("GET", `/models/inspect?repo=${encodeURIComponent(repo)}`),
  installModel: (repo: string, languages?: Lang[], confirm = false) =>
    request<InstalledModel>("POST", "/models/install", { repo, languages, confirm }),
  removeModel: (id: string) => request<{ ok: boolean }>("DELETE", `/models/${id}`),
  unload: () => request<{ ok: boolean }>("POST", "/models/unload"),
  hfStatus: () => request<{ logged_in: boolean; user: string | null; error?: string }>("GET", "/hf/status"),
  hfLogin: (token: string) => request<{ logged_in: boolean; user: string | null }>("POST", "/hf/login", { token }),
};

/** Poll a job until it leaves the queue. */
export async function waitForJob(id: string, onUpdate?: (job: Job) => void, signal?: AbortSignal): Promise<Job> {
  for (;;) {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const job = await api.job(id);
    onUpdate?.(job);
    if (job.status !== "queued" && job.status !== "running") return job;
    await new Promise((r) => setTimeout(r, 700));
  }
}

export const LANG_NAMES: Record<Lang, string> = { bn: "Bangla", hi: "Hindi", en: "English" };
export const LANGS: Lang[] = ["bn", "hi", "en"];
