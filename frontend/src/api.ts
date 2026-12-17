// Typed client for the Voice Studio backend (FastAPI, proxied at /api).

export type Lang = "bn" | "hi" | "en";

export interface Storyteller {
  name: string;
  gender: "male" | "female" | null;
}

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
  speaker?: string | null;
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
  kind: "render" | "preview" | "listen" | "analyze" | "transcribe" | "library";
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
  result?: unknown;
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
  sha256: string;
  warnings: string[];
  created: string;
  edited?: boolean;
}

export interface Voice {
  id: string;
  name: string;
  consent: boolean;
  created: string;
  description: string | null;
  source: string | null;
  license?: string | null;
  engine?: string | null;
  library?: { source: string; speaker: string; licence_checked: string; url: string | null } | null;
  licence_status?: LicenceStatus;
  licence_label?: string;
  sound: VoiceSound;
  samples: Sample[];
}

export type LicenceStatus = "commercial" | "share-alike" | "restricted" | "unconfirmed";

export interface LibrarySource {
  id: string;
  name: string;
  description: string;
  home: string;
  licence: string;
  licence_name: string;
  licence_page: string;
  credit: string;
  languages: Lang[];
  accent: string | null;
  moods: string[];
  access: "open" | "gated";
  download_note: string | null;
  enabled: boolean;
  disabled_reason: string | null;
  fetched: boolean;
  fetched_at: string | null;
  licence_checked: string | null;
  speakers: number;
  mb_read: number | null;
  budget_mb: number | null;
  job: Job | null;
}

export interface LibraryState {
  sources: LibrarySource[];
  mio_ready: boolean;
  cache_mb: number;
  cache_limit_mb: number;
}

export interface LibraryClip {
  mood: string;
  duration: number;
  transcript: string;
  quality: number;
  snr_db: number;
  notes: string[];
}

export interface LibrarySpeaker {
  id: string;
  label: string;
  dataset_speaker: string;
  lang: Lang;
  gender: "female" | "male" | null;
  gender_estimated: boolean;
  pitch_hz: number | null;
  quality: number;
  notes: string[];
  clips: LibraryClip[];
  sounds_like: { voice_id: string; name: string; similarity: number } | null;
  added_as: { id: string; name: string }[];
  suggested_name: string | null;
}

export interface RenderCredit {
  kind: "voice" | "model";
  name: string;
  licence: string | null;
  status: LicenceStatus;
  status_label: string;
  source: string | null;
  line: string;
}

export type Track = "original" | "voice";

export interface LabClip {
  id: string;
  start: number;
  end: number;
  score: number;
  reasons: string[];
  transcript: string;
  lang: Lang | null;
  confidence: number | null;
  speaker: number | null;
  saved_to: string[];
}

export interface LabSource {
  id: string;
  name: string;
  created: string;
  duration: number;
  status: "new" | "analyzing" | "ready" | "error";
  progress: number;
  error: string | null;
  options: AnalyzeOptions;
  job_id: string | null;
  has_voice_track: boolean;
  lang: Lang | null;
  speakers: { id: number; label: string; seconds: number }[];
  clips: LabClip[];
  notes: string[];
}

export interface AnalyzeOptions {
  lang: "auto" | Lang;
  remove_music: boolean;
  group_speakers: boolean;
}

export interface Selection {
  start: number;
  end: number;
  track: Track;
  clip_id?: string | null;
}

export interface TranscribeResult {
  text: string;
  lang: Lang;
  confidence: number;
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
  caps: {
    cloning: boolean;
    emotion_mode: string;
    speakers: string[];
    storytellers?: Partial<Record<Lang, Storyteller[]>>;
  } | null;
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
  commercial_only: boolean;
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
  createVoice: (name: string, consent: boolean, origin?: { source?: string; license?: string }) =>
    request<Voice>("POST", "/voices", { name, consent, ...origin }),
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
  renderCredits: (id: string) => request<{ entries: RenderCredit[]; text: string }>("GET", `/renders/${id}/credits`),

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

  // Voice editing
  updateVoice: (id: string,
    patch: { name?: string; description?: string; source?: string; license?: string; engine?: string }) =>
    request<Voice>("PATCH", `/voices/${id}`, patch),
  updateSample: (voiceId: string, sampleId: string,
    patch: { transcript?: string; emotion?: string; lang?: Lang; replace?: boolean }) =>
    request<Sample>("PATCH", `/voices/${voiceId}/samples/${sampleId}`, patch),
  trimSample: (voiceId: string, sampleId: string, start: number, end: number) =>
    request<Sample>("POST", `/voices/${voiceId}/samples/${sampleId}/trim`, { start, end }),
  cleanSample: (voiceId: string, sampleId: string) =>
    request<Sample>("POST", `/voices/${voiceId}/samples/${sampleId}/clean`),
  resetSample: (voiceId: string, sampleId: string) =>
    request<Sample>("POST", `/voices/${voiceId}/samples/${sampleId}/reset`),
  transcribeSample: (voiceId: string, sampleId: string) =>
    request<Job>("POST", `/voices/${voiceId}/samples/${sampleId}/transcribe`),
  exportVoiceUrl: (id: string) => `/api/voices/${id}/export`,
  importVoice: (file: File, consent: boolean) => {
    const form = new FormData();
    form.append("file", file, file.name);
    form.append("consent", String(consent));
    return request<Voice>("POST", "/voices/import", form);
  },

  // Voice creator
  labSources: () => request<LabSource[]>("GET", "/lab/sources"),
  labSource: (id: string) => request<LabSource>("GET", `/lab/sources/${id}`),
  labUpload: (file: Blob, filename: string, options: AnalyzeOptions) => {
    const form = new FormData();
    form.append("file", file, filename);
    form.append("lang", options.lang);
    form.append("remove_music", String(options.remove_music));
    form.append("group_speakers", String(options.group_speakers));
    return request<LabSource>("POST", "/lab/sources", form);
  },
  labAnalyze: (id: string, options: AnalyzeOptions) => request<LabSource>("POST", `/lab/sources/${id}/analyze`, options),
  labDelete: (id: string) => request<{ ok: boolean }>("DELETE", `/lab/sources/${id}`),
  labAudioUrl: (id: string, track: Track) => `/api/lab/sources/${id}/audio?track=${track}`,
  labPeaks: (id: string, track: Track, start: number, end: number, bins: number) =>
    request<{ peaks: [number, number][] }>(
      "GET", `/lab/sources/${id}/peaks?track=${track}&start=${start}&end=${end}&bins=${bins}`),
  labUpdateClip: (id: string, clipId: string, patch: { transcript?: string; lang?: Lang }) =>
    request<LabClip>("PATCH", `/lab/sources/${id}/clips/${clipId}`, patch),
  labTranscribe: (id: string, sel: Selection, lang: "auto" | Lang) =>
    request<Job>("POST", `/lab/sources/${id}/transcribe`, { ...sel, lang }),
  labTry: (id: string, sel: Selection & { transcript: string; lang: Lang; clean: boolean }) =>
    request<Job>("POST", `/lab/sources/${id}/try`, sel),
  labSave: (id: string, req: Selection & { transcript: string; lang: Lang; emotion: string; clean: boolean;
    voice_id?: string | null; new_voice?: { name: string; consent: boolean; source?: string; license?: string } | null }) =>
    request<{ voice_id: string; voice_name: string; sample: Sample }>("POST", `/lab/sources/${id}/save`, req),
  transcribeTake: (file: Blob, filename: string, lang: "auto" | Lang) => {
    const form = new FormData();
    form.append("file", file, filename);
    form.append("lang", lang);
    return request<Job>("POST", "/lab/transcribe", form);
  },
  // Voice library
  library: () => request<LibraryState>("GET", "/library"),
  libraryFetch: (source: string) => request<Job>("POST", `/library/${source}/fetch`),
  libraryRemove: (source: string) => request<{ ok: boolean }>("DELETE", `/library/${source}`),
  librarySpeakers: (source: string) =>
    request<{ fetched: boolean; fetched_at?: string; licence_checked?: string; notes: string[]; speakers: LibrarySpeaker[] }>(
      "GET", `/library/${source}/speakers`),
  libraryAudioUrl: (source: string, speaker: string, mood: string) =>
    `/api/library/${source}/${encodeURIComponent(speaker)}/${mood}/audio`,
  libraryTry: (source: string, speaker: string, lang: Lang) =>
    request<Job>("POST", `/library/${source}/${encodeURIComponent(speaker)}/try`, { lang }),
  libraryAdd: (source: string, speaker: string, req: { name: string; consent: boolean; moods: string[] }) =>
    request<Voice>("POST", `/library/${source}/${encodeURIComponent(speaker)}/add`, req),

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
