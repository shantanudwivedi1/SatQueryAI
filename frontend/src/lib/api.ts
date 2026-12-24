// The only place the frontend talks to the backend.
//
// API_BASE is empty by default: requests go to "/api/..." on the Vite dev server,
// which forwards them to FastAPI (see vite.config.ts). Set VITE_API_BASE (e.g. in
// frontend/.env.local) only if the backend runs somewhere else.
//
// Types mirror backend/satquery/agent/schemas.py and core/schemas.py. Only fields
// the UI uses are listed; the backend never sends model reasoning text or server paths.

export const API_BASE: string = import.meta.env.VITE_API_BASE ?? ''

// --- Types -------------------------------------------------------------------

export type Level = 'ok' | 'warning' | 'error'
export type Modality = 'optical_rgb' | 'multispectral' | 'sar' | 'unknown'
export type RequestedTask = 'auto' | 'vqa' | 'caption'

export type AnalyzeStatus =
  | 'ok'
  | 'invalid_input'
  | 'unsupported_task'
  | 'needs_clarification'
  | 'model_unavailable'
  | 'model_busy'
  | 'inference_failed'
  | 'internal_error'

export type Check = { name: string; level: Level; message: string }

export type ImageInfo = {
  filename: string
  driver: string
  width: number
  height: number
  band_count: number
  dtype: string
  crs: string | null
  pixel_size: [number, number] | null
  acquired: string | null
  modality: Modality
  modality_reason: string
  modality_overridden: boolean
}

export type ImageReport = {
  info: ImageInfo | null
  checks: Check[]
  preview_png_base64: string | null
}

export type ValidationResponse = {
  mode: string
  valid: boolean
  images: ImageReport[]
  /** Two-image checks (overlap, projection, resolution, dates); null for one image. */
  pair: { mode: string; checks: Check[]; overlap_iou: number | null } | null
}

export type Health = { status: string; service: string; version: string; time_utc: string }

export type StepRecord = {
  name: string
  required: boolean
  status: 'ok' | 'failed' | 'skipped'
  ms: number | null
  summary: Record<string, unknown>
  error: string | null
}

export type Trace = {
  request_id: string
  started_at: string
  total_ms: number | null
  query: string
  requested_task: RequestedTask
  file_count: number
  interpretation: {
    outcome: 'task' | 'unsupported' | 'clarify'
    task_type: string | null
    unsupported_reason: string | null
    source: 'rules' | 'user'
    rule: string
    matched: string | null
    topic: string | null
  } | null
  validation: { valid: boolean; modality: Modality | null; errors: string[]; warnings: string[] } | null
  routing: RouteDecision | null
  /** Every routing decision (M5.2): a change description needs the detector and a model. */
  routes: RouteDecision[]
  inference: {
    model_id: string
    model_version: string | null
    finish_reason: string | null
    reasoning_chars: number
    waited_for_model_s: number
    timings: {
      wall_s: number
      load_s: number
      prompt_eval_s: number
      generation_s: number
      prompt_tokens: number
      output_tokens: number
    }
  } | null
  steps: StepRecord[]
}

export type RouteDecision = {
  capability: string
  modality: Modality
  selected: string | null
  candidates: { id: string; accepted: boolean; reason: string }[]
}

export type TaskType =
  | 'vqa_single'
  | 'caption'
  | 'change_detect'
  | 'change_describe'
  | 'cross_modal'

/** Measured by the classical change detector (two-image requests only). */
export type ChangeEvidence = {
  before: string | null
  after: string | null
  order_from: 'dates' | 'upload order'
  changed_fraction: number
  changed_pixels: number
  valid_pixels: number
  region_count: number
  largest_regions: { pixels: number; area_m2: number | null; position: string }[]
  threshold: number
  threshold_source: string
  pixel_area_m2: number | null
  change_map_png_base64: string | null
}

/** Water or vegetation as each sensor maps it (optical + radar requests, M7.2). */
export type TopicEvidence = {
  topic: 'water' | 'vegetation'
  maps: string[]
  area_pixels: number
  /** null = that sensor's map was not needed for the question. */
  optical_pixels: number | null
  radar_pixels: number | null
  counts: {
    both: number
    optical_only: number
    sar_only: number
    sar_without_optical: number
    optical_without_sar: number
  } | null
  overlap: number | null
  experimental_radar: boolean
  legend: Record<string, string>
  map_png_base64: string
}

export type OpticalSarEvidence = {
  optical_date: string | null
  radar_date: string | null
  compared_pixels: number
  total_pixels: number
  pixel_area_m2: number | null
  topics: TopicEvidence[]
}

export type AnalyzeResponse = {
  request_id: string
  status: AnalyzeStatus
  task_type: TaskType | null
  answer: string | null
  message: string | null
  model: { id: string; version: string | null; adapted: boolean; is_mock: boolean; description: string } | null
  caveats: string[]
  evidence: ChangeEvidence | null
  optical_sar: OpticalSarEvidence | null
  trace: Trace
}

export type ImageOptions = { benchmarkMode: boolean; modality: Modality | null }

// --- Errors ------------------------------------------------------------------

/** A request that did not produce a usable reply (network down, HTTP error, bad JSON). */
export class ApiError extends Error {
  status: number | undefined
  constructor(message: string, status?: number) {
    super(message)
    this.status = status
  }
}

// Called when a protected request answers 401 (session expired or logged out elsewhere),
// so the app can send the user back to the login page. Set by the auth provider.
let onSessionExpired: (() => void) | null = null
export function setSessionExpiredHandler(handler: (() => void) | null) {
  onSessionExpired = handler
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, init)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new ApiError('Cannot reach the backend. Is it running on port 8000?')
  }
  // The Vite dev proxy answers 502/503/504 itself when FastAPI is not running.
  if (response.status >= 502 && response.status <= 504) {
    throw new ApiError(`Cannot reach the backend (HTTP ${response.status}). Is it running on port 8000?`)
  }
  if (response.status === 204) return undefined as T // e.g. logout: no body
  let body: unknown
  try {
    body = await response.json()
  } catch {
    // Cancelled while the body was still arriving: report it as a cancellation, not an error.
    if (init.signal?.aborted) throw new DOMException('Request cancelled', 'AbortError')
    throw new ApiError(`The backend answered HTTP ${response.status} with an unreadable reply.`)
  }
  if (!response.ok) {
    if (response.status === 401 && !path.startsWith('/api/auth/')) onSessionExpired?.()
    throw new ApiError(describeHttpError(response.status, body), response.status)
  }
  return body as T
}

// FastAPI returns {"detail": "..."} or {"detail": [{"msg": "...", "loc": [...]}]} for 4xx.
function describeHttpError(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown })?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    const msgs = detail
      .map((d) => (d as { msg?: string })?.msg?.replace(/^Value error, /, ''))
      .filter(Boolean)
    if (msgs.length) return `The request was rejected: ${msgs.join('; ')}`
  }
  return `The backend answered HTTP ${status}.`
}

function imageForm(file: File, options: ImageOptions): FormData {
  const form = new FormData()
  form.append('files', file)
  form.append('benchmark_mode', String(options.benchmarkMode))
  if (options.modality) form.append('modality_1', options.modality)
  return form
}

// --- Calls -------------------------------------------------------------------

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return request<Health>('/api/health', { signal })
}

// --- Authentication (M4.5) -----------------------------------------------------
// The session lives in an HttpOnly cookie set by the backend: page scripts never see
// the token, and fetch sends the cookie automatically on same-origin requests.

export type User = { id: number; name: string; email: string }

function postJson<T>(path: string, data: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export function register(name: string, email: string, password: string): Promise<User> {
  return postJson<User>('/api/auth/register', { name, email, password })
}

export function login(email: string, password: string): Promise<User> {
  return postJson<User>('/api/auth/login', { email, password })
}

export function logout(): Promise<void> {
  return request<void>('/api/auth/logout', { method: 'POST' })
}

/** The signed-in user, or null when there is no valid session. */
export async function getMe(): Promise<User | null> {
  try {
    return await request<User>('/api/auth/me', {})
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) return null
    throw err
  }
}

/** Check one image and get a viewable preview (the browser cannot render GeoTIFF itself). */
export function validateImage(file: File, options: ImageOptions, signal?: AbortSignal) {
  const form = imageForm(file, options)
  form.append('mode', 'single')
  return request<ValidationResponse>('/api/validate', { method: 'POST', body: form, signal })
}

// --- Two images (M5.3; optical + radar: M7.3) --------------------------------------------------------
// The first file is sent first; the backend orders them by acquisition date when
// both dates are known, else it keeps this order (and says so in a caveat).

/** Two dates, or one optical and one radar image. */
export type PairMode = 'bitemporal' | 'optical_sar'
export type PairOptions = {
  benchmarkMode: boolean
  /** Sensor of each image, only when the user had to set it by hand. */
  modalities: [Modality | null, Modality | null]
}

function pairForm(files: [File, File], options: PairOptions): FormData {
  const form = new FormData()
  form.append('files', files[0])
  form.append('files', files[1])
  form.append('benchmark_mode', String(options.benchmarkMode))
  options.modalities.forEach((m, i) => {
    if (m) form.append(`modality_${i + 1}`, m)
  })
  return form
}

/** Check both images and the pair (overlap, dates...) and get a preview of each. */
export function validatePair(
  mode: PairMode,
  files: [File, File],
  options: PairOptions,
  signal?: AbortSignal,
) {
  const form = pairForm(files, options)
  form.append('mode', mode)
  return request<ValidationResponse>('/api/validate', { method: 'POST', body: form, signal })
}

/** Ask about two images of the same area; the backend finds out which kind of pair it is. */
export function analyzePair(
  files: [File, File],
  query: string,
  options: PairOptions,
  signal?: AbortSignal,
) {
  const form = pairForm(files, options)
  form.append('query', query)
  form.append('task', 'auto')
  return request<AnalyzeResponse>('/api/analyze', { method: 'POST', body: form, signal })
}

export function analyzeImage(
  file: File,
  query: string,
  task: RequestedTask,
  options: ImageOptions,
  signal?: AbortSignal,
) {
  const form = imageForm(file, options)
  form.append('query', query)
  form.append('task', task)
  return request<AnalyzeResponse>('/api/analyze', { method: 'POST', body: form, signal })
}
