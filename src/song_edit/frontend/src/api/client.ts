import type {
  AudioStem,
  F0Track,
  Issue,
  MelSpec,
  MidiNote,
  MusicProfileSummary,
  NoteBlock,
  Sentence,
  SongData,
  SongSection,
  StemMidiData,
} from './types'

const jsonHeaders = { 'Content-Type': 'application/json' }

export type AppErrorKind = 'gpu_busy' | 'task' | 'network' | 'upload'

export type AppErrorInfo = {
  kind: AppErrorKind
  message: string
  gpuIndex?: number
  freeMib?: number | null
  holder?: string
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public info?: AppErrorInfo,
  ) {
    super(message)
  }
}

export function fromBackendError(
  raw: unknown,
  fallback = '',
  status?: number,
): AppErrorInfo {
  if (raw && typeof raw === 'object') {
    const rec = raw as Record<string, unknown>
    const code = String(rec.code || '')
    const message = String(rec.message || fallback || '任务失败')
    const kind: AppErrorKind =
      code === 'gpu_busy'
        ? 'gpu_busy'
        : code === 'upload_busy' || code === 'upload'
          ? 'upload'
          : code === 'network'
            ? 'network'
            : status === 429
              ? 'gpu_busy'
              : 'task'
    return {
      kind,
      message,
      gpuIndex: typeof rec.gpu_index === 'number' ? rec.gpu_index : undefined,
      freeMib:
        typeof rec.free_mib === 'number' || rec.free_mib === null
          ? (rec.free_mib as number | null)
          : undefined,
      holder: typeof rec.holder === 'string' ? rec.holder : undefined,
    }
  }
  if (typeof raw === 'string' && raw) {
    return { kind: status === 429 ? 'gpu_busy' : 'task', message: raw }
  }
  return {
    kind: status === 429 ? 'gpu_busy' : status === 0 ? 'network' : 'task',
    message: fallback || '任务失败',
  }
}

export function toAppError(e: unknown, fallbackKind: AppErrorKind = 'task'): AppErrorInfo {
  if (e instanceof ApiError && e.info) return e.info
  if (e instanceof ApiError) {
    if (e.status === 429) return { kind: 'gpu_busy', message: e.message }
    if (e.status === 0) return { kind: 'network', message: e.message }
    return { kind: fallbackKind, message: e.message }
  }
  const message = e instanceof Error ? e.message : String(e)
  if (message.includes('服务已重启') || message.includes('Failed to fetch')) {
    return { kind: 'network', message }
  }
  return { kind: fallbackKind, message: message || '内部错误' }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const { message, info } = await readError(res)
    throw new ApiError(res.status, message, info)
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

async function readError(res: Response): Promise<{ message: string; info: AppErrorInfo }> {
  const text = await res.text()
  try {
    const parsed = JSON.parse(text) as { detail?: unknown }
    const info = fromBackendError(parsed.detail, text || res.statusText, res.status)
    return { message: info.message, info }
  } catch {
    const info: AppErrorInfo = {
      kind: res.status === 429 ? 'gpu_busy' : 'task',
      message: text || res.statusText,
    }
    return { message: info.message, info }
  }
}

export interface Job {
  id: string
  song_id: string
  kind: string
  status: 'running' | 'done' | 'error' | 'cancelled'
  stage: string
  progress: number
  message: string
  error?: Record<string, unknown> | null
  waiting?: boolean
  queued?: number
  repair_run_id?: string
  metrics_run_id?: string
  cache_hit?: boolean
}

export interface RepairRunSummary {
  run_id: string
  status: string
  started_at: string
  finished_at?: string | null
  duration_ms?: number | null
  selection_hash: string
  issue_ids: string[]
  type_counts: Record<string, number>
  operation?: string
  summary?: string
  regions?: Array<[number, number]>
}

export interface ChatUiAction {
  type: 'select'
  start: number
  end: number
}

export interface ChatPlanStep {
  action: string
  interval?: [number, number] | null
  label?: string
  from_recipe?: string
  [key: string]: unknown
}

export interface ChatStreamEvent {
  type: 'status' | 'tool' | 'tool_done' | 'plan' | 'done' | 'error' | string
  text?: string
  name?: string
  ok?: boolean
  plan?: Record<string, unknown>
  message?: string
  [key: string]: unknown
}

export interface ChatResponse {
  say: string
  plan?: (Record<string, unknown> & {
    steps?: ChatPlanStep[]
    warnings?: string[]
  }) | null
  job_id?: string | null
  ui_action?: ChatUiAction | null
  events?: ChatStreamEvent[]
}

export interface RepairArtifact {
  path: string
  kind: string
  size_bytes: number
  sample_rate?: number | null
  frames?: number | null
  duration?: number | null
}

export interface RepairRunManifest {
  schema_version: number
  run_id: string
  song_id: string
  job_id: string
  status: string
  selection_hash: string
  selection: {
    mode: string
    issue_ids: string[]
    type_counts: Record<string, number>
  }
  timeline: {
    warps: Array<{ source: number[]; result: number[] }>
    regions: Array<[number, number]>
  }
  stages: Array<{
    name: string
    status: string
    changed: boolean
    regions: Array<[number, number]>
    artifacts: string[]
    reason?: string | null
  }>
  artifacts: RepairArtifact[]
}

export interface UploadProgress {
  loaded: number
  total: number
  speedBps: number
}

export function formatSpeed(bps: number): string {
  if (!Number.isFinite(bps) || bps <= 0) return ''
  if (bps < 1024) return `${Math.round(bps)} B/s`
  if (bps < 1024 * 1024) return `${(bps / 1024).toFixed(1)} KB/s`
  return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`
}

export interface SongMeta {
  bpm?: number | null
  timeSignature?: string
}

export interface SongListItem {
  id: string
  name: string
  duration?: number | null
  analyzed: boolean
  issue_count: number
  pipeline: string
  updated_at: string
}

function songUrl(songId: string, extra = '') {
  return `/api/songs/${encodeURIComponent(songId)}${extra}`
}

export function listSongs() {
  return request<SongListItem[]>('/api/songs')
}

export function deleteSong(songId: string) {
  return request<void>(songUrl(songId), { method: 'DELETE' })
}

export function uploadSong(
  file: File,
  meta: SongMeta = {},
  onProgress?: (p: UploadProgress) => void,
): Promise<string> {
  const sendOnce = () =>
    new Promise<string>((resolve, reject) => {
      const body = new FormData()
      body.append('file', file)
      if (meta.bpm != null && Number.isFinite(meta.bpm)) body.append('bpm', String(meta.bpm))
      if (meta.timeSignature) body.append('time_signature', meta.timeSignature)
      const xhr = new XMLHttpRequest()
      let lastT = Date.now()
      let lastLoaded = 0
      xhr.upload.onprogress = (ev) => {
        if (!onProgress || !ev.lengthComputable) return
        const now = Date.now()
        const dt = Math.max(30, now - lastT)
        const speedBps = ((ev.loaded - lastLoaded) * 1000) / dt
        lastT = now
        lastLoaded = ev.loaded
        onProgress({ loaded: ev.loaded, total: ev.total, speedBps })
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const data = JSON.parse(xhr.responseText) as { song_id: string }
            resolve(data.song_id)
          } catch {
            reject(new ApiError(xhr.status, '上传响应无法解析'))
          }
          return
        }
        let info: AppErrorInfo = {
          kind: xhr.status === 429 ? 'gpu_busy' : 'upload',
          message: xhr.responseText || xhr.statusText,
        }
        try {
          const parsed = JSON.parse(xhr.responseText) as { detail?: unknown }
          info = fromBackendError(parsed.detail, info.message, xhr.status)
          if (info.kind === 'task') info = { ...info, kind: 'upload' }
        } catch {
          /* keep raw */
        }
        reject(new ApiError(xhr.status, info.message, info))
      }
      xhr.onerror = () =>
        reject(new ApiError(0, '上传失败', { kind: 'network', message: '上传失败' }))
      xhr.open('POST', '/api/songs')
      xhr.send(body)
    })
  return sendOnce()
}

export async function createDemoSong(meta: SongMeta = {}): Promise<string> {
  const body = new FormData()
  if (meta.bpm != null && Number.isFinite(meta.bpm)) body.append('bpm', String(meta.bpm))
  if (meta.timeSignature) body.append('time_signature', meta.timeSignature)
  const data = await request<{ song_id: string }>('/api/songs/demo', { method: 'POST', body })
  return data.song_id
}

export async function startProcess(songId: string): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/process'), { method: 'POST' })
  return data.job_id
}

export async function startAnalyze(
  songId: string,
  detect: 'algorithm' | 'model' = 'algorithm',
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/analyze'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ detect }),
  })
  return data.job_id
}

export async function startFix(songId: string, issueIds: string[]): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/fix'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ issue_ids: issueIds }),
  })
  return data.job_id
}

export async function startUnfix(songId: string, issueIds: string[]): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/unfix'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ issue_ids: issueIds }),
  })
  return data.job_id
}

export type TechniqueKind =
  | 'vibrato'
  | 'glissando'
  | 'pitch_stabilize'
  | 'onset'
  | 'breath'
  | 'sibilance'

export interface TechniqueRequest {
  start: number
  end: number
  technique: TechniqueKind
  mode?: string
  strength?: number
  rate_hz?: number
  semitones?: number
}

export async function startTechnique(
  songId: string,
  body: TechniqueRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/technique'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(body),
    signal,
  })
  return data.job_id
}

export interface StretchRequest {
  start: number
  end: number
  delta_beats?: number
  delta_sec?: number
  bpm?: number
  sync_accompaniment?: boolean
  protect_consonant?: boolean
  word_text?: string
}

export async function startStretch(
  songId: string,
  body: StretchRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/stretch'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(body),
    signal,
  })
  return data.job_id
}

export type MelodyMode = 'transpose' | 'invert' | 'retrograde' | 'notes'
export type MelodyBackend = 'hifigan' | 'soulx'

export interface MelodyRequest {
  start: number
  end: number
  mode: MelodyMode
  transpose?: number
  notes?: number[]
  backend?: MelodyBackend
}

export async function startMelody(
  songId: string,
  body: MelodyRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/melody'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(body),
    signal,
  })
  return data.job_id
}

export interface WordTimingPatch {
  sentence_index: number
  word_index: number
  start: number
  end: number
}

export async function patchWordTimings(
  songId: string,
  variant: 'orig' | 'fixed',
  updates: WordTimingPatch[],
): Promise<Sentence[]> {
  return request<Sentence[]>(songUrl(songId, '/segments'), {
    method: 'PATCH',
    headers: jsonHeaders,
    body: JSON.stringify({ variant, updates }),
  })
}

export function getJob(jobId: string, signal?: AbortSignal) {
  return request<Job>(`/api/jobs/${jobId}`, { signal })
}

export function cancelJob(jobId: string) {
  return request<Job>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
}

export function fetchRepairRuns(songId: string) {
  return request<{
    current: {
      run_id: string
      selection_hash: string
      issue_ids: string[]
      operation?: string
      regions?: Array<[number, number]>
    } | null
    runs: RepairRunSummary[]
  }>(songUrl(songId, '/repair-runs'))
}

export function fetchRepairRun(songId: string, runId: string) {
  return request<RepairRunManifest>(
    songUrl(songId, `/repair-runs/${encodeURIComponent(runId)}`),
  )
}

export function activateRepairRun(songId: string, runId: string) {
  return request<{ repair_run_id: string; status: string }>(
    songUrl(songId, `/repair-runs/${encodeURIComponent(runId)}/activate`),
    { method: 'POST' },
  )
}

export function resetToOriginal(songId: string) {
  return request<{ repair_run_id: null; status: string }>(
    songUrl(songId, '/repair-runs/reset'),
    { method: 'POST' },
  )
}

export function deleteRepairRun(songId: string, runId: string) {
  return request<{ deleted_run_id: string; repair_run_id: string | null; status: string }>(
    songUrl(songId, `/repair-runs/${encodeURIComponent(runId)}`),
    { method: 'DELETE' },
  )
}

export function repairArtifactUrl(songId: string, runId: string, artifact: string) {
  const path = artifact
    .split('/')
    .map((part) => encodeURIComponent(part))
    .join('/')
  return songUrl(songId, `/repair-runs/${encodeURIComponent(runId)}/artifacts/${path}`)
}

export async function pollJob(
  jobId: string,
  onTick?: (job: Job) => void,
  intervalMs = 400,
  timeoutMs = 10 * 60 * 1000,
  signal?: AbortSignal,
): Promise<Job> {
  const start = Date.now()
  for (;;) {
    if (signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError')
    }
    let job: Job
    try {
      job = await getJob(jobId, signal)
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) {
        throw new ApiError(404, '服务已重启，请重新打开歌曲确认状态', {
          kind: 'network',
          message: '服务已重启，请重新打开歌曲确认状态',
        })
      }
      throw e
    }
    onTick?.(job)
    if (job.status === 'done' || job.status === 'cancelled') return job
    if (job.status === 'error') {
      const info = fromBackendError(job.error, job.message || '任务失败')
      throw new ApiError(500, info.message, info)
    }
    if (Date.now() - start > timeoutMs) {
      throw new ApiError(0, '处理超时，请重试', { kind: 'task', message: '处理超时，请重试' })
    }
    await new Promise<void>((resolve, reject) => {
      const onAbort = () => {
        clearTimeout(timerId)
        reject(new DOMException('Aborted', 'AbortError'))
      }
      const timerId = setTimeout(() => {
        signal?.removeEventListener('abort', onAbort)
        resolve()
      }, intervalMs)
      signal?.addEventListener('abort', onAbort, { once: true })
    })
  }
}

function toF0(raw: { hopSec: number; hz: number[] }): F0Track {
  return { hopSec: raw.hopSec, hz: Float32Array.from(raw.hz) }
}

function decodeMel(raw: {
  hopSec: number
  nMels: number
  cols: number
  fminHz?: number
  fmaxHz?: number
  binHz?: number[]
  dbMin?: number
  dbMax?: number
  data: string
  regions?: Array<[number, number]>
}): MelSpec {
  const bin = atob(raw.data)
  const u8 = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i)
  return {
    hopSec: raw.hopSec,
    nMels: raw.nMels,
    cols: raw.cols,
    fminHz: raw.fminHz ?? 0,
    fmaxHz: raw.fmaxHz ?? 8000,
    binHz: raw.binHz ?? [],
    dbMin: raw.dbMin ?? -80,
    dbMax: raw.dbMax ?? 0,
    u8,
    regions: raw.regions,
  }
}

function readSongSections(raw: unknown): SongSection[] {
  if (!Array.isArray(raw)) return []
  return raw.flatMap((item) => {
    if (!item || typeof item !== 'object') return []
    const { start, end, label } = item as Partial<SongSection>
    if (
      typeof start !== 'number' || !Number.isFinite(start) || start < 0 ||
      typeof end !== 'number' || !Number.isFinite(end) || end <= start ||
      typeof label !== 'string' || !label.trim()
    ) return []
    return [{ start, end, label: label.trim() }]
  }).sort((a, b) => a.start - b.start)
}

function readAudioStems(raw: unknown): AudioStem[] {
  if (!Array.isArray(raw)) return []
  const stems = new Map<string, AudioStem>()
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue
    const { id, kind, label, audio_url: audioUrl, updated, has_midi: hasMidi, midi_url: midiUrl } = item as Record<string, unknown>
    if (typeof id !== 'string' || !id.trim() || typeof kind !== 'string' || !kind.trim()) continue
    if (typeof audioUrl !== 'string' || !audioUrl.trim()) continue
    try {
      const url = new URL(audioUrl, window.location.origin)
      if (url.protocol !== 'http:' && url.protocol !== 'https:') continue
      let resolvedMidiUrl: string | undefined
      if (typeof midiUrl === 'string' && midiUrl.trim()) {
        try {
          const mUrl = new URL(midiUrl, window.location.origin)
          if (mUrl.protocol === 'http:' || mUrl.protocol === 'https:') resolvedMidiUrl = mUrl.href
        } catch {
          /* ignore */
        }
      }
      stems.set(id.trim(), {
        id: id.trim(),
        kind: kind.trim(),
        label: typeof label === 'string' && label.trim() ? label.trim() : undefined,
        audioUrl: url.href,
        updated: Boolean(updated),
        hasMidi: Boolean(hasMidi),
        midiUrl: resolvedMidiUrl,
      })
    } catch {
      continue
    }
  }
  return [...stems.values()]
}

export async function loadSongBundle(songId: string, runId?: string): Promise<SongData> {
  const fixedParams = new URLSearchParams({ variant: 'fixed' })
  if (runId) fixedParams.set('run_id', runId)
  const fixedQuery = fixedParams.toString()
  const [meta, sentences, sentencesFixed, notes, f0Orig, f0Fixed, waveform] = await Promise.all([
    request<{
      id: string
      name: string
      duration: number
      has_audio: boolean
      bpm: number | null
      time_signature: string
      pipeline?: string
      sections?: unknown
      stems?: unknown
      stems_fixed?: unknown
      accomp_version?: string
      mix_params?: { vocal_gain?: number; accomp_gain?: number }
      musicProfile?: MusicProfileSummary | null
    }>(songUrl(songId)),
    request<Sentence[]>(songUrl(songId, '/segments')),
    request<Sentence[]>(songUrl(songId, `/segments?${fixedQuery}`)),
    request<NoteBlock[]>(songUrl(songId, '/notes')),
    request<{ hopSec: number; hz: number[] }>(songUrl(songId, '/f0?variant=orig')),
    request<{ hopSec: number; hz: number[] }>(songUrl(songId, `/f0?${fixedQuery}`)),
    request<number[]>(songUrl(songId, '/waveform')),
  ])
  let mel: MelSpec | null = null
  try {
    const raw = await request<{
      hopSec: number
      nMels: number
      cols: number
      fminHz?: number
      fmaxHz?: number
      binHz?: number[]
      dbMin?: number
      dbMax?: number
      data: string
    }>(songUrl(songId, '/mel'))
    mel = decodeMel(raw)
  } catch {
    mel = null
  }
  return {
    id: meta.id,
    name: meta.name,
    duration: meta.duration,
    bpm: meta.bpm,
    timeSignature: meta.time_signature || '4/4',
    sentences,
    sentencesFixed: sentencesFixed.length ? sentencesFixed : undefined,
    notes,
    sections: readSongSections(meta.sections),
    stems: readAudioStems(meta.stems),
    stemsFixed: readAudioStems(meta.stems_fixed),
    f0Orig: toF0(f0Orig),
    f0Fixed: toF0(f0Fixed),
    mel,
    melFixed: null,
    pipeline: meta.pipeline || 'mock',
    accompVersion: meta.accomp_version || 'orig',
    mixParams: meta.mix_params
      ? {
          vocalGain: Number(meta.mix_params.vocal_gain ?? 0),
          accompGain: Number(meta.mix_params.accomp_gain ?? 0),
        }
      : { vocalGain: 0, accompGain: 0 },
    musicProfile: meta.musicProfile ?? null,
    waveform: Float32Array.from(waveform),
  }
}

export function fetchSegments(
  songId: string,
  variant: 'orig' | 'fixed' = 'orig',
  runId?: string,
) {
  const params = new URLSearchParams({ variant })
  if (runId) params.set('run_id', runId)
  return request<Sentence[]>(songUrl(songId, `/segments?${params.toString()}`))
}

export function fetchIssues(songId: string) {
  return request<Issue[]>(songUrl(songId, '/issues'))
}

export async function fetchMel(
  songId: string,
  variant: 'orig' | 'fixed' = 'orig',
  runId?: string,
): Promise<MelSpec | null> {
  const params = new URLSearchParams({ variant })
  if (runId) params.set('run_id', runId)
  try {
    const raw = await request<{
      hopSec: number
      nMels: number
      cols: number
      fminHz?: number
      fmaxHz?: number
      binHz?: number[]
      dbMin?: number
      dbMax?: number
      data: string
      regions?: Array<[number, number]>
    }>(songUrl(songId, `/mel?${params.toString()}`))
    if (!raw.cols || !raw.data) return null
    return decodeMel(raw)
  } catch (e) {
    if (e instanceof ApiError && e.status === 404 && !runId) return null
    throw e
  }
}

export async function fetchF0(
  songId: string,
  variant: 'orig' | 'fixed' = 'fixed',
  runId?: string,
): Promise<F0Track> {
  const params = new URLSearchParams({ variant })
  if (runId) params.set('run_id', runId)
  const raw = await request<{ hopSec: number; hz: number[] }>(
    songUrl(songId, `/f0?${params.toString()}`),
  )
  return toF0(raw)
}

export function audioUrl(
  songId: string,
  variant: 'orig' | 'fixed' | 'vocals_fixed' | 'accomp_fixed',
  runId?: string,
) {
  const params = new URLSearchParams({ variant })
  if (runId) params.set('run_id', runId)
  return `${songUrl(songId, '/audio')}?${params.toString()}`
}

export function exportUrl(
  songId: string,
  opts: { runId?: string; vocalGain?: number; accompGain?: number } = {},
) {
  const params = new URLSearchParams()
  if (opts.runId) params.set('run_id', opts.runId)
  if (opts.vocalGain != null && Number.isFinite(opts.vocalGain)) {
    params.set('vocal_gain', String(Number(opts.vocalGain.toFixed(2))))
  }
  if (opts.accompGain != null && Number.isFinite(opts.accompGain)) {
    params.set('accomp_gain', String(Number(opts.accompGain.toFixed(2))))
  }
  const q = params.toString()
  return q ? `${songUrl(songId, '/export')}?${q}` : songUrl(songId, '/export')
}

export function saveMixParams(songId: string, vocalGain: number, accompGain: number) {
  return request<{ vocal_gain: number; accomp_gain: number }>(songUrl(songId, '/mix-params'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ vocal_gain: vocalGain, accomp_gain: accompGain }),
  })
}

export async function fetchStemMidi(
  songId: string,
  stemId: string,
  variant: 'orig' | 'fixed' = 'orig',
  version?: string,
): Promise<StemMidiData | null> {
  try {
    const q = variant === 'fixed' ? `?variant=fixed&v=${encodeURIComponent(version || 'orig')}` : ''
    return await request<StemMidiData>(
      songUrl(songId, `/stems/${encodeURIComponent(stemId)}/midi${q}`),
    )
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null
    throw e
  }
}

export type MidiInstrument = 'piano' | 'epiano' | 'strings' | 'bass' | 'guitar' | 'eguitar_clean' | 'eguitar_dist' | 'drums'
export type MidiBlendMode = 'layer' | 'replace_region' | 'replace_stem'
export type MidiPattern = 'piano_chords' | 'piano_arp' | 'strings_pad' | 'bass_root' | 'guitar_strum' | 'eguitar_arp' | 'eguitar_power' | 'drums_pop'

export interface RenderMidiRequest {
  instrument: MidiInstrument
  pattern?: MidiPattern
  notes?: MidiNote[]
  start?: number
  end?: number
  stem_id?: string
  blend_mode?: MidiBlendMode
  gain_db?: number
  reverb?: number
}

export interface PreviewMidiRequest {
  instrument: MidiInstrument
  notes: MidiNote[]
  start: number
  end: number
  reverb?: number
}

export async function fetchMidiPreviewAudio(
  payload: PreviewMidiRequest,
  signal?: AbortSignal,
): Promise<{ blob: Blob; engine: string; fxEngine: string }> {
  const res = await fetch('/api/midi/preview', {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  if (!res.ok) {
    const { message, info } = await readError(res)
    throw new ApiError(res.status, message, info)
  }
  return {
    blob: await res.blob(),
    engine: res.headers.get('X-Midi-Engine') || 'unknown',
    fxEngine: res.headers.get('X-Midi-Fx-Engine') || 'unknown',
  }
}

export async function fetchMidiInstruments() {
  return request<{
    instruments: Array<{ id: MidiInstrument; label: string; program: number; is_drum: boolean }>
    patterns: Array<{ id: MidiPattern; label: string; instrument: MidiInstrument }>
    blend_modes: Array<{ id: MidiBlendMode; label: string }>
    has_pysfizz: boolean
    has_pedalboard: boolean
  }>('/api/midi/instruments')
}

export async function saveStemMidi(
  songId: string,
  stemId: string,
  notes: MidiNote[],
  instrument?: MidiInstrument,
  variant: 'orig' | 'fixed' = 'orig',
): Promise<StemMidiData> {
  const q = variant === 'fixed' ? '?variant=fixed' : ''
  return request<StemMidiData>(songUrl(songId, `/stems/${encodeURIComponent(stemId)}/midi${q}`), {
    method: 'PUT',
    headers: jsonHeaders,
    body: JSON.stringify({ notes, instrument }),
  })
}

export async function renderMidiAccompaniment(
  songId: string,
  payload: RenderMidiRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/midi/render'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export function stemMidiDownloadUrl(
  songId: string,
  stemId: string,
  variant: 'orig' | 'fixed' = 'orig',
  version?: string,
): string {
  const q = variant === 'fixed' ? `?variant=fixed&v=${encodeURIComponent(version || 'orig')}` : ''
  return songUrl(songId, `/stems/${encodeURIComponent(stemId)}/midi/download${q}`)
}

// ------------------------------------------------------------------
// 端到端伴奏编辑（Beat This! + 可编辑和弦轨 + MIDI-SAG / Stable Audio 3）
// ------------------------------------------------------------------
export interface BeatGridInfo {
  source: string
  input?: string
  duration_s?: number
  bpm: number
  beats: number[]
  downbeats: number[]
  elapsed_s?: number
}

export interface ChordSegment {
  bar: number
  start: number
  end: number
  chord: string
  display?: string
}

export interface ChordsData {
  key: string
  mode: string
  source: string
  segments: ChordSegment[]
}

export interface ArrangePreset {
  id: string
  label: string
  desc: string
  prompt?: string
}

export interface StructureSegment {
  start: number
  editStart: number
  label: string
  confidence: string
  reason: string
  source: string
  alignment: string
  cue: number | null
  labels?: string[]
}

export interface StructureTrack {
  duration: number
  revision: string
  mode: 'fusion' | 'audio'
  manual: boolean
  segments: StructureSegment[]
}

export async function startStructure(songId: string, revision: string | null, audioOnly: boolean, signal?: AbortSignal) {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/structure'), {
    method: 'POST', headers: jsonHeaders, signal,
    body: JSON.stringify({ revision, audio_only: audioOnly }),
  })
  return data.job_id
}

export function saveStructure(songId: string, revision: string, rows: StructureSegment[]) {
  return request<StructureTrack>(songUrl(songId, '/arrange/structure'), {
    method: 'PUT', headers: jsonHeaders,
    body: JSON.stringify({ revision, segments: rows.map(({start, editStart, label}) => ({start, editStart, label})) }),
  })
}

export interface ArrangeState {
  structure: StructureTrack | null
  beatGrid: BeatGridInfo | null
  chords: ChordsData
  hasAccompaniment: boolean
  stylePresets: ArrangePreset[]
  chordStylePresets: ArrangePreset[]
}

export interface ArrangeGenerateRequest {
  structure_revision?: string
  prompt: string
  start?: number | null
  end?: number | null
  use_prefix_context?: boolean
  snap_to_bars?: boolean
  steps?: number
  seed?: number
}

export interface ArrangeRestyleRequest {
  prompt: string
  model?: 'small-music' | 'medium'
  noise_level?: number
  start?: number | null
  end?: number | null
  snap_to_bars?: boolean
  seed?: number
}

export async function fetchArrangeState(songId: string): Promise<ArrangeState> {
  return request<ArrangeState>(songUrl(songId, '/arrange/state'))
}

export async function saveArrangeChords(
  songId: string,
  segments: ChordSegment[],
  key?: string,
  mode?: string,
): Promise<ChordsData> {
  return request<ChordsData>(songUrl(songId, '/arrange/chords'), {
    method: 'PUT',
    headers: jsonHeaders,
    body: JSON.stringify({ segments, key, mode }),
  })
}

export async function startArrangeBeats(
  songId: string,
  inputKind: 'auto' | 'mix' | 'vocals' = 'auto',
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/beats'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ input_kind: inputKind }),
    signal,
  })
  return data.job_id
}

export async function startArrangeHarmonize(
  songId: string,
  payload: { chord_style?: string; key?: string; mode?: string; chords_per_bar?: number },
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/harmonize'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export async function startArrangeGenerate(
  songId: string,
  payload: ArrangeGenerateRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/generate'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export async function startArrangeRestyle(
  songId: string,
  payload: ArrangeRestyleRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/restyle'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export function sendChat(
  songId: string,
  payload: {
    message: string
    history?: Array<{ role: 'user' | 'assistant'; content: string }>
    selection?: [number, number] | null
  },
  signal?: AbortSignal,
) {
  return request<ChatResponse>(songUrl(songId, '/chat'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
}

function parseSseBlock(block: string): { event: string; data: unknown } | null {
  let eventName = 'message'
  const dataLines: string[] = []
  for (const rawLine of block.split(/\r?\n/)) {
    if (!rawLine || rawLine.startsWith(':')) continue
    if (rawLine.startsWith('event:')) {
      eventName = rawLine.slice(6).trim()
    } else if (rawLine.startsWith('data:')) {
      dataLines.push(rawLine.slice(5).trimStart())
    }
  }
  if (!dataLines.length) return null
  const joined = dataLines.join('\n')
  try {
    return { event: eventName, data: JSON.parse(joined) as unknown }
  } catch {
    return { event: eventName, data: { text: joined } }
  }
}

export async function sendChatStream(
  songId: string,
  payload: {
    message: string
    history?: Array<{ role: 'user' | 'assistant'; content: string }>
    selection?: [number, number] | null
  },
  onEvent: (ev: ChatStreamEvent) => void,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const res = await fetch(songUrl(songId, '/chat/stream'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  if (res.status === 404 || !res.body) {
    return sendChat(songId, payload, signal)
  }
  if (!res.ok) {
    const rawText = await res.text().catch(() => '')
    let info: AppErrorInfo = {
      kind: res.status === 429 ? 'gpu_busy' : 'task',
      message: rawText || `请求失败 (${res.status})`,
    }
    try {
      const parsed = JSON.parse(rawText) as { detail?: unknown }
      info = fromBackendError(parsed.detail ?? parsed, info.message, res.status)
    } catch {
      /* keep raw */
    }
    throw new ApiError(res.status, info.message, info)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finalResp: ChatResponse | null = null

  const handleParsed = (parsed: { event: string; data: unknown } | null) => {
    if (!parsed) return
    const rec =
      parsed.data && typeof parsed.data === 'object'
        ? (parsed.data as Record<string, unknown>)
        : {}
    if (parsed.event === 'error') {
      const msg = String(rec.message || '智能体执行失败')
      throw new ApiError(500, msg, { kind: 'task', message: msg })
    }
    if (parsed.event === 'done') {
      finalResp = parsed.data as ChatResponse
      return
    }
    onEvent({
      type: String(rec.type || parsed.event),
      ...rec,
    })
  }

  while (true) {
    const { done, value } = await reader.read()
    if (value) {
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() ?? ''
      for (const blk of blocks) {
        if (blk.trim()) handleParsed(parseSseBlock(blk))
      }
    }
    if (done) break
  }

  buffer += decoder.decode()
  if (buffer.trim()) {
    for (const blk of buffer.split(/\r?\n\r?\n/)) {
      if (blk.trim()) handleParsed(parseSseBlock(blk))
    }
  }

  if (!finalResp) {
    throw new ApiError(500, '对话流提前结束，未收到结果')
  }
  return finalResp
}

export async function backendUp(): Promise<boolean> {
  try {
    const res = await fetch('/api/health')
    return res.ok
  } catch {
    return false
  }
}
