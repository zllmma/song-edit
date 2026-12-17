import {
  ApiError,
  type AppErrorInfo,
  fromBackendError,
  jsonHeaders,
  request,
  songUrl,
} from './http'
import type {
  AudioStem,
  F0Track,
  Issue,
  MelSpec,
  MusicProfileSummary,
  NoteBlock,
  Sentence,
  SongData,
  SongSection,
} from './types'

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
  return raw
    .flatMap((item) => {
      if (!item || typeof item !== 'object') return []
      const { start, end, label } = item as Partial<SongSection>
      if (
        typeof start !== 'number' ||
        !Number.isFinite(start) ||
        start < 0 ||
        typeof end !== 'number' ||
        !Number.isFinite(end) ||
        end <= start ||
        typeof label !== 'string' ||
        !label.trim()
      ) {
        return []
      }
      return [{ start, end, label: label.trim() }]
    })
    .sort((a, b) => a.start - b.start)
}

function readAudioStems(raw: unknown): AudioStem[] {
  if (!Array.isArray(raw)) return []
  const stems = new Map<string, AudioStem>()
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue
    const {
      id,
      kind,
      label,
      audio_url: audioUrl,
      updated,
      has_midi: hasMidi,
      midi_url: midiUrl,
    } = item as Record<string, unknown>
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
