import {
  ApiError,
  type AppErrorInfo,
  fromBackendError,
  jsonHeaders,
  parseSseBlock,
  request,
  songUrl,
} from './http'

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
  plan?:
    | (Record<string, unknown> & {
        steps?: ChatPlanStep[]
        warnings?: string[]
      })
    | null
  job_id?: string | null
  ui_action?: ChatUiAction | null
  events?: ChatStreamEvent[]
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
  return request<RepairRunManifest>(songUrl(songId, `/repair-runs/${encodeURIComponent(runId)}`))
}

export function activateRepairRun(songId: string, runId: string) {
  return request<{ repair_run_id: string; status: string }>(
    songUrl(songId, `/repair-runs/${encodeURIComponent(runId)}/activate`),
    { method: 'POST' },
  )
}

export function resetToOriginal(songId: string) {
  return request<{ repair_run_id: null; status: string }>(songUrl(songId, '/repair-runs/reset'), {
    method: 'POST',
  })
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
