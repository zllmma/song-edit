export const jsonHeaders = { 'Content-Type': 'application/json' }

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

export async function readError(res: Response): Promise<{ message: string; info: AppErrorInfo }> {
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

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const { message, info } = await readError(res)
    throw new ApiError(res.status, message, info)
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

export function songUrl(songId: string, extra = ''): string {
  return `/api/songs/${encodeURIComponent(songId)}${extra}`
}

export function parseSseBlock(block: string): { event: string; data: unknown } | null {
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

export async function backendUp(): Promise<boolean> {
  try {
    const res = await fetch('/api/health')
    return res.ok
  } catch {
    return false
  }
}
