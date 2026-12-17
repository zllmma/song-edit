import type { Issue } from '@/api/types'
import { makeTimeMapper, type SentWords } from '@/utils/timeMap'

export type ResolvedRhythmSource = 'beat_this_dbn' | 'ioi' | 'legacy_ioi'

export interface RhythmIssueDetails {
  source: ResolvedRhythmSource
  isEstimated: boolean
  /** 胶囊/卡片上的紧凑来源徽章 */
  sourceBadge: string
  /** 详情中的完整来源说明 */
  sourceLabel: string
  /** 每拍细分数（1/2/3/4/6 等） */
  subdivision: number | null
  /** 细分紧凑标签 */
  subdivisionBadge: string | null
  /** 细分中文说明 */
  subdivisionLabel: string | null
  /** 原始时间轴上的建议落点（秒） */
  targetStartOrig: number | null
  /** 当前视图时间轴上的建议落点（经伸缩映射，秒） */
  targetStartView: number | null
  /** 是否来自后端 meta.target_start（false 表示由 start - value/1000 回退估算） */
  targetFromMeta: boolean
  /** 是否在当前视图下经过了伸缩映射且时间相对原轴发生了变化 */
  targetRemapped: boolean
  /** 估计类来源的免责提示，避免将估计当成错唱 */
  disclaimer: string | null
}

const WORD_RHYTHM_TYPES = new Set(['节奏抢拍', '节奏拖拍'])
const SENTENCE_TEMPO_TYPES = new Set(['节奏偏快', '节奏偏慢'])

export function isWordRhythmType(type: string): boolean {
  return WORD_RHYTHM_TYPES.has(type)
}

export function isSentenceTempoType(type: string): boolean {
  return SENTENCE_TEMPO_TYPES.has(type)
}

export function isRhythmIssue(iss: Pick<Issue, 'category' | 'type'>): boolean {
  return iss.category === 'rhythm' || isWordRhythmType(iss.type) || isSentenceTempoType(iss.type)
}

export function resolveRhythmSource(iss: Pick<Issue, 'meta'>): ResolvedRhythmSource {
  const raw = iss.meta?.rhythm_source
  if (raw === 'beat_this_dbn') return 'beat_this_dbn'
  if (raw === 'ioi') return 'ioi'
  return 'legacy_ioi'
}

export function hasLegacyWordRhythmIssues(issues: ReadonlyArray<Pick<Issue, 'type' | 'meta'>>): boolean {
  let hasLegacy = false
  let hasExplicit = false
  for (const iss of issues) {
    if (!isWordRhythmType(iss.type)) continue
    const raw = iss.meta?.rhythm_source
    if (raw === 'beat_this_dbn' || raw === 'ioi') {
      hasExplicit = true
    } else {
      hasLegacy = true
    }
  }
  return hasLegacy && !hasExplicit
}

export function parseSubdivision(raw: unknown): number | null {
  const n = typeof raw === 'number' ? raw : typeof raw === 'string' && raw.trim() ? Number(raw) : NaN
  if (!Number.isInteger(n) || n < 1 || n > 24) return null
  return n
}

export function formatSubdivision(subdivision: number | null): { badge: string | null; label: string | null } {
  if (subdivision == null) return { badge: null, label: null }
  switch (subdivision) {
    case 1:
      return { badge: '整拍', label: '整拍（1/1 拍）' }
    case 2:
      return { badge: '半拍 1/2', label: '半拍细分（1/2 拍）' }
    case 3:
      return { badge: '三连音 1/3', label: '三连音细分（1/3 拍）' }
    case 4:
      return { badge: '十六分 1/4', label: '四分细分（1/4 拍）' }
    case 6:
      return { badge: '六连音 1/6', label: '六连音细分（1/6 拍）' }
    default:
      return { badge: `1/${subdivision}拍`, label: `每拍 ${subdivision} 等分（1/${subdivision} 拍）` }
  }
}

export function formatRhythmClock(seconds: number): string {
  const safe = Math.max(0, Number.isFinite(seconds) ? seconds : 0)
  const millis = Math.round(safe * 1000)
  const mins = Math.floor(millis / 60000)
  const secs = String(Math.floor(millis / 1000) % 60).padStart(2, '0')
  const frac = String(millis % 1000).padStart(3, '0')
  return `${mins}:${secs}.${frac}`
}

export function resolveRhythmDetails(
  iss: Pick<Issue, 'type' | 'start' | 'end' | 'value' | 'meta'>,
  opts: {
    variant?: 'orig' | 'fixed'
    origSentences?: SentWords[]
    fixedSentences?: SentWords[]
    mapOrigToView?: (t: number) => number
  } = {},
): RhythmIssueDetails {
  const source = resolveRhythmSource(iss)
  const isEstimated = source !== 'beat_this_dbn'

  const sourceBadge =
    isSentenceTempoType(iss.type) ? '重复乐句比较' : source === 'beat_this_dbn' ? '实测拍点' : source === 'ioi' ? 'IOI 估计' : '旧版 IOI'
  const sourceLabel =
    source === 'beat_this_dbn'
      ? '实测拍点网格'
      : source === 'ioi'
        ? 'IOI 起音间隔估计'
        : '旧版 IOI 估计参考（无拍点来源）'
  const disclaimer =
    isSentenceTempoType(iss.type) || source === 'beat_this_dbn'
      ? null
      : source === 'ioi'
        ? '基于音符起音间隔（IOI）估计，自由节奏或弹性唱法下仅供参考，不一定是错唱。'
        : '旧版结果根据起音间隔估计，未使用实测拍点，仅供参考。'

  const subdivision = parseSubdivision(iss.meta?.subdivision)
  const { badge: subdivisionBadge, label: subdivisionLabel } = formatSubdivision(subdivision)

  let targetStartOrig: number | null = null
  let targetFromMeta = false
  if (!isSentenceTempoType(iss.type)) {
    const metaTarget = iss.meta?.target_start
    if (typeof metaTarget === 'number' && Number.isFinite(metaTarget) && metaTarget >= 0) {
      targetStartOrig = metaTarget
      targetFromMeta = true
    } else if (typeof iss.value === 'number' && Number.isFinite(iss.value) && Math.abs(iss.value) > 0) {
      // 旧数据回退：value < 0 表示抢拍（早于网格），建议落点在更晚位置；value > 0 表示拖拍（晚于网格）
      targetStartOrig = Math.max(0, iss.start - iss.value / 1000)
      targetFromMeta = false
    }
  }

  let targetStartView: number | null = targetStartOrig
  let targetRemapped = false
  if (targetStartOrig != null) {
    if (opts.mapOrigToView) {
      targetStartView = Math.max(0, opts.mapOrigToView(targetStartOrig))
    } else if (opts.variant === 'fixed' && opts.origSentences?.length && opts.fixedSentences?.length) {
      const mapper = makeTimeMapper(opts.origSentences, opts.fixedSentences)
      targetStartView = Math.max(0, mapper(targetStartOrig))
    }
    if (targetStartView != null && Math.abs(targetStartView - targetStartOrig) >= 0.005) {
      targetRemapped = true
    }
  }

  return {
    source,
    isEstimated,
    sourceBadge,
    sourceLabel,
    subdivision,
    subdivisionBadge,
    subdivisionLabel,
    targetStartOrig,
    targetStartView,
    targetFromMeta,
    targetRemapped,
    disclaimer,
  }
}
