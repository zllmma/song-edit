import { issueColor, type Issue, type Sentence } from '@/api/types'
import { displayText } from '@/utils/displayText'
import { formatRhythmClock, resolveRhythmDetails, type RhythmIssueDetails } from '@/utils/rhythmIssue'
import { mapIssueTimes } from '@/utils/timeMap'
import { AXIS_GUTTER, timeToX } from './geometry'

const SENTENCE_TEMPO_TYPES = new Set(['节奏偏快', '节奏偏慢'])
const WORD_RHYTHM_TYPES = new Set(['节奏抢拍', '节奏拖拍'])

export function isSentenceTempo(iss: { type: string }): boolean {
  return SENTENCE_TEMPO_TYPES.has(iss.type)
}

export function isWordRhythm(iss: { type: string }): boolean {
  return WORD_RHYTHM_TYPES.has(iss.type)
}

export function isRhythmCaption(iss: { type: string }): boolean {
  return isSentenceTempo(iss) || isWordRhythm(iss)
}

export function rhythmCaptionTag(
  iss: { type: string; value?: number },
  details?: RhythmIssueDetails,
): string {
  if (iss.type === '节奏偏快') return '快了'
  if (iss.type === '节奏偏慢') return '慢了'
  const ms = Math.abs(Math.round(iss.value || 0))
  const prefix = details?.isEstimated ? '估·' : ''
  if (iss.type === '节奏抢拍') return ms > 0 ? `${prefix}抢拍 ${ms}ms` : `${prefix}抢拍`
  if (iss.type === '节奏拖拍') return ms > 0 ? `${prefix}拖拍 ${ms}ms` : `${prefix}拖拍`
  return iss.type
}

export function rhythmCaptionShortTag(
  iss: { type: string; value?: number },
  details?: RhythmIssueDetails,
): string {
  if (iss.type === '节奏偏快') return '快了'
  if (iss.type === '节奏偏慢') return '慢了'
  const prefix = details?.isEstimated ? '估·' : ''
  if (iss.type === '节奏抢拍') return `${prefix}抢`
  if (iss.type === '节奏拖拍') return `${prefix}拖`
  return iss.type
}

export interface VisibleRhythmCaption {
  id: string
  sentenceIndex: number
  type: string
  title: string
  detail: string
  suggestion: string
  value: number
  start: number
  end: number
  color: string
  fixed: boolean
  tag: string
  shortTag: string
  details: RhythmIssueDetails
  isWordRhythm: boolean
}

export interface ActiveRhythmPopover {
  cap: VisibleRhythmCaption
  leftPx: number
  offsetText: string
  detailText: string
  startClock: string
  targetClock: string | null
  targetOrigClock: string | null
  interactive: boolean
}

export function buildVisibleRhythmCaptions(params: {
  issues: ReadonlyArray<Issue>
  variant: 'orig' | 'fixed'
  sentences: Sentence[]
  sentencesFixed?: Sentence[]
  mapOrigToView: (t: number) => number
  isIssueVisible: (iss: Issue) => boolean
}): VisibleRhythmCaption[] {
  const { issues, variant, sentences, sentencesFixed, mapOrigToView, isIssueVisible } = params
  const out: VisibleRhythmCaption[] = []
  for (const iss of issues) {
    if (!isIssueVisible(iss) || !isRhythmCaption(iss)) continue
    const r = mapIssueTimes(iss, variant, sentences, sentencesFixed)
    const details = resolveRhythmDetails(iss, { variant, mapOrigToView })
    out.push({
      id: iss.id,
      sentenceIndex: iss.sentenceIndex,
      type: iss.type,
      title: displayText(iss.title),
      detail: iss.detail,
      suggestion: displayText(iss.suggestion),
      value: iss.value,
      start: r.start,
      end: r.end,
      color: issueColor(iss),
      fixed: Boolean(iss.fixed),
      tag: rhythmCaptionTag(iss, details),
      shortTag: rhythmCaptionShortTag(iss, details),
      details,
      isWordRhythm: isWordRhythm(iss),
    })
  }
  return out
}

export function buildActiveRhythmPopover(params: {
  cap: VisibleRhythmCaption | null
  viewStart: number
  viewEnd: number
  pxPerSec: number
  viewWidthPx: number
  hoveredRhythmIssueId: string | null
  selectedIssueId: string | null
}): ActiveRhythmPopover | null {
  const { cap, viewStart, viewEnd, pxPerSec, viewWidthPx, hoveredRhythmIssueId, selectedIssueId } =
    params
  if (!cap) return null
  if (cap.end < viewStart || cap.start > viewEnd) return null
  const rx = timeToX(cap.start, viewStart, pxPerSec, AXIS_GUTTER)
  const rx2 = timeToX(cap.end, viewStart, pxPerSec, AXIS_GUTTER)
  const anchorX = (rx + Math.max(rx + 20, rx2)) / 2
  const cardW = 292
  const minLeft = AXIS_GUTTER + 8
  const maxLeft = Math.max(minLeft, AXIS_GUTTER + viewWidthPx - cardW - 8)
  const leftPx = Math.max(minLeft, Math.min(maxLeft, anchorX - cardW / 2))
  const ms = Math.abs(Math.round(cap.value || 0))
  const offsetText =
    cap.type === '节奏抢拍'
      ? ms > 0
        ? `抢拍 ${ms}ms`
        : '抢拍'
      : cap.type === '节奏拖拍'
        ? ms > 0
          ? `拖拍 ${ms}ms`
          : '拖拍'
        : cap.type
  const fallbackDetail =
    cap.type === '节奏抢拍'
      ? `起音早于参考网格${ms > 0 ? `约 ${ms}ms` : ''}`
      : cap.type === '节奏拖拍'
        ? `起音晚于参考网格${ms > 0 ? `约 ${ms}ms` : ''}`
        : cap.title
  const interactive = hoveredRhythmIssueId !== cap.id && selectedIssueId === cap.id
  return {
    cap,
    leftPx,
    offsetText,
    detailText: displayText(cap.detail).trim() || fallbackDetail,
    startClock: formatRhythmClock(cap.start),
    targetClock:
      cap.details.targetStartView != null ? formatRhythmClock(cap.details.targetStartView) : null,
    targetOrigClock:
      cap.details.targetStartOrig != null ? formatRhythmClock(cap.details.targetStartOrig) : null,
    interactive,
  }
}
