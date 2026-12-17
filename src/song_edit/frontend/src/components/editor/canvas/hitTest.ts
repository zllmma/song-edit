import type { AudioStem, MidiNote, StemMidiData } from '@/api/types'
import type { TimelineSelection } from '@/utils/lyrics'
import {
  AXIS_GUTTER,
  DRUM_LANES,
  EDGE_HIT_PX,
  ISSUE_LABEL_MIN_PX,
  LYRIC_LANE_H,
  WORD_DETAIL_MIN_PX,
  WORD_EDGE_HIT_PX,
  timeToX,
  type TimedWordRef,
} from './geometry'
import type { VisibleRhythmCaption } from './rhythmOverlay'

export interface MidiNoteHit {
  idx: number
  kind: 'move' | 'resize'
  note: MidiNote
  isDrum: boolean
  stemId: string
}

export interface WordEdgeHit {
  flatIdx: number
  edge: 'start' | 'end'
  word: TimedWordRef
}

export function hitMidiNote(params: {
  clientX: number
  clientY: number
  rect: DOMRect
  isInstrumentalStem: boolean
  midiEditMode: boolean
  pointerMode: string
  stem: AudioStem | null
  midiData: StemMidiData | null
  viewStart: number
  viewEnd: number
  pxPerSec: number
  midiMin: number
  midiMax: number
}): MidiNoteHit | null {
  const {
    clientX,
    clientY,
    rect,
    isInstrumentalStem,
    midiEditMode,
    pointerMode,
    stem,
    midiData,
    viewStart,
    viewEnd,
    pxPerSec,
    midiMin,
    midiMax,
  } = params
  if (!isInstrumentalStem || !midiEditMode || pointerMode === 'pan') return null
  if (!stem || !midiData) return null
  const contentH = rect.height - LYRIC_LANE_H
  const localY = clientY - rect.top
  const localX = clientX - rect.left
  if (localY < 0 || localY >= contentH || localX < AXIS_GUTTER) return null

  const isDrum = Boolean(
    midiData.is_drum ||
      stem.kind.toLowerCase() === 'drums' ||
      stem.kind.toLowerCase() === 'percussion',
  )
  const notes = midiData.notes ?? []
  if (isDrum) {
    const padY = 18
    const usableH = Math.max(40, contentH - padY * 2)
    const laneH = usableH / DRUM_LANES.length
    const laneByMidi = new Map<number, number>()
    DRUM_LANES.forEach((lane, i) => laneByMidi.set(lane.midi, i))
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i]!
      if (n.end < viewStart || n.start > viewEnd) continue
      const laneIdx = laneByMidi.get(n.midi) ?? laneByMidi.get(38)!
      const yMid = padY + laneIdx * laneH + laneH / 2
      const x1 = timeToX(n.start, viewStart, pxPerSec, AXIS_GUTTER)
      const x2 = x1 + Math.max(7, timeToX(n.end, viewStart, pxPerSec, AXIS_GUTTER) - x1)
      const bh = Math.min(20, Math.max(10, laneH * 0.42))
      if (localX >= x1 - 2 && localX <= x2 + 4 && Math.abs(localY - yMid) <= bh / 2 + 3) {
        return {
          idx: i,
          kind: Math.abs(localX - x2) <= 5 ? 'resize' : 'move',
          note: n,
          isDrum: true,
          stemId: stem.id,
        }
      }
    }
    return null
  }

  const span = Math.max(1e-6, midiMax - midiMin)
  const pxPerSemi = Math.max(1, contentH - 16) / span
  const yOfMidi = (m: number) => contentH - 8 - ((m - midiMin) / span) * Math.max(1, contentH - 16)
  const barH = Math.max(5, Math.min(18, pxPerSemi * 0.84))
  for (let i = notes.length - 1; i >= 0; i--) {
    const n = notes[i]!
    if (n.end < viewStart || n.start > viewEnd) continue
    const x1 = timeToX(n.start, viewStart, pxPerSec, AXIS_GUTTER)
    const x2 = x1 + Math.max(4, timeToX(n.end, viewStart, pxPerSec, AXIS_GUTTER) - x1)
    const yMid = yOfMidi(n.midi)
    if (
      localX >= x1 - 2 &&
      localX <= x2 + 4 &&
      Math.abs(localY - yMid) <= Math.max(5, barH / 2 + 2)
    ) {
      const edgePx = Math.min(6, Math.max(3, (x2 - x1) * 0.3))
      return {
        idx: i,
        kind: Math.abs(localX - x2) <= edgePx ? 'resize' : 'move',
        note: n,
        isDrum: false,
        stemId: stem.id,
      }
    }
  }
  return null
}

export function hitWordEdge(params: {
  clientX: number
  clientY: number
  canvasRect: DOMRect
  isInstrumentalStem: boolean
  pointerMode: string
  pxPerSec: number
  viewStart: number
  viewEnd: number
  words: ReadonlyArray<TimedWordRef>
}): WordEdgeHit | null {
  const {
    clientX,
    clientY,
    canvasRect,
    isInstrumentalStem,
    pointerMode,
    pxPerSec,
    viewStart,
    viewEnd,
    words,
  } = params
  if (isInstrumentalStem || pointerMode === 'pan' || pxPerSec < WORD_DETAIL_MIN_PX) return null
  const localY = clientY - canvasRect.top
  const laneTop = canvasRect.height - LYRIC_LANE_H
  if (localY < laneTop + 2 || localY > laneTop + 34) return null
  const localX = clientX - canvasRect.left
  if (localX < AXIS_GUTTER - WORD_EDGE_HIT_PX) return null

  let best: { flatIdx: number; edge: 'start' | 'end'; word: TimedWordRef; score: number } | null =
    null
  for (let i = 0; i < words.length; i++) {
    const w = words[i]!
    if (w.end < viewStart - 0.5 || w.start > viewEnd + 0.5) continue
    const x1 = timeToX(w.start, viewStart, pxPerSec, AXIS_GUTTER)
    const x2 = timeToX(w.end, viewStart, pxPerSec, AXIS_GUTTER)
    const hitPx = Math.min(WORD_EDGE_HIT_PX, Math.max(2.5, (x2 - x1) * 0.25))
    const inside = localX >= x1 && localX <= x2
    const sidePenalty = inside ? 0 : 0.6
    const d1 = Math.abs(localX - x1)
    const d2 = Math.abs(localX - x2)
    if (d1 <= hitPx && (!best || d1 + sidePenalty < best.score)) {
      best = { flatIdx: i, edge: 'start', word: w, score: d1 + sidePenalty }
    }
    if (d2 <= hitPx && (!best || d2 + sidePenalty < best.score)) {
      best = { flatIdx: i, edge: 'end', word: w, score: d2 + sidePenalty }
    }
  }
  return best ? { flatIdx: best.flatIdx, edge: best.edge, word: best.word } : null
}

export function hitRhythmCaption(params: {
  clientX: number
  clientY: number
  canvasRect: DOMRect
  isInstrumentalStem: boolean
  pointerMode: string
  pxPerSec: number
  viewStart: number
  viewEnd: number
  selectedIssueId: string | null
  hoveredRhythmIssueId: string | null
  captions: ReadonlyArray<VisibleRhythmCaption>
}): VisibleRhythmCaption | null {
  const {
    clientX,
    clientY,
    canvasRect,
    isInstrumentalStem,
    pointerMode,
    pxPerSec,
    viewStart,
    viewEnd,
    selectedIssueId,
    hoveredRhythmIssueId,
    captions,
  } = params
  if (isInstrumentalStem || pointerMode === 'pan') return null
  const localY = clientY - canvasRect.top
  if (localY < canvasRect.height - 20 || localY > canvasRect.height) return null
  const localX = clientX - canvasRect.left
  if (localX < AXIS_GUTTER - 2) return null
  let best: { cap: VisibleRhythmCaption; dist: number } | null = null
  for (const cap of captions) {
    if (cap.end < viewStart || cap.start > viewEnd) continue
    const visible =
      pxPerSec >= ISSUE_LABEL_MIN_PX ||
      selectedIssueId === cap.id ||
      hoveredRhythmIssueId === cap.id
    if (!visible) continue
    const rx = timeToX(cap.start, viewStart, pxPerSec, AXIS_GUTTER)
    const rx2 = timeToX(cap.end, viewStart, pxPerSec, AXIS_GUTTER)
    const boxW = Math.max(20, rx2 - rx)
    if (localX >= rx - 2 && localX <= rx + boxW + 2) {
      const dist = Math.abs(localX - (rx + boxW / 2))
      if (!best || dist < best.dist) best = { cap, dist }
    }
  }
  return best?.cap ?? null
}

export function wordAtTime(
  words: ReadonlyArray<TimedWordRef>,
  t: number,
  pxPerSec: number,
  preferNearest = false,
): TimedWordRef | null {
  if (!words.length) return null
  // 先精确命中（给字块极小容差，便于点击窄字）
  const pad = Math.max(0.015, 4 / Math.max(1, pxPerSec))
  for (const w of words) {
    if (t >= w.start - pad && t <= w.end + pad) return w
  }
  if (!preferNearest) return null
  let best = words[0]!
  let bestDist = Infinity
  for (const w of words) {
    const d = t < w.start ? w.start - t : t > w.end ? t - w.end : 0
    if (d < bestDist) {
      bestDist = d
      best = w
    }
  }
  return best
}

export function hitSelectionEdge(params: {
  clientX: number
  canvasRect: DOMRect
  selection: TimelineSelection | null
  pointerMode: string
  viewStart: number
  pxPerSec: number
}): 'resize-start' | 'resize-end' | null {
  const { clientX, canvasRect, selection, pointerMode, viewStart, pxPerSec } = params
  if (!selection || pointerMode === 'pan') return null
  const localX = clientX - canvasRect.left
  if (localX < AXIS_GUTTER - EDGE_HIT_PX) return null
  const startX = timeToX(selection.start, viewStart, pxPerSec, AXIS_GUTTER)
  const endX = timeToX(selection.end, viewStart, pxPerSec, AXIS_GUTTER)
  const dStart = Math.abs(localX - startX)
  const dEnd = Math.abs(localX - endX)
  if (dStart <= EDGE_HIT_PX && dStart <= dEnd) return 'resize-start'
  if (dEnd <= EDGE_HIT_PX) return 'resize-end'
  return null
}
