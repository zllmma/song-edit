import type { BeatGridInfo, WordTimingPatch } from '@/api/client'
import type { Sentence } from '@/api/types'

export const AXIS_GUTTER = 48
export const LYRIC_LANE_H = 52
export const EDGE_HIT_PX = 8
export const WORD_EDGE_HIT_PX = 5
export const MIN_WORD_DUR = 0.04
export const COUPLE_GAP_S = 0.025
export const DRAG_THRESHOLD_PX = 4
export const ISSUE_LABEL_MIN_PX = 48
export const ISSUE_DRAW_MIN_PX = 28
export const WORD_DETAIL_MIN_PX = 40
export const SENTENCE_BAR_MIN_PX = 18
export const TICK_STEPS = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800] as const

export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const
export const BLACK_KEY_PCS = new Set([1, 3, 6, 8, 10])

export const STEM_COLORS: Record<string, string> = {
  piano: '#514dc1',
  keys: '#514dc1',
  bass: '#8162b9',
  guitar: '#a46419',
  drums: '#bd4165',
  percussion: '#bd4165',
  strings: '#7f50a6',
  other: '#23785f',
  accompaniment: '#416bb2',
}

export const DRUM_LANES: ReadonlyArray<{ midi: number; label: string; color: string }> = [
  { midi: 49, label: 'Crash', color: '#90651d' },
  { midi: 42, label: 'Hi-Hat', color: '#514dc1' },
  { midi: 45, label: 'Tom', color: '#8162b9' },
  { midi: 38, label: 'Snare', color: '#ac592e' },
  { midi: 36, label: 'Kick', color: '#bd4165' },
]

export const STEM_LABELS: Record<string, string> = {
  vocals: '人声',
  drums: '鼓组',
  bass: '贝斯',
  guitar: '吉他',
  piano: '钢琴',
  keys: '键盘',
  other: '其他乐器',
  accompaniment: '伴奏',
}

export interface TimelineTick {
  time: number
  x: number
  label: string
}

export type BeatGridSource = 'beat_this' | 'bpm_fallback' | 'none'

export interface BeatMarker {
  key: string
  time: number
  x: number
  isDownbeat: boolean
  barNumber: number | null
  showLabel: boolean
}

export interface TimedWordRef {
  start: number
  end: number
  text: string
  sentenceIndex: number
  sentencePos: number
  wordIndex: number
  sentenceStart: number
  sentenceEnd: number
}

export interface F0ViewMetrics {
  f0H: number
  f0Top: number
  pxPerSemi: number
}

export function clockLabel(seconds: number, fractional = false): string {
  const centis = Math.round(seconds * 100)
  const mins = Math.floor(centis / 6000)
  const secs = String(Math.floor(centis / 100) % 60).padStart(2, '0')
  return fractional
    ? mins + ':' + secs + '.' + String(centis % 100).padStart(2, '0')
    : mins + ':' + secs
}

export function computeTimelineTicks(
  viewStart: number,
  viewEnd: number,
  duration: number,
  pxPerSec: number,
  viewWidthPx: number,
): TimelineTick[] {
  const step = TICK_STEPS.find((value) => value * pxPerSec >= 72) ?? 1800
  const end = Math.min(viewEnd, duration)
  const ticks: TimelineTick[] = []
  for (let time = Math.ceil(viewStart / step) * step; time <= end; time += step) {
    const x = (time - viewStart) * pxPerSec
    ticks.push({ time, x, label: x < viewWidthPx - 48 ? clockLabel(time, step < 1) : '' })
  }
  return ticks
}

export function resolveBeatGridSource(
  beatGrid: BeatGridInfo | null | undefined,
  bpm: number | null | undefined,
  duration: number | null | undefined,
): BeatGridSource {
  if (beatGrid && (beatGrid.beats?.length || beatGrid.downbeats?.length)) {
    return 'beat_this'
  }
  if (bpm && bpm > 20 && (duration ?? 0) > 0) {
    return 'bpm_fallback'
  }
  return 'none'
}

export interface ComputeBeatMarkersParams {
  showBeatGrid: boolean
  source: BeatGridSource
  beatGrid: BeatGridInfo | null | undefined
  songBpm: number | null | undefined
  songDuration: number
  timeSignature: string | undefined
  viewStart: number
  viewEnd: number
  pxPerSec: number
  viewWidthPx: number
  mapOrigToView: (time: number) => number
}

export function computeVisibleBeatMarkers(params: ComputeBeatMarkersParams): {
  markers: BeatMarker[]
  source: BeatGridSource
} {
  const {
    showBeatGrid,
    source,
    beatGrid,
    songBpm,
    songDuration,
    timeSignature,
    viewStart,
    viewEnd,
    pxPerSec,
    viewWidthPx,
    mapOrigToView,
  } = params

  if (!showBeatGrid || source === 'none') {
    return { markers: [], source }
  }
  if (pxPerSec <= 0 || viewWidthPx <= 0) {
    return { markers: [], source }
  }

  let rawBeats: number[] = []
  let rawDownbeats: number[] = []
  let bpm = songBpm || 120
  let beatsPerBar = 4

  if (source === 'beat_this' && beatGrid) {
    rawBeats = beatGrid.beats ?? []
    rawDownbeats = beatGrid.downbeats ?? []
    bpm = beatGrid.bpm || bpm
    if (rawDownbeats.length > 0 && rawBeats.length > 0) {
      beatsPerBar = Math.max(2, Math.min(8, Math.round(rawBeats.length / rawDownbeats.length)))
    }
  } else {
    const ts = timeSignature || '4/4'
    const num = Number.parseInt(ts.split('/')[0] || '4', 10)
    beatsPerBar = Number.isFinite(num) && num >= 2 && num <= 12 ? num : 4
    const beatDur = 60 / Math.max(30, bpm)
    const count = Math.min(4000, Math.ceil(songDuration / beatDur) + 1)
    for (let i = 0; i < count; i++) {
      const t = i * beatDur
      if (t > songDuration) break
      rawBeats.push(t)
      if (i % beatsPerBar === 0) rawDownbeats.push(t)
    }
  }

  const beatPx = (60 / Math.max(30, bpm)) * pxPerSec
  const barPx = beatPx * Math.max(1, beatsPerBar)
  const showSubBeats = beatPx >= 12
  let labelStep = 1
  if (barPx < 10) labelStep = 8
  else if (barPx < 18) labelStep = 4
  else if (barPx < 34) labelStep = 2

  const markers: BeatMarker[] = []
  const downbeatTimesView: number[] = []

  for (let i = 0; i < rawDownbeats.length; i++) {
    const tView = mapOrigToView(rawDownbeats[i]!)
    if (tView < viewStart - 0.05) continue
    if (tView > viewEnd + 0.05) break
    const x = (tView - viewStart) * pxPerSec
    if (x < -1 || x > viewWidthPx + 1) continue
    downbeatTimesView.push(tView)
    const barNum = i + 1
    markers.push({
      key: `db_${i}`,
      time: tView,
      x,
      isDownbeat: true,
      barNumber: barNum,
      showLabel: i % labelStep === 0 && x < viewWidthPx - 24,
    })
  }

  if (showSubBeats) {
    // Match regular beats while skipping ones within 45ms of a downbeat
    const tol = 0.045
    let dbPtr = 0
    for (let i = 0; i < rawBeats.length; i++) {
      const tView = mapOrigToView(rawBeats[i]!)
      if (tView < viewStart - 0.05) continue
      if (tView > viewEnd + 0.05) break
      while (dbPtr < downbeatTimesView.length && downbeatTimesView[dbPtr]! < tView - tol) {
        dbPtr++
      }
      if (dbPtr < downbeatTimesView.length && Math.abs(downbeatTimesView[dbPtr]! - tView) <= tol) {
        continue
      }
      const x = (tView - viewStart) * pxPerSec
      if (x < -1 || x > viewWidthPx + 1) continue
      markers.push({
        key: `bt_${i}`,
        time: tView,
        x,
        isDownbeat: false,
        barNumber: null,
        showLabel: false,
      })
    }
  }

  return { markers, source }
}

export function timeToX(time: number, viewStart: number, pxPerSec: number, left: number): number {
  return left + (time - viewStart) * pxPerSec
}

export function computeF0Metrics(
  height: number,
  viewLayer: 'both' | 'f0' | 'mel',
  isInstrumentalStem: boolean,
  midiMin: number,
  midiMax: number,
): F0ViewMetrics {
  const contentH = height - LYRIC_LANE_H
  if (isInstrumentalStem) {
    const pxPerSemi = Math.max(1, contentH - 16) / Math.max(1e-6, midiMax - midiMin)
    return { f0H: contentH, f0Top: 0, pxPerSemi }
  }
  const split = viewLayer === 'both'
  const showF0 = viewLayer !== 'mel'
  const showMel = viewLayer !== 'f0'
  const gap = split ? 8 : 0
  const melH = showMel ? (split ? Math.floor(contentH * 0.4) : contentH) : 0
  const f0H = showF0 ? (split ? contentH - melH - gap : contentH) : 0
  const f0Top = showF0 ? (split ? melH + gap : 0) : 0
  const pxPerSemi = Math.max(1, f0H - 16) / Math.max(1e-6, midiMax - midiMin)
  return { f0H, f0Top, pxPerSemi }
}

export function hzToMidi(hz: number): number {
  return hz > 0 ? 69 + 12 * Math.log2(hz / 440) : NaN
}

export function issueLayer(iss: { category: string; layer?: string }): string {
  return (
    iss.layer ||
    ({ pitch: 'f0', technique: 'f0', timbre: 'mel', rhythm: 'time' }[iss.category] ?? 'f0')
  )
}

export function wordDurationDelta(
  a: { start: number; end: number },
  b: { start: number; end: number },
): number {
  return b.end - b.start - (a.end - a.start)
}

export function sentenceWasStretched(
  origWords: Array<{ start: number; end: number }>,
  fixedWords: Array<{ start: number; end: number }>,
): boolean {
  const n = Math.min(origWords.length, fixedWords.length)
  for (let i = 0; i < n; i++) {
    if (Math.abs(wordDurationDelta(origWords[i]!, fixedWords[i]!)) >= 0.008) return true
  }
  return false
}

export function wordStretchRanges(
  origWords: Array<{ start: number; end: number }>,
  fixedWords: Array<{ start: number; end: number }>,
): Array<[number, number]> {
  const ranges: Array<[number, number]> = []
  const n = Math.min(origWords.length, fixedWords.length)
  for (let i = 0; i < n; i++) {
    if (Math.abs(wordDurationDelta(origWords[i]!, fixedWords[i]!)) >= 0.008) {
      ranges.push([fixedWords[i]!.start, fixedWords[i]!.end])
    }
  }
  return ranges
}

export function mergeRanges(ranges: Array<[number, number]>): Array<[number, number]> {
  const items = ranges.filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0])
  const out: Array<[number, number]> = []
  for (const r of items) {
    const last = out[out.length - 1]
    if (last && r[0] <= last[1] + 0.01) last[1] = Math.max(last[1], r[1])
    else out.push([r[0], r[1]])
  }
  return out
}

export function complementRanges(
  t0: number,
  t1: number,
  holes: Array<[number, number]>,
): Array<[number, number]> {
  const out: Array<[number, number]> = []
  let cur = t0
  for (const [a, b] of mergeRanges(holes)) {
    const lo = Math.max(t0, a)
    const hi = Math.min(t1, b)
    if (hi <= lo) continue
    if (lo > cur) out.push([cur, lo])
    cur = Math.max(cur, hi)
  }
  if (t1 > cur) out.push([cur, t1])
  return out
}

export function collectTimedWords(sentences: ReadonlyArray<Sentence>): TimedWordRef[] {
  const out: TimedWordRef[] = []
  for (let sp = 0; sp < sentences.length; sp++) {
    const s = sentences[sp]!
    const sStart = s.start
    const sEnd = s.end
    for (let wi = 0; wi < s.words.length; wi++) {
      const w = s.words[wi]!
      if (w.end > w.start) {
        out.push({
          start: w.start,
          end: w.end,
          text: w.text,
          sentenceIndex: s.index,
          sentencePos: sp,
          wordIndex: wi,
          sentenceStart: sStart,
          sentenceEnd: sEnd,
        })
      }
    }
  }
  return out
}

export function snapMidiTime(
  t: number,
  bpm: number | null | undefined,
  pxPerSec: number,
  altFree = false,
): number {
  if (altFree) return Math.max(0, Number(t.toFixed(4)))
  const grid = 15 / Math.max(30, bpm || 120) // 1/4 拍（十六分音符）网格
  if (grid * pxPerSec < 8) return Math.max(0, Number(t.toFixed(4)))
  return Math.max(0, Number((Math.round(t / grid) * grid).toFixed(4)))
}

export function midiPitchAtLocalY(
  localY: number,
  contentH: number,
  isDrum: boolean,
  midiMin: number,
  midiMax: number,
): number {
  if (isDrum) {
    const padY = 18
    const usableH = Math.max(40, contentH - padY * 2)
    const laneH = usableH / DRUM_LANES.length
    const idx = Math.max(0, Math.min(DRUM_LANES.length - 1, Math.floor((localY - padY) / laneH)))
    return DRUM_LANES[idx]!.midi
  }
  const span = Math.max(1e-6, midiMax - midiMin)
  const raw = midiMin + ((contentH - 8 - localY) / Math.max(1, contentH - 16)) * span
  return Math.max(0, Math.min(127, Math.round(raw)))
}

export function buildWordEdgePatches(
  words: ReadonlyArray<TimedWordRef>,
  params: {
    flatIdx: number
    edge: 'start' | 'end'
    coupledFlatIdx: number | null
    minTime: number
    maxTime: number
    nextTime: number
  },
): WordTimingPatch[] {
  const { flatIdx, edge, coupledFlatIdx, minTime, maxTime, nextTime } = params
  const target = words[flatIdx]
  if (!target) return []
  const t = Number(Math.max(minTime, Math.min(maxTime, nextTime)).toFixed(3))
  const patches: WordTimingPatch[] = []
  if (edge === 'start') {
    patches.push({
      sentence_index: target.sentenceIndex,
      word_index: target.wordIndex,
      start: t,
      end: target.end,
    })
    if (coupledFlatIdx != null) {
      const prev = words[coupledFlatIdx]
      if (prev) {
        patches.push({
          sentence_index: prev.sentenceIndex,
          word_index: prev.wordIndex,
          start: prev.start,
          end: t,
        })
      }
    }
  } else {
    patches.push({
      sentence_index: target.sentenceIndex,
      word_index: target.wordIndex,
      start: target.start,
      end: t,
    })
    if (coupledFlatIdx != null) {
      const nxt = words[coupledFlatIdx]
      if (nxt) {
        patches.push({
          sentence_index: nxt.sentenceIndex,
          word_index: nxt.wordIndex,
          start: t,
          end: nxt.end,
        })
      }
    }
  }
  return patches
}
