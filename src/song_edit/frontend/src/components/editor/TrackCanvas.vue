<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { stemMidiDownloadUrl, type BeatGridInfo, type WordTimingPatch } from '@/api/client'
import { hexAlpha, issueBucket, issueColor, issueMatchesChip, type MidiNote, type StemMidiData } from '@/api/types'
import { buildNoteBlobs, type TimelineSelection } from '@/utils/lyrics'
import { detectF0DiffRanges, mergeTimeRanges } from '@/utils/f0Compare'
import { triggerNote } from '@/utils/midiAudioPreview'
import { formatRhythmClock, resolveRhythmDetails, type RhythmIssueDetails } from '@/utils/rhythmIssue'
import { makeTimeMapper, mapIssueTimes } from '@/utils/timeMap'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'

const props = withDefaults(
  defineProps<{
    midiEditMode?: boolean
    midiInstrument?: string
    beatGrid?: BeatGridInfo | null
    showBeatGrid?: boolean
  }>(),
  {
    midiEditMode: false,
    midiInstrument: 'piano',
    beatGrid: null,
    showBeatGrid: true,
  },
)

const emit = defineEmits<{
  'midi-notes-commit': [stemId: string, prevNotes: MidiNote[], nextNotes: MidiNote[]]
}>()

const song = useSongStore()
const player = usePlayerStore()
const canvas = ref<HTMLCanvasElement | null>(null)
const wrap = ref<HTMLDivElement | null>(null)
const AXIS_GUTTER = 48
const LYRIC_LANE_H = 52
const EDGE_HIT_PX = 8
const WORD_EDGE_HIT_PX = 5
const MIN_WORD_DUR = 0.04
const COUPLE_GAP_S = 0.025
const DRAG_THRESHOLD_PX = 4
const ISSUE_LABEL_MIN_PX = 48
const ISSUE_DRAW_MIN_PX = 28
const WORD_DETAIL_MIN_PX = 40
const SENTENCE_BAR_MIN_PX = 18
const TICK_STEPS = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800]

function clockLabel(seconds: number, fractional = false) {
  const centis = Math.round(seconds * 100)
  const mins = Math.floor(centis / 6000)
  const secs = String(Math.floor(centis / 100) % 60).padStart(2, '0')
  return fractional ? mins + ':' + secs + '.' + String(centis % 100).padStart(2, '0') : mins + ':' + secs
}

const timelineTicks = computed(() => {
  const step = TICK_STEPS.find((value) => value * player.pxPerSec >= 72) ?? 1800
  const end = Math.min(player.viewEnd, song.song?.duration ?? 0)
  const ticks: { time: number; x: number; label: string }[] = []
  for (let time = Math.ceil(player.viewStart / step) * step; time <= end; time += step) {
    const x = (time - player.viewStart) * player.pxPerSec
    ticks.push({ time, x, label: x < player.viewWidthPx - 48 ? clockLabel(time, step < 1) : '' })
  }
  return ticks
})

const originalToViewTime = computed(() => {
  const data = song.song
  if (player.variant === 'fixed' && data?.sentencesFixed?.length) {
    return makeTimeMapper(data.sentences, data.sentencesFixed)
  }
  return (time: number) => time
})

type BeatMarker = {
  key: string
  time: number
  x: number
  isDownbeat: boolean
  barNumber: number | null
  showLabel: boolean
}

const beatGridSource = computed<'beat_this' | 'bpm_fallback' | 'none'>(() => {
  if (props.beatGrid && (props.beatGrid.beats?.length || props.beatGrid.downbeats?.length)) {
    return 'beat_this'
  }
  if (song.song?.bpm && song.song.bpm > 20 && (song.song.duration ?? 0) > 0) {
    return 'bpm_fallback'
  }
  return 'none'
})

const visibleBeatMarkers = computed<{
  markers: BeatMarker[]
  source: 'beat_this' | 'bpm_fallback' | 'none'
}>(() => {
  const src = beatGridSource.value
  if (!props.showBeatGrid || src === 'none') {
    return { markers: [], source: src }
  }
  const mapT = originalToViewTime.value
  const vStart = player.viewStart
  const vEnd = player.viewEnd
  const pxPerSec = player.pxPerSec
  const widthPx = player.viewWidthPx
  if (pxPerSec <= 0 || widthPx <= 0) {
    return { markers: [], source: src }
  }

  let rawBeats: number[] = []
  let rawDownbeats: number[] = []
  let bpm = song.song?.bpm || 120
  let beatsPerBar = 4

  if (src === 'beat_this' && props.beatGrid) {
    rawBeats = props.beatGrid.beats ?? []
    rawDownbeats = props.beatGrid.downbeats ?? []
    bpm = props.beatGrid.bpm || bpm
    if (rawDownbeats.length > 0 && rawBeats.length > 0) {
      beatsPerBar = Math.max(2, Math.min(8, Math.round(rawBeats.length / rawDownbeats.length)))
    }
  } else {
    const dur = song.song?.duration ?? 0
    const ts = song.song?.timeSignature || '4/4'
    const num = Number.parseInt(ts.split('/')[0] || '4', 10)
    beatsPerBar = Number.isFinite(num) && num >= 2 && num <= 12 ? num : 4
    const beatDur = 60 / Math.max(30, bpm)
    const count = Math.min(4000, Math.ceil(dur / beatDur) + 1)
    for (let i = 0; i < count; i++) {
      const t = i * beatDur
      if (t > dur) break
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
    const tView = mapT(rawDownbeats[i]!)
    if (tView < vStart - 0.05) continue
    if (tView > vEnd + 0.05) break
    const x = (tView - vStart) * pxPerSec
    if (x < -1 || x > widthPx + 1) continue
    downbeatTimesView.push(tView)
    const barNum = i + 1
    markers.push({
      key: `db_${i}`,
      time: tView,
      x,
      isDownbeat: true,
      barNumber: barNum,
      showLabel: (i % labelStep === 0) && x < widthPx - 24,
    })
  }

  if (showSubBeats) {
    // Match regular beats while skipping ones within 45ms of a downbeat
    const tol = 0.045
    let dbPtr = 0
    for (let i = 0; i < rawBeats.length; i++) {
      const tView = mapT(rawBeats[i]!)
      if (tView < vStart - 0.05) continue
      if (tView > vEnd + 0.05) break
      while (dbPtr < downbeatTimesView.length && downbeatTimesView[dbPtr]! < tView - tol) {
        dbPtr++
      }
      if (dbPtr < downbeatTimesView.length && Math.abs(downbeatTimesView[dbPtr]! - tView) <= tol) {
        continue
      }
      const x = (tView - vStart) * pxPerSec
      if (x < -1 || x > widthPx + 1) continue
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

  return { markers, source: src }
})

const viewToOriginalTime = computed(() => {
  const data = song.song
  if (player.variant === 'fixed' && data?.sentencesFixed?.length) {
    return makeTimeMapper(data.sentencesFixed, data.sentences)
  }
  return (time: number) => time
})

const selectedSentenceGroupSet = computed(
  () => new Set(song.displayGroupFor(player.selectedSentence)?.sourceIndices ?? []),
)

type VisibleRhythmCaption = {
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

const visibleRhythmCaptions = computed<VisibleRhythmCaption[]>(() => {
  const data = song.song
  if (!data) return []
  const variant = player.variant === 'fixed' ? 'fixed' : 'orig'
  const mapT = originalToViewTime.value
  const out: VisibleRhythmCaption[] = []
  for (const iss of song.issues) {
    if (!issueVisible(iss) || !isRhythmCaption(iss)) continue
    const r = mapIssueTimes(iss, variant, data.sentences, data.sentencesFixed)
    const details = resolveRhythmDetails(iss, { variant, mapOrigToView: mapT })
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
})

const rulerPlayhead = computed(() => {
  const x = (player.currentTime - player.viewStart) * player.pxPerSec
  return x >= 0 && x <= player.viewWidthPx ? x : null
})
type TimedWordRef = {
  start: number
  end: number
  text: string
  sentenceIndex: number
  sentencePos: number
  wordIndex: number
  sentenceStart: number
  sentenceEnd: number
}
type PanGesture = { mode: 'pan'; pointerId: number; lastX: number; lastY: number }
type RangeGesture = {
  mode: 'range'
  pointerId: number
  startX: number
  startTime: number
  moved: boolean
  previous: TimelineSelection | null
}
type LyricRangeGesture = {
  mode: 'lyric-range'
  pointerId: number
  startX: number
  anchorWord: TimedWordRef
  moved: boolean
  previous: TimelineSelection | null
}
type ResizeGesture = {
  mode: 'resize-start' | 'resize-end'
  pointerId: number
  anchorTime: number
  previous: TimelineSelection | null
}
type WordEdgeGesture = {
  mode: 'word-edge'
  pointerId: number
  variant: 'orig' | 'fixed'
  flatIdx: number
  edge: 'start' | 'end'
  coupledFlatIdx: number | null
  minTime: number
  maxTime: number
  origSnapshot: WordTimingPatch[]
  lastPatches: WordTimingPatch[]
  currentTime: number
  wordText: string
  syncSelection: boolean
}
type MidiMoveGesture = {
  mode: 'midi-move'
  pointerId: number
  stemId: string
  noteIdx: number
  isDrum: boolean
  origNotes: MidiNote[]
  anchorTime: number
  origStart: number
  origEnd: number
  origMidi: number
  lastPreviewMidi: number
  moved: boolean
}
type MidiResizeGesture = {
  mode: 'midi-resize'
  pointerId: number
  stemId: string
  noteIdx: number
  origNotes: MidiNote[]
  origStart: number
  origEnd: number
  moved: boolean
}
type HoverWordEdge = {
  flatIdx: number
  edge: 'start' | 'end'
  time: number
  text: string
  start: number
  end: number
}
let gesture: PanGesture | RangeGesture | LyricRangeGesture | ResizeGesture | WordEdgeGesture | MidiMoveGesture | MidiResizeGesture | null = null
let lastLyricAnchor: TimedWordRef | null = null
let lastLyricTap: { at: number; sentenceIndex: number } | null = null
let edgePanRaf = 0
let lastClientX = 0
let lastClientY = 0
const hoverCursor = ref<'ew-resize' | 'lyric' | 'grab' | 'pointer' | null>(null)
const hoverWordEdge = ref<HoverWordEdge | null>(null)
const hoveredRhythmIssueId = ref<string | null>(null)
const selectedMidiIdx = ref<number | null>(null)

const activeRhythmCaption = computed<VisibleRhythmCaption | null>(() => {
  if (isInstrumentalStem.value) return null
  const list = visibleRhythmCaptions.value
  if (!list.length) return null
  if (hoveredRhythmIssueId.value) {
    const hovered = list.find((c) => c.id === hoveredRhythmIssueId.value)
    if (hovered) return hovered
  }
  if (player.selectedIssueId) {
    return list.find((c) => c.id === player.selectedIssueId) ?? null
  }
  return null
})

const activeRhythmPopover = computed(() => {
  const cap = activeRhythmCaption.value
  if (!cap) return null
  if (cap.end < player.viewStart || cap.start > player.viewEnd) return null
  const rx = xOf(cap.start, AXIS_GUTTER)
  const rx2 = xOf(cap.end, AXIS_GUTTER)
  const anchorX = (rx + Math.max(rx + 20, rx2)) / 2
  const cardW = 292
  const minLeft = AXIS_GUTTER + 8
  const maxLeft = Math.max(minLeft, AXIS_GUTTER + player.viewWidthPx - cardW - 8)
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
  const interactive = hoveredRhythmIssueId.value !== cap.id && player.selectedIssueId === cap.id
  return {
    cap,
    leftPx,
    offsetText,
    detailText: displayText(cap.detail).trim() || fallbackDetail,
    startClock: formatRhythmClock(cap.start),
    targetClock: cap.details.targetStartView != null ? formatRhythmClock(cap.details.targetStartView) : null,
    targetOrigClock: cap.details.targetStartOrig != null ? formatRhythmClock(cap.details.targetStartOrig) : null,
    interactive,
  }
})

const selectionRect = computed(() => {
  const selection = player.timelineSelection
  if (!selection || selection.end <= player.viewStart || selection.start >= player.viewEnd) return null
  const left = xOf(Math.max(selection.start, player.viewStart), AXIS_GUTTER)
  const right = xOf(Math.min(selection.end, player.viewEnd), AXIS_GUTTER)
  return {
    style: { left: left + 'px', width: Math.max(0, right - left) + 'px' },
    startVisible: selection.start >= player.viewStart,
    endVisible: selection.end <= player.viewEnd,
  }
})

const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
const BLACK_KEY_PCS = new Set([1, 3, 6, 8, 10])
const STEM_COLORS: Record<string, string> = {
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
const DRUM_LANES: Array<{ midi: number; label: string; color: string }> = [
  { midi: 49, label: 'Crash', color: '#90651d' },
  { midi: 42, label: 'Hi-Hat', color: '#514dc1' },
  { midi: 45, label: 'Tom', color: '#8162b9' },
  { midi: 38, label: 'Snare', color: '#ac592e' },
  { midi: 36, label: 'Kick', color: '#bd4165' },
]
const STEM_LABELS: Record<string, string> = {
  vocals: '人声',
  drums: '鼓组',
  bass: '贝斯',
  guitar: '吉他',
  piano: '钢琴',
  keys: '键盘',
  other: '其他乐器',
  accompaniment: '伴奏',
}

const activeStem = computed(() => {
  const sid = player.selectedStemId
  if (!sid) return null
  const list =
    player.variant === 'fixed' && song.song?.stemsFixed?.length
      ? song.song.stemsFixed
      : song.song?.stems
  return list?.find((s) => s.id === sid) ?? null
})

const isInstrumentalStem = computed(() => {
  const s = activeStem.value
  if (!s) return false
  const k = s.kind.toLowerCase()
  return k !== 'vocals' && k !== 'vocal'
})

const activeStemMidi = computed<StemMidiData | null>(() => {
  const s = activeStem.value
  if (!s || !isInstrumentalStem.value) return null
  return song.getStemMidi(s.id, player.variant)
})

const activeStemLabel = computed(() => {
  const s = activeStem.value
  if (!s) return ''
  return s.label || STEM_LABELS[s.kind.toLowerCase()] || s.kind
})

const activeMidiDownloadUrl = computed(() => {
  const s = activeStem.value
  if (!s || !song.songId || !isInstrumentalStem.value) return ''
  return stemMidiDownloadUrl(song.songId, s.id, player.variant, song.song?.accompVersion)
})

watch(
  [() => player.selectedStemId, () => player.variant],
  async ([stemId, variant], [prevStemId]) => {
    selectedMidiIdx.value = null
    const s = activeStem.value
    if (stemId && s && isInstrumentalStem.value) {
      const data = await song.ensureStemMidi(s.id, variant)
      if (data && player.selectedStemId === s.id && player.variant === variant) {
        if (!data.is_drum && data.midi_range?.length === 2) {
          player.fitToMidiRange(data.midi_range[0], data.midi_range[1])
        }
      }
      scheduleDraw()
      return
    }
    if (prevStemId && !isInstrumentalStem.value && song.song?.f0Orig) {
      player.fitToF0(song.song.f0Orig.hz)
      scheduleDraw()
    }
  },
)
const hzToMidi = (hz: number) => (hz > 0 ? 69 + 12 * Math.log2(hz / 440) : NaN)

const f0DiffRanges = computed<Array<[number, number]>>(() => {
  const d = song.song
  if (!d || !d.f0Orig?.hz?.length || !d.f0Fixed?.hz?.length) return []
  return detectF0DiffRanges(
    d.f0Orig.hz,
    d.f0Orig.hopSec,
    d.f0Fixed.hz,
    d.f0Fixed.hopSec,
    viewToOriginalTime.value,
  )
})
const SENTENCE_TEMPO_TYPES = new Set(['节奏偏快', '节奏偏慢'])
const WORD_RHYTHM_TYPES = new Set(['节奏抢拍', '节奏拖拍'])
function isSentenceTempo(iss: { type: string }) {
  return SENTENCE_TEMPO_TYPES.has(iss.type)
}
function isWordRhythm(iss: { type: string }) {
  return WORD_RHYTHM_TYPES.has(iss.type)
}
function isRhythmCaption(iss: { type: string }) {
  return isSentenceTempo(iss) || isWordRhythm(iss)
}
function rhythmCaptionTag(iss: { type: string; value?: number }, details?: RhythmIssueDetails) {
  if (iss.type === '节奏偏快') return '快了'
  if (iss.type === '节奏偏慢') return '慢了'
  const ms = Math.abs(Math.round(iss.value || 0))
  const prefix = details?.isEstimated ? '估·' : ''
  if (iss.type === '节奏抢拍') return ms > 0 ? `${prefix}抢拍 ${ms}ms` : `${prefix}抢拍`
  if (iss.type === '节奏拖拍') return ms > 0 ? `${prefix}拖拍 ${ms}ms` : `${prefix}拖拍`
  return iss.type
}
function rhythmCaptionShortTag(iss: { type: string; value?: number }, details?: RhythmIssueDetails) {
  if (iss.type === '节奏偏快') return '快了'
  if (iss.type === '节奏偏慢') return '慢了'
  const prefix = details?.isEstimated ? '估·' : ''
  if (iss.type === '节奏抢拍') return `${prefix}抢`
  if (iss.type === '节奏拖拍') return `${prefix}拖`
  return iss.type
}

function wordDurationDelta(a: { start: number; end: number }, b: { start: number; end: number }) {
  return b.end - b.start - (a.end - a.start)
}

function sentenceWasStretched(
  origWords: Array<{ start: number; end: number }>,
  fixedWords: Array<{ start: number; end: number }>,
) {
  const n = Math.min(origWords.length, fixedWords.length)
  for (let i = 0; i < n; i++) {
    if (Math.abs(wordDurationDelta(origWords[i]!, fixedWords[i]!)) >= 0.008) return true
  }
  return false
}

function wordStretchRanges(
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

function mergeRanges(ranges: Array<[number, number]>): Array<[number, number]> {
  const items = ranges.filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0])
  const out: Array<[number, number]> = []
  for (const r of items) {
    const last = out[out.length - 1]
    if (last && r[0] <= last[1] + 0.01) last[1] = Math.max(last[1], r[1])
    else out.push([r[0], r[1]])
  }
  return out
}

function complementRanges(t0: number, t1: number, holes: Array<[number, number]>): Array<[number, number]> {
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

const MAGMA_R = new Uint8Array(256)
const MAGMA_G = new Uint8Array(256)
const MAGMA_B = new Uint8Array(256)
;(() => {
  const stops = [
    [0, 0, 0, 4],
    [0.2, 40, 11, 84],
    [0.4, 128, 22, 108],
    [0.6, 204, 64, 57],
    [0.8, 248, 156, 12],
    [1, 252, 253, 191],
  ]
  for (let idx = 0; idx < 256; idx++) {
    const x = idx / 255
    let i = 0
    while (i < stops.length - 2 && x > stops[i + 1]![0]) i++
    const a = stops[i]!
    const b = stops[i + 1]!
    const u = (x - a[0]) / Math.max(1e-6, b[0] - a[0])
    MAGMA_R[idx] = Math.round(a[1] + (b[1] - a[1]) * u)
    MAGMA_G[idx] = Math.round(a[2] + (b[2] - a[2]) * u)
    MAGMA_B[idx] = Math.round(a[3] + (b[3] - a[3]) * u)
  }
})()

let melCanvas: HTMLCanvasElement | null = null
let melImgData: ImageData | null = null
let sceneCanvas: HTMLCanvasElement | null = null
let sceneDirty = true
let sceneW = 0
let sceneH = 0
let sceneDpr = 1

function layout() {
  const el = canvas.value
  const box = wrap.value
  if (!el || !box) return
  player.viewWidthPx = Math.max(1, box.clientWidth - AXIS_GUTTER)
  player.clampView()
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const bw = Math.floor(box.clientWidth * dpr)
  const bh = Math.floor(box.clientHeight * dpr)
  if (el.width !== bw || el.height !== bh) {
    el.width = bw
    el.height = bh
    sceneDirty = true
  }
  el.style.width = box.clientWidth + 'px'
  el.style.height = box.clientHeight + 'px'
}

function xOf(t: number, left: number) {
  return left + (t - player.viewStart) * player.pxPerSec
}

function f0Metrics() {
  const box = wrap.value
  const h = box?.clientHeight ?? 400
  const lyricH = 52
  const contentH = h - lyricH
  if (isInstrumentalStem.value) {
    const pxPerSemi = Math.max(1, contentH - 16) / Math.max(1e-6, player.midiMax - player.midiMin)
    return { f0H: contentH, f0Top: 0, pxPerSemi }
  }
  const split = player.viewLayer === 'both'
  const showF0 = player.viewLayer !== 'mel'
  const showMel = player.viewLayer !== 'f0'
  const gap = split ? 8 : 0
  const melH = showMel ? (split ? Math.floor(contentH * 0.4) : contentH) : 0
  const f0H = showF0 ? (split ? contentH - melH - gap : contentH) : 0
  const f0Top = showF0 ? (split ? melH + gap : 0) : 0
  const pxPerSemi = Math.max(1, f0H - 16) / Math.max(1e-6, player.midiMax - player.midiMin)
  return { f0H, f0Top, pxPerSemi }
}

function midiAtClientY(clientY: number) {
  const el = canvas.value
  if (!el) return (player.midiMin + player.midiMax) / 2
  const rect = el.getBoundingClientRect()
  const { f0H, f0Top, pxPerSemi } = f0Metrics()
  const y = clientY - rect.top
  const f0Bottom = f0Top + f0H
  return player.midiMin + (f0Bottom - 8 - y) / pxPerSemi
}

function issueVisible(iss: { category: string; type: string; value?: number }) {
  if (player.issueCategory !== 'all' && issueBucket(iss) !== player.issueCategory) return false
  if (player.issueType !== 'all' && !issueMatchesChip(iss, player.issueType)) return false
  return true
}

function issueTimes(iss: { start: number; end: number; category?: string; layer?: string }) {
  const data = song.song
  return mapIssueTimes(
    iss,
    player.variant === 'fixed' ? 'fixed' : 'orig',
    data?.sentences,
    data?.sentencesFixed,
  )
}

function drawMidiPianoRoll(
  paint: CanvasRenderingContext2D,
  w: number,
  contentH: number,
  left: number,
  t0: number,
  t1: number,
) {
  const stem = activeStem.value
  if (!stem || contentH <= 0) return
  const midiData = activeStemMidi.value
  const midiKey = `${player.variant}:${stem.id}`
  const isLoading = Boolean(song.stemMidiLoading[midiKey])
  const errMsg = displayText(song.stemMidiError[midiKey])
  const now = -1
  const accent = STEM_COLORS[stem.kind.toLowerCase()] ?? '#514dc1'

  paint.fillStyle = '#fcfbff'
  paint.fillRect(0, 0, w, contentH)

  // 时间竖网格线
  for (let t = Math.floor(t0); t <= t1; t++) {
    const x = xOf(t, left)
    if (x < left || x > w) continue
    paint.strokeStyle = t % 4 === 0 ? 'rgba(58, 48, 104, 0.12)' : 'rgba(58, 48, 104, 0.05)'
    paint.lineWidth = 1
    paint.beginPath()
    paint.moveTo(x, 0)
    paint.lineTo(x, contentH)
    paint.stroke()
  }

  // 左侧钢琴键/鼓轨坐标栏底色
  paint.fillStyle = '#f1eef9'
  paint.fillRect(0, 0, left, contentH)
  paint.strokeStyle = 'rgba(58, 48, 104, 0.10)'
  paint.lineWidth = 1
  paint.beginPath()
  paint.moveTo(left, 0)
  paint.lineTo(left, contentH)
  paint.stroke()

  if (isLoading && !midiData) {
    paint.fillStyle = '#5b6483'
    paint.font = '13px "PingFang SC","Microsoft YaHei",sans-serif'
    paint.textAlign = 'center'
    paint.textBaseline = 'middle'
    paint.fillText(`正在提取「${activeStemLabel.value}」MIDI 音符…`, left + (w - left) / 2, contentH / 2)
    paint.textBaseline = 'alphabetic'
    return
  }

  if (errMsg && !midiData) {
    paint.fillStyle = '#bb3c55'
    paint.font = '13px "PingFang SC","Microsoft YaHei",sans-serif'
    paint.textAlign = 'center'
    paint.textBaseline = 'middle'
    paint.fillText(`MIDI 读取失败：${errMsg}`, left + (w - left) / 2, contentH / 2)
    paint.textBaseline = 'alphabetic'
    return
  }

  const isDrum = Boolean(midiData?.is_drum || stem.kind.toLowerCase() === 'drums' || stem.kind.toLowerCase() === 'percussion')

  if (isDrum) {
    const laneCount = DRUM_LANES.length
    const padY = 18
    const usableH = Math.max(40, contentH - padY * 2)
    const laneH = usableH / laneCount
    const laneByMidi = new Map<number, { idx: number; color: string; label: string }>()
    DRUM_LANES.forEach((lane, idx) => {
      laneByMidi.set(lane.midi, { idx, color: lane.color, label: lane.label })
      const yTop = padY + idx * laneH
      const yMid = yTop + laneH / 2
      if (idx % 2 === 1) {
        paint.fillStyle = 'rgba(58, 48, 104, 0.025)'
        paint.fillRect(left, yTop, w - left, laneH)
      }
      paint.strokeStyle = 'rgba(58, 48, 104, 0.08)'
      paint.beginPath()
      paint.moveTo(0, yTop)
      paint.lineTo(w, yTop)
      paint.stroke()

      paint.fillStyle = lane.color
      paint.fillRect(0, yMid - 8, 3, 16)
      paint.fillStyle = '#37375b'
      paint.font = '11px sans-serif'
      paint.textAlign = 'left'
      paint.textBaseline = 'middle'
      paint.fillText(lane.label, 7, yMid)
    })

    const notes = midiData?.notes ?? []
    paint.save()
    paint.beginPath()
    paint.rect(left, 0, Math.max(0, w - left), contentH)
    paint.clip()
    for (let ni = 0; ni < notes.length; ni++) {
      const n = notes[ni]!
      if (n.end < t0 || n.start > t1) continue
      const lane = laneByMidi.get(n.midi) ?? laneByMidi.get(38)!
      const yMid = padY + lane.idx * laneH + laneH / 2
      const x1 = xOf(n.start, left)
      const x2 = xOf(n.end, left)
      const bw = Math.max(7, x2 - x1)
      const bh = Math.min(20, Math.max(10, laneH * 0.42))
      const velAlpha = 0.35 + (Math.max(0, Math.min(127, n.velocity)) / 127) * 0.6
      const active = now >= n.start && now <= n.end
      const isSelected = Boolean(props.midiEditMode && selectedMidiIdx.value === ni)
      paint.beginPath()
      if (typeof paint.roundRect === 'function') paint.roundRect(x1, yMid - bh / 2, bw, bh, 4)
      else paint.rect(x1, yMid - bh / 2, bw, bh)
      paint.fillStyle = hexAlpha(lane.color, active ? 0.95 : velAlpha)
      paint.fill()
      paint.strokeStyle = active ? '#ffffff' : isSelected ? '#231773' : hexAlpha(lane.color, 0.95)
      paint.lineWidth = active || isSelected ? 2 : 1
      paint.stroke()
    }
    paint.restore()

    if (!notes.length) {
      paint.fillStyle = '#5d6285'
      paint.font = '12px "PingFang SC","Microsoft YaHei",sans-serif'
      paint.textAlign = 'center'
      paint.textBaseline = 'middle'
      paint.fillText('该鼓组轨未检出明显鼓点事件', left + (w - left) / 2, contentH / 2)
    }
    paint.textBaseline = 'alphabetic'
    return
  }

  // 钢琴卷帘模式（音高乐器）
  const span = Math.max(1e-6, player.midiMax - player.midiMin)
  const pxPerSemi = Math.max(1, contentH - 16) / span
  const yOfMidi = (m: number) => contentH - 8 - ((m - player.midiMin) / span) * Math.max(1, contentH - 16)

  const loMidi = Math.floor(player.midiMin)
  const hiMidi = Math.ceil(player.midiMax)
  for (let m = loMidi; m <= hiMidi; m++) {
    const pc = ((m % 12) + 12) % 12
    const yMid = yOfMidi(m)
    const rowTop = yMid - pxPerSemi / 2
    if (rowTop + pxPerSemi < 0 || rowTop > contentH) continue
    const isBlack = BLACK_KEY_PCS.has(pc)
    if (isBlack) {
      paint.fillStyle = 'rgba(69, 52, 135, 0.045)'
      paint.fillRect(left, rowTop, Math.max(0, w - left), pxPerSemi)
      paint.fillStyle = '#eee9f8'
      paint.fillRect(0, rowTop, left - 1, pxPerSemi)
    }
    const isC = pc === 0
    paint.strokeStyle = isC ? 'rgba(58, 48, 104, 0.18)' : 'rgba(58, 48, 104, 0.045)'
    paint.lineWidth = isC ? 1.2 : 1
    paint.beginPath()
    paint.moveTo(left, rowTop + pxPerSemi)
    paint.lineTo(w, rowTop + pxPerSemi)
    paint.stroke()

    const showLabel = isC || (pxPerSemi >= 12 && !isBlack) || pxPerSemi >= 20
    if (showLabel && yMid >= 6 && yMid <= contentH - 6) {
      paint.fillStyle = isC ? '#2c2d54' : '#5d6285'
      paint.font = `${isC ? 11 : 10}px sans-serif`
      paint.textAlign = 'left'
      paint.textBaseline = 'middle'
      paint.fillText(`${NAMES[pc]}${Math.floor(m / 12) - 1}`, 6, yMid)
    }
  }

  const notes = midiData?.notes ?? []
  paint.save()
  paint.beginPath()
  paint.rect(left, 0, Math.max(0, w - left), contentH)
  paint.clip()
  paint.textBaseline = 'middle'
  paint.textAlign = 'left'
  paint.font = '10px "PingFang SC","Microsoft YaHei",sans-serif'

  const barH = Math.max(5, Math.min(18, pxPerSemi * 0.84))
  for (let ni = 0; ni < notes.length; ni++) {
    const n = notes[ni]!
    if (n.end < t0 || n.start > t1) continue
    if (n.midi < player.midiMin - 1 || n.midi > player.midiMax + 1) continue
    const x1 = xOf(n.start, left)
    const x2 = xOf(n.end, left)
    const bw = Math.max(4, x2 - x1)
    const yMid = yOfMidi(n.midi)
    const velAlpha = 0.30 + (Math.max(0, Math.min(127, n.velocity)) / 127) * 0.62
    const active = now >= n.start && now <= n.end
    const isSelected = Boolean(props.midiEditMode && selectedMidiIdx.value === ni)

    paint.beginPath()
    if (typeof paint.roundRect === 'function') paint.roundRect(x1, yMid - barH / 2, bw, barH, 3)
    else paint.rect(x1, yMid - barH / 2, bw, barH)
    paint.fillStyle = hexAlpha(accent, active ? 0.96 : velAlpha)
    paint.fill()
    paint.strokeStyle = active ? '#ffffff' : isSelected ? '#1b1163' : hexAlpha(accent, 0.92)
    paint.lineWidth = active || isSelected ? 2 : 1
    paint.stroke()

    if (bw >= 26 && barH >= 9) {
      const pc = ((n.midi % 12) + 12) % 12
      paint.fillStyle = active ? '#fff' : '#181838'
      paint.fillText(`${NAMES[pc]}${Math.floor(n.midi / 12) - 1}`, x1 + 4, yMid + 0.5)
    }
  }
  paint.restore()

  if (!notes.length) {
    paint.fillStyle = '#5d6285'
    paint.font = '12px "PingFang SC","Microsoft YaHei",sans-serif'
    paint.textAlign = 'center'
    paint.textBaseline = 'middle'
    paint.fillText(`「${activeStemLabel.value}」未检出明显 MIDI 音符（可能该轨较安静）`, left + (w - left) / 2, contentH / 2)
  }
  paint.textBaseline = 'alphabetic'
}

function drawActiveMidiOverlay(
  paint: CanvasRenderingContext2D,
  w: number,
  contentH: number,
  left: number,
  t0: number,
  t1: number,
) {
  const stem = activeStem.value
  const midiData = activeStemMidi.value
  if (!stem || !midiData || !midiData.notes.length || contentH <= 0) return
  const now = player.currentTime
  if (now < t0 || now > t1) return
  const isDrum = Boolean(midiData.is_drum || stem.kind.toLowerCase() === 'drums' || stem.kind.toLowerCase() === 'percussion')

  paint.save()
  paint.beginPath()
  paint.rect(left, 0, Math.max(0, w - left), contentH)
  paint.clip()

  if (isDrum) {
    const padY = 18
    const usableH = Math.max(40, contentH - padY * 2)
    const laneH = usableH / DRUM_LANES.length
    const laneByMidi = new Map<number, { idx: number; color: string }>()
    DRUM_LANES.forEach((lane, idx) => laneByMidi.set(lane.midi, { idx, color: lane.color }))
    for (const n of midiData.notes) {
      if (n.start > now) break
      if (n.end < now) continue
      const lane = laneByMidi.get(n.midi) ?? laneByMidi.get(38)!
      const yMid = padY + lane.idx * laneH + laneH / 2
      const x1 = xOf(n.start, left)
      const x2 = xOf(n.end, left)
      const bw = Math.max(7, x2 - x1)
      const bh = Math.min(20, Math.max(10, laneH * 0.42))
      paint.beginPath()
      if (typeof paint.roundRect === 'function') paint.roundRect(x1, yMid - bh / 2, bw, bh, 4)
      else paint.rect(x1, yMid - bh / 2, bw, bh)
      paint.fillStyle = hexAlpha(lane.color, 0.96)
      paint.fill()
      paint.strokeStyle = '#ffffff'
      paint.lineWidth = 1.8
      paint.stroke()
    }
    paint.restore()
    return
  }

  const accent = STEM_COLORS[stem.kind.toLowerCase()] ?? '#514dc1'
  const span = Math.max(1e-6, player.midiMax - player.midiMin)
  const pxPerSemi = Math.max(1, contentH - 16) / span
  const yOfMidi = (m: number) => contentH - 8 - ((m - player.midiMin) / span) * Math.max(1, contentH - 16)
  const barH = Math.max(5, Math.min(18, pxPerSemi * 0.84))
  for (const n of midiData.notes) {
    if (n.start > now) break
    if (n.end < now) continue
    if (n.midi < player.midiMin - 1 || n.midi > player.midiMax + 1) continue
    const x1 = xOf(n.start, left)
    const x2 = xOf(n.end, left)
    const bw = Math.max(4, x2 - x1)
    const yMid = yOfMidi(n.midi)
    paint.beginPath()
    if (typeof paint.roundRect === 'function') paint.roundRect(x1, yMid - barH / 2, bw, barH, 3)
    else paint.rect(x1, yMid - barH / 2, bw, barH)
    paint.fillStyle = hexAlpha(accent, 0.96)
    paint.fill()
    paint.strokeStyle = '#ffffff'
    paint.lineWidth = 1.6
    paint.stroke()
  }
  paint.restore()
}

function drawBottomLyricsAndPlayhead(
  paint: CanvasRenderingContext2D,
  w: number,
  h: number,
  left: number,
  lyricH: number,
  t0: number,
  t1: number,
  comparing: boolean,
  stretchSents: Set<number>,
) {
  const songData = song.song
  if (!songData) return
  const lyricSentences = song.sentencesForVariant(player.variant)
  paint.fillStyle = '#fbfaff'
  paint.fillRect(0, h - lyricH, w, lyricH)
  paint.strokeStyle = 'rgba(58, 48, 104, 0.08)'
  paint.beginPath()
  paint.moveTo(0, h - lyricH)
  paint.lineTo(w, h - lyricH)
  paint.stroke()

  paint.textAlign = 'center'
  paint.textBaseline = 'middle'
  const pps = player.pxPerSec
  const showWordDetail = pps >= WORD_DETAIL_MIN_PX
  const showSentenceBars = !showWordDetail && pps >= SENTENCE_BAR_MIN_PX
  const now = player.currentTime
  const lyricY = h - lyricH + 4
  const lyricBlockH = 28
  const gapPx = 3
  if (showWordDetail && !isInstrumentalStem.value && comparing && songData.sentencesFixed?.length) {
    const nSent = Math.min(songData.sentences.length, songData.sentencesFixed.length)
    for (let si = 0; si < nSent; si++) {
      const origS = songData.sentences[si]!
      if (!stretchSents.has(origS.index)) continue
      const ow = origS.words
      const fw = songData.sentencesFixed[si]!.words
      const nWord = Math.min(ow.length, fw.length)
      for (let wi = 0; wi < nWord; wi++) {
        const a = ow[wi]!
        const b = fw[wi]!
        if (Math.abs(wordDurationDelta(a, b)) < 0.008) continue
        const ghostEnd = b.start + (a.end - a.start)
        if (ghostEnd < t0 || b.start > t1) continue
        const x1 = xOf(b.start, left)
        const x2 = xOf(ghostEnd, left)
        const bx = x1 + gapPx / 2
        const bw = Math.max(6, x2 - x1 - gapPx)
        paint.beginPath()
        if (typeof paint.roundRect === 'function') paint.roundRect(bx, lyricY, bw, lyricBlockH, 5)
        else paint.rect(bx, lyricY, bw, lyricBlockH)
        paint.setLineDash([3, 2])
        paint.strokeStyle = 'rgba(250,204,21,0.55)'
        paint.lineWidth = 1
        paint.stroke()
        paint.setLineDash([])
      }
    }
  }
  const activeSelection = player.timelineSelection
  const selGroupSet = selectedSentenceGroupSet.value
  if (showWordDetail) {
    for (const s of lyricSentences) {
      if (s.end < t0 || s.start > t1) continue
      const inSel = selGroupSet.has(s.index)
      for (const word of s.words) {
        if (word.end < t0 || word.start > t1) continue
        const x1 = xOf(word.start, left)
        const x2 = xOf(word.end, left)
        const bx = x1 + gapPx / 2
        const bw = Math.max(10, x2 - x1 - gapPx)
        const singing = now >= word.start && now < word.end
        const inRange = Boolean(
          activeSelection &&
            word.end > activeSelection.start + 0.005 &&
            word.start < activeSelection.end - 0.005,
        )
        paint.beginPath()
        if (typeof paint.roundRect === 'function') paint.roundRect(bx, lyricY, bw, lyricBlockH, 5)
        else paint.rect(bx, lyricY, bw, lyricBlockH)
        paint.fillStyle = singing
          ? 'rgba(251,191,36,0.28)'
          : inRange
            ? 'rgba(113, 77, 207, 0.22)'
            : inSel
              ? 'rgba(101, 77, 204, 0.12)'
              : 'rgba(58, 48, 104, 0.06)'
        paint.fill()
        paint.strokeStyle = singing
          ? 'rgba(251,191,36,0.7)'
          : inRange
            ? 'rgba(88, 61, 185, 0.67)'
            : inSel
              ? 'rgba(101, 77, 204, 0.40)'
              : 'rgba(58, 48, 104, 0.12)'
        paint.lineWidth = inRange ? 1.4 : 1
        paint.stroke()
        paint.fillStyle = singing ? '#a46419' : inRange ? '#37258b' : inSel ? '#4b39ac' : '#394360'
        paint.font = singing || inRange
          ? 'bold 13.5px "PingFang SC","Noto Sans CJK SC",sans-serif'
          : '13px "PingFang SC","Noto Sans CJK SC",sans-serif'
        paint.fillText(word.text, bx + bw / 2, lyricY + lyricBlockH / 2 + 0.5)
      }
    }
  } else if (showSentenceBars) {
    for (const s of lyricSentences) {
      if (s.end < t0 || s.start > t1 || s.end <= s.start) continue
      const x1 = xOf(s.start, left)
      const x2 = xOf(s.end, left)
      const bx = x1 + 1.5
      const bw = Math.max(4, x2 - x1 - 3)
      const singing = now >= s.start && now < s.end
      const inRange = Boolean(
        activeSelection &&
          s.end > activeSelection.start + 0.01 &&
          s.start < activeSelection.end - 0.01,
      )
      const inSel = selGroupSet.has(s.index)
      paint.beginPath()
      if (typeof paint.roundRect === 'function') paint.roundRect(bx, lyricY + 2, bw, lyricBlockH - 4, 5)
      else paint.rect(bx, lyricY + 2, bw, lyricBlockH - 4)
      paint.fillStyle = singing
        ? 'rgba(251,191,36,0.24)'
        : inRange
          ? 'rgba(113, 77, 207, 0.18)'
          : inSel
            ? 'rgba(101, 77, 204, 0.10)'
            : 'rgba(58, 48, 104, 0.05)'
      paint.fill()
      paint.strokeStyle = singing
        ? 'rgba(251,191,36,0.65)'
        : inRange
          ? 'rgba(88, 61, 185, 0.55)'
          : inSel
            ? 'rgba(101, 77, 204, 0.35)'
            : 'rgba(58, 48, 104, 0.14)'
      paint.lineWidth = inRange ? 1.2 : 1
      paint.stroke()
      if (bw >= 28 && s.text) {
        paint.save()
        paint.beginPath()
        paint.rect(bx + 4, lyricY + 2, bw - 8, lyricBlockH - 4)
        paint.clip()
        paint.fillStyle = singing ? '#a46419' : inRange ? '#37258b' : inSel ? '#4b39ac' : '#4a5270'
        paint.font = '11.5px "PingFang SC","Noto Sans CJK SC",sans-serif'
        paint.textAlign = 'left'
        paint.fillText(s.text, bx + 6, lyricY + lyricBlockH / 2 + 0.5)
        paint.restore()
      }
    }
    paint.textAlign = 'center'
  } else {
    paint.fillStyle = '#7a7899'
    paint.font = '11px "PingFang SC","Noto Sans CJK SC",sans-serif'
    paint.fillText('视图较缩略，滚轮放大可查看逐字歌词与检测标注', left + (w - left) / 2, lyricY + lyricBlockH / 2)
  }

  if (!isInstrumentalStem.value) {
    const captionY = h - 10
    for (const cap of visibleRhythmCaptions.value) {
      if (cap.end < t0 || cap.start > t1) continue
      const selected = player.selectedIssueId === cap.id
      const hovered = hoveredRhythmIssueId.value === cap.id
      if (pps < ISSUE_LABEL_MIN_PX && !selected && !hovered) continue
      const rx = xOf(cap.start, left)
      const rx2 = xOf(cap.end, left)
      const boxW = Math.max(20, rx2 - rx)
      if (rx + boxW < left || rx > w) continue
      const est = cap.details.isEstimated
      paint.save()
      paint.fillStyle = hexAlpha(
        cap.color,
        cap.fixed ? (est ? 0.08 : 0.12) : hovered || selected ? (est ? 0.24 : 0.34) : est ? 0.14 : 0.26,
      )
      paint.fillRect(rx, h - 18, boxW, 16)
      paint.strokeStyle = selected || hovered ? '#302956' : hexAlpha(cap.color, est ? 0.72 : 1)
      paint.lineWidth = selected || hovered ? 1.5 : 1
      if (est && !selected) paint.setLineDash([3, 2])
      paint.strokeRect(rx, h - 18, boxW, 16)
      paint.setLineDash([])
      paint.beginPath()
      paint.rect(rx + 1, h - 18, Math.max(0, boxW - 2), 16)
      paint.clip()
      paint.fillStyle = est ? hexAlpha(cap.color, 0.92) : cap.color
      paint.font =
        selected || hovered
          ? '600 10.5px "PingFang SC","Noto Sans CJK SC",sans-serif'
          : '10.5px "PingFang SC","Noto Sans CJK SC",sans-serif'
      paint.textAlign = 'center'
      paint.textBaseline = 'middle'
      const rawText = boxW < 46 ? cap.shortTag : cap.tag
      paint.fillText(cap.fixed ? `✓ ${rawText}` : rawText, rx + boxW / 2, captionY)
      paint.restore()
    }

    // 悬停或选中抢拖拍标签时绘制建议落点标尺与方向箭头（平时不画，避免拥挤）
    const activeCap = activeRhythmCaption.value
    if (activeCap && activeCap.isWordRhythm && activeCap.details.targetStartView != null) {
      const targetT = activeCap.details.targetStartView
      const xFrom = xOf(activeCap.start, left)
      const xTo = xOf(targetT, left)
      const est = activeCap.details.isEstimated
      const guideColor = activeCap.color
      paint.save()
      if (xTo >= left && xTo <= w) {
        paint.strokeStyle = hexAlpha(guideColor, est ? 0.72 : 0.9)
        paint.lineWidth = est ? 1.25 : 1.6
        paint.setLineDash(est ? [2, 3] : [5, 3])
        paint.beginPath()
        paint.moveTo(xTo, 0)
        paint.lineTo(xTo, h - lyricH)
        paint.stroke()
        paint.setLineDash([])

        // 底部菱形落点标记
        const dy = h - lyricH
        const r = 4.5
        paint.beginPath()
        paint.moveTo(xTo, dy - r)
        paint.lineTo(xTo + r, dy)
        paint.lineTo(xTo, dy + r)
        paint.lineTo(xTo - r, dy)
        paint.closePath()
        paint.fillStyle = est ? '#ffffff' : guideColor
        paint.fill()
        paint.strokeStyle = guideColor
        paint.lineWidth = 1.5
        paint.stroke()

        // 顶部紧凑落点时间标牌
        const targetLabel = `${est ? '估计落点' : '建议落点'} ${formatRhythmClock(targetT)}`
        paint.font = '600 10.5px "PingFang SC","Noto Sans CJK SC",sans-serif'
        const tw = paint.measureText(targetLabel).width
        const bx = Math.max(left + 4, Math.min(w - tw - 14, xTo - (tw + 10) / 2))
        const by = 6
        paint.fillStyle = est ? 'rgba(255, 251, 235, 0.95)' : 'rgba(255, 255, 255, 0.95)'
        paint.strokeStyle = hexAlpha(guideColor, est ? 0.75 : 0.95)
        paint.lineWidth = 1
        if (est) paint.setLineDash([3, 2])
        paint.beginPath()
        if (typeof paint.roundRect === 'function') paint.roundRect(bx, by, tw + 10, 19, 5)
        else paint.rect(bx, by, tw + 10, 19)
        paint.fill()
        paint.stroke()
        paint.setLineDash([])
        paint.fillStyle = guideColor
        paint.textAlign = 'left'
        paint.textBaseline = 'middle'
        paint.fillText(targetLabel, bx + 5, by + 9.5)
      }

      if (Math.abs(xTo - xFrom) >= 3 && Math.max(xFrom, xTo) >= left && Math.min(xFrom, xTo) <= w) {
        const arrowY = h - lyricH - 11
        const cFrom = Math.max(left, Math.min(w, xFrom))
        const cTo = Math.max(left, Math.min(w, xTo))
        paint.strokeStyle = guideColor
        paint.fillStyle = guideColor
        paint.lineWidth = 1.8
        if (est) paint.setLineDash([3, 2])
        paint.beginPath()
        paint.moveTo(cFrom, arrowY)
        paint.lineTo(cTo, arrowY)
        paint.stroke()
        paint.setLineDash([])
        if (xFrom >= left && xFrom <= w) {
          paint.beginPath()
          paint.arc(xFrom, arrowY, 2.8, 0, Math.PI * 2)
          paint.fill()
        }
        if (xTo >= left && xTo <= w) {
          const dir = xTo > xFrom ? 1 : -1
          paint.beginPath()
          paint.moveTo(xTo, arrowY)
          paint.lineTo(xTo - dir * 6, arrowY - 3.5)
          paint.lineTo(xTo - dir * 6, arrowY + 3.5)
          paint.closePath()
          paint.fill()
        }
      }
      paint.restore()
    }

    // 悬停或拖动单字起止线时绘制醒目抓手与贯穿谱面的垂直对齐线
    const activeEdge =
      gesture && gesture.mode === 'word-edge'
        ? (() => {
            const cur = cachedTimedWords.value[gesture.flatIdx]
            return {
              time: gesture.currentTime,
              text: gesture.wordText,
              start: cur?.start ?? gesture.currentTime,
              end: cur?.end ?? gesture.currentTime,
              dragging: true,
              coupled: gesture.coupledFlatIdx != null,
            }
          })()
        : hoverWordEdge.value
          ? {
              time: hoverWordEdge.value.time,
              text: hoverWordEdge.value.text,
              start: hoverWordEdge.value.start,
              end: hoverWordEdge.value.end,
              dragging: false,
              coupled: false,
            }
          : null

    if (activeEdge && activeEdge.time >= t0 && activeEdge.time <= t1) {
      const gx = xOf(activeEdge.time, left)
      if (gx >= left && gx <= w) {
        if (activeEdge.dragging) {
          paint.save()
          paint.strokeStyle = '#5144cc'
          paint.lineWidth = 1.5
          paint.setLineDash([4, 3])
          paint.beginPath()
          paint.moveTo(gx, 0)
          paint.lineTo(gx, h - lyricH)
          paint.stroke()
          paint.setLineDash([])
          const dur = Math.max(0, activeEdge.end - activeEdge.start)
          const modeHint = activeEdge.coupled ? ' · 联动（Shift 拖可分开）' : ' · 独立边界'
          const badge = `「${activeEdge.text}」 ${activeEdge.start.toFixed(2)}–${activeEdge.end.toFixed(2)}s (${dur.toFixed(2)}s)${modeHint}`
          paint.font = '11px "PingFang SC","Noto Sans CJK SC",sans-serif'
          const tw = paint.measureText(badge).width
          const bx = Math.max(left + 4, Math.min(w - tw - 16, gx - (tw + 12) / 2))
          const by = 8
          paint.fillStyle = 'rgba(81, 68, 204, 0.92)'
          paint.beginPath()
          if (typeof paint.roundRect === 'function') paint.roundRect(bx, by, tw + 12, 22, 6)
          else paint.rect(bx, by, tw + 12, 22)
          paint.fill()
          paint.fillStyle = '#ffffff'
          paint.textAlign = 'left'
          paint.textBaseline = 'middle'
          paint.fillText(badge, bx + 6, by + 11)
          paint.restore()
        }
        paint.save()
        paint.fillStyle = '#5144cc'
        paint.fillRect(gx - 1.5, lyricY - 2, 3, lyricBlockH + 4)
        paint.restore()
      }
    }
  }
  paint.textBaseline = 'alphabetic'

  const px = xOf(player.currentTime, left)
  paint.strokeStyle = '#a46419'
  paint.lineWidth = 1.5
  paint.beginPath()
  paint.moveTo(px, 0)
  paint.lineTo(px, h)
  paint.stroke()
}

let cachedStretchSents = new Set<number>()
let cachedComparing = false

function draw() {
  const el = canvas.value
  const data = song.song
  if (!el || !data) return
  const ctx = el.getContext('2d')
  if (!ctx) return
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const w = el.clientWidth
  const h = el.clientHeight
  if (w <= 0 || h <= 0) return
  const left = AXIS_GUTTER
  const lyricH = 52
  const contentH = Math.max(1, h - lyricH)
  const t0 = player.viewStart
  const t1 = player.viewEnd

  const bw = Math.floor(w * dpr)
  const bh = Math.floor(contentH * dpr)
  if (!sceneCanvas) sceneCanvas = document.createElement('canvas')
  if (sceneW !== bw || sceneH !== bh || sceneDpr !== dpr) {
    sceneCanvas.width = Math.max(1, bw)
    sceneCanvas.height = Math.max(1, bh)
    sceneW = bw
    sceneH = bh
    sceneDpr = dpr
    sceneDirty = true
  }

  if (sceneDirty) {
    sceneDirty = false
    const sctx = sceneCanvas.getContext('2d')
    if (sctx) {
      sctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      if (isInstrumentalStem.value) {
        cachedComparing = false
        cachedStretchSents = new Set<number>()
        drawMidiPianoRoll(sctx, w, contentH, left, t0, t1)
      } else {
        paintVocalScene(sctx, w, h, left, lyricH, contentH, t0, t1)
      }
    }
  }

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.drawImage(sceneCanvas, 0, 0, w, contentH)
  if (isInstrumentalStem.value) {
    drawActiveMidiOverlay(ctx, w, contentH, left, t0, t1)
  }
  drawBottomLyricsAndPlayhead(ctx, w, h, left, lyricH, t0, t1, cachedComparing, cachedStretchSents)
}

function paintVocalScene(
  paint: CanvasRenderingContext2D,
  w: number,
  h: number,
  left: number,
  lyricH: number,
  contentH: number,
  t0: number,
  t1: number,
) {
  const songData = song.song!
  const lyricSentences = song.sentencesForVariant(player.variant)
  const split = player.viewLayer === 'both'
  const showF0 = player.viewLayer !== 'mel'
  const showMel = player.viewLayer !== 'f0'
  const gap = split ? 8 : 0
  const melH = showMel ? (split ? Math.floor(contentH * 0.4) : contentH) : 0
  const f0H = showF0 ? (split ? contentH - melH - gap : contentH) : 0
  const melTop = 0
  const f0Top = showF0 ? (split ? melH + gap : 0) : 0
  const f0Bottom = f0Top + f0H

  paint.fillStyle = '#fbfaff'
  paint.fillRect(0, 0, w, contentH)
  if (showMel) {
    paint.fillStyle = '#0d0f14'
    paint.fillRect(0, melTop, w, melH)
  }

  const mel = songData.mel
  const origSents = songData.sentences
  const fixedSents = songData.sentencesFixed
  const warpOn = player.variant === 'fixed' && Boolean(fixedSents?.length)
  const origHopSec = songData.f0Orig.hopSec
  // 包络按自身帧数铺时间，和顶栏 minimap / audio.wav 一致。
  // 不能用 f0.length：RMVPE 网格有 300s 上限，超长歌 F0 更短，背景会整体提前。
  const origWfDur = Math.max(1e-6, songData.waveform.length * origHopSec)
  const toOrig = viewToOriginalTime.value

  function sampleWave(t: number) {
    const wf = songData.waveform
    if (!wf.length) return 0
    const u = (toOrig(t) / origWfDur) * (wf.length - 1)
    const i = Math.max(0, Math.min(wf.length - 2, Math.floor(u)))
    const f = u - i
    return wf[i]! * (1 - f) + wf[i + 1]! * f
  }

  function yMidi(midi: number) {
    const span = player.midiMax - player.midiMin
    return f0Bottom - 8 - ((midi - player.midiMin) / span) * Math.max(1, f0H - 16)
  }

  if (showMel && mel && melH > 0) {
    const hop = mel.hopSec
    const nMels = mel.nMels
    const plotW = Math.max(1, Math.floor(w - left))
    const melFixed = songData.melFixed
    const melComparing =
      player.variant === 'fixed' &&
      (song.issues.some((i) => i.fixed) ||
        Boolean(melFixed?.regions?.length) ||
        song.editedRegions.length > 0 ||
        song.hasVocalEdits)
    const audioRanges = melComparing
      ? (melFixed?.regions?.length
          ? melFixed.regions
          : song.editedRegions.length
            ? song.editedRegions
            : song.issues
                .filter((i) => i.fixed && (i.category === 'timbre' || i.category === 'rhythm'))
                .map((i) => {
                  const r = issueTimes(i)
                  return [r.start, r.end] as [number, number]
                }))
      : []

    if (!melCanvas) melCanvas = document.createElement('canvas')
    if (melCanvas.width !== plotW || melCanvas.height !== nMels) {
      melCanvas.width = plotW
      melCanvas.height = nMels
      melImgData = null
    }
    const mctx = melCanvas.getContext('2d')
    if (mctx) {
      if (!melImgData || melImgData.width !== plotW || melImgData.height !== nMels) {
        melImgData = mctx.createImageData(plotW, nMels)
      }
      const px = melImgData.data
      px.fill(0)
      const colsOrig = mel.cols
      const u8Orig = mel.u8
      const colsFix = melFixed?.cols ?? 0
      const u8Fix = melFixed?.u8
      const invPxPerSec = 1 / Math.max(1e-6, player.pxPerSec)
      const patchedFlags = new Uint8Array(plotW)

      for (let x = 0; x < plotW; x++) {
        const t = t0 + x * invPxPerSec
        if (t < 0) continue
        const iOrig = Math.floor(toOrig(t) / hop)
        if (iOrig < 0 || iOrig >= colsOrig) continue
        let useFix = false
        let iFix = 0
        if (u8Fix && audioRanges.length) {
          for (let r = 0; r < audioRanges.length; r++) {
            const rng = audioRanges[r]!
            if (t >= rng[0] && t <= rng[1]) {
              iFix = Math.floor(t / hop)
              if (iFix >= 0 && iFix < colsFix) useFix = true
              break
            }
          }
        }
        if (useFix) patchedFlags[x] = 1
        const thresh = useFix ? 5 : 20
        for (let b = 0; b < nMels; b++) {
          const v = useFix ? u8Fix![b * colsFix + iFix]! : u8Orig[b * colsOrig + iOrig]!
          if (v < thresh) continue
          const row = nMels - 1 - b
          const off = (row * plotW + x) * 4
          px[off] = MAGMA_R[v]!
          px[off + 1] = MAGMA_G[v]!
          px[off + 2] = MAGMA_B[v]!
          px[off + 3] = 255
        }
      }
      mctx.putImageData(melImgData, 0, 0)
      paint.imageSmoothingEnabled = false
      paint.drawImage(melCanvas, left, melTop, plotW, melH)
      paint.imageSmoothingEnabled = true

      if (audioRanges.length) {
        paint.fillStyle = 'rgba(52,211,153,0.22)'
        let runStart = -1
        for (let x = 0; x <= plotW; x++) {
          const on = x < plotW && patchedFlags[x] === 1
          if (on && runStart < 0) runStart = x
          else if (!on && runStart >= 0) {
            paint.fillRect(left + runStart, melTop, x - runStart, 3)
            runStart = -1
          }
        }
      }
    }
    paint.fillStyle = '#9aa1b5'
    paint.font = '11px sans-serif'
    paint.textAlign = 'left'
    paint.fillText(melComparing && audioRanges.length ? 'Mel  绿条=已重算修过的列' : 'Mel', 8, melTop + 14)
  }

  if (showF0) {
    const wf = songData.waveform
    if (wf.length) {
      const midY = f0Top + f0H * 0.5
      const amp = Math.max(8, f0H * 0.46)
      paint.save()
      paint.beginPath()
      paint.rect(left, f0Top, Math.max(0, w - left), f0H)
      paint.clip()
      const sen = song.displayGroupFor(player.selectedSentence)
      if (sen) {
        const sx0 = xOf(sen.start, left)
        const sx1 = xOf(sen.end, left)
        paint.fillStyle = 'rgba(102, 86, 189, 0.07)'
        paint.fillRect(sx0, f0Top, Math.max(2, sx1 - sx0), f0H)
      }
      paint.beginPath()
      const xL = left
      const xR = w
      const amps = new Float32Array(xR - xL + 1)
      for (let x = xL; x <= xR; x++) {
        const t = player.viewStart + (x - left) / player.pxPerSec
        amps[x - xL] = sampleWave(t)
      }
      for (let x = xL; x <= xR; x++) {
        const y = midY - amps[x - xL]! * amp
        if (x === xL) paint.moveTo(x, y)
        else paint.lineTo(x, y)
      }
      for (let x = xR; x >= xL; x--) {
        paint.lineTo(x, midY + amps[x - xL]! * amp)
      }
      paint.closePath()
      paint.fillStyle = 'rgba(100, 85, 190, 0.16)'
      paint.fill()
      paint.restore()
    }
    const semiPx = Math.max(1, f0H - 16) / Math.max(1e-6, player.midiMax - player.midiMin)
    const showNaturals = semiPx >= 13
    const showSharps = semiPx >= 20
    const showCents = semiPx >= 34
    for (let m = Math.floor(player.midiMin); m <= player.midiMax; m++) {
      const y = yMidi(m)
      if (y < f0Top + 2 || y > f0Bottom - 2) continue
      const pc = ((m % 12) + 12) % 12
      const isC = pc === 0
      const isNatural = pc === 0 || pc === 2 || pc === 4 || pc === 5 || pc === 7 || pc === 9 || pc === 11
      paint.strokeStyle = isC ? 'rgba(58, 48, 104, 0.16)' : isNatural ? 'rgba(58, 48, 104, 0.07)' : 'rgba(58, 48, 104, 0.04)'
      paint.lineWidth = isC ? 1.2 : 1
      paint.beginPath()
      paint.moveTo(left, y)
      paint.lineTo(w, y)
      paint.stroke()
      if (showCents && m < player.midiMax) {
        const yHalf = yMidi(m + 0.5)
        if (yHalf > f0Top + 2 && yHalf < f0Bottom - 2) {
          paint.strokeStyle = 'rgba(58, 48, 104, 0.03)'
          paint.lineWidth = 1
          paint.setLineDash([3, 4])
          paint.beginPath()
          paint.moveTo(left, yHalf)
          paint.lineTo(w, yHalf)
          paint.stroke()
          paint.setLineDash([])
        }
      }
      const label = isC || (showNaturals && isNatural) || showSharps
      if (label) {
        paint.fillStyle = isC ? '#394360' : '#616783'
        paint.font = `${isC ? 11 : 10}px sans-serif`
        paint.textAlign = 'left'
        paint.fillText(`${NAMES[pc]}${Math.floor(m / 12) - 1}`, 8, y + 3)
      }
    }
    if (split) {
      paint.fillStyle = '#616783'
      paint.font = '11px sans-serif'
      paint.textAlign = 'left'
      paint.fillText('F0', 8, f0Top + 14)
    }
  }

  if (split) {
    paint.strokeStyle = 'rgba(58, 48, 104, 0.2)'
    paint.lineWidth = 1
    paint.beginPath()
    paint.moveTo(0, f0Top - gap / 2)
    paint.lineTo(w, f0Top - gap / 2)
    paint.stroke()
  }

  for (let t = Math.floor(t0); t <= t1; t++) {
    const x = xOf(t, left)
    paint.strokeStyle = t % 4 === 0 ? 'rgba(58, 48, 104, 0.12)' : 'rgba(58, 48, 104, 0.05)'
    paint.beginPath()
    paint.moveTo(x, 0)
    paint.lineTo(x, h - lyricH)
    paint.stroke()
  }

  const origHz = songData.f0Orig.hz
  const origHop = songData.f0Orig.hopSec
  const fixedHz = songData.f0Fixed.hz
  const fixedHop = songData.f0Fixed.hopSec
  const anyFixed = song.issues.some((i) => i.fixed)
  const stretchSents = new Set<number>()
  const stretchFixedRanges: Array<[number, number]> = []
  const sentenceTempoFixed = new Set(
    song.issues.filter((i) => i.fixed && isSentenceTempo(i)).map((i) => i.sentenceIndex),
  )
  if (player.variant === 'fixed' && songData.sentencesFixed?.length) {
    const nSent = Math.min(songData.sentences.length, songData.sentencesFixed.length)
    for (let si = 0; si < nSent; si++) {
      const origS = songData.sentences[si]!
      const fixedS = songData.sentencesFixed[si]!
      if (!sentenceWasStretched(origS.words, fixedS.words)) continue
      stretchSents.add(origS.index)
      if (sentenceTempoFixed.has(origS.index)) {
        stretchFixedRanges.push([fixedS.start, fixedS.end])
      } else {
        stretchFixedRanges.push(...wordStretchRanges(origS.words, fixedS.words))
      }
    }
  }
  const fixedIssueF0Ranges: Array<[number, number]> = []
  if (player.variant === 'fixed') {
    for (const iss of song.issues) {
      if (!iss.fixed || isRhythmCaption(iss)) continue
      if (issueLayer(iss) !== 'f0') continue
      const mapped = issueTimes(iss)
      fixedIssueF0Ranges.push([mapped.start, mapped.end])
    }
  }
  const editedF0Ranges = mergeTimeRanges([
    ...song.editedRegions,
    ...stretchFixedRanges,
    ...fixedIssueF0Ranges,
    ...f0DiffRanges.value,
  ])
  const anyEdited = anyFixed || song.hasVocalEdits || editedF0Ranges.length > 0
  const comparing = anyEdited && player.variant === 'fixed'
  const workHz = comparing && fixedHz.length ? fixedHz : origHz
  const workHop = comparing && fixedHz.length ? fixedHop : origHop
  const pxPerSemi = Math.max(1, f0H - 16) / Math.max(1e-6, player.midiMax - player.midiMin)

  function energyAt(t: number) {
    return Math.max(0, sampleWave(t))
  }

  function issueLayer(iss: { category: string; layer?: string }) {
    return iss.layer || ({ pitch: 'f0', technique: 'f0', timbre: 'mel', rhythm: 'time' }[iss.category] ?? 'f0')
  }

  function voicedMid(
    hz: Float32Array,
    hop: number,
    start: number,
    end: number,
  ): { t: number; midi: number; ratio: number; n: number; lo: number; hi: number } | null {
    const i0 = Math.max(0, Math.floor(start / hop))
    const i1 = Math.min(hz.length - 1, Math.ceil(end / hop))
    const voiced: number[] = []
    let lo = 128
    let hi = 0
    const frameCount = i1 - i0 + 1
    for (let i = i0; i <= i1; i++) {
      const m = hzToMidi(hz[i]!)
      if (!Number.isFinite(m)) continue
      voiced.push(i)
      if (m < lo) lo = m
      if (m > hi) hi = m
    }
    // 滑音过渡常只有 40–90ms（约 4–8 帧），固定要求 6 帧会把短滑音全部滤掉。
    const minVoiced = Math.min(6, Math.max(2, frameCount))
    if (voiced.length < minVoiced) return null
    const mid = voiced[Math.floor(voiced.length / 2)]!
    return {
      t: mid * hop,
      midi: hzToMidi(hz[mid]!)!,
      ratio: voiced.length / Math.max(1, i1 - i0 + 1),
      n: voiced.length,
      lo,
      hi,
    }
  }

  function strokeAlongF0(
    hz: Float32Array,
    hop: number,
    start: number,
    end: number,
    color: string,
    width: number,
    alpha: number,
    dash?: number[],
    srcOf?: (t: number) => number,
  ) {
    const maxGap = Math.max(1, Math.round(0.04 / hop))
    paint.save()
    paint.lineJoin = 'round'
    paint.lineCap = 'round'
    paint.strokeStyle = color
    paint.globalAlpha = alpha
    paint.lineWidth = width
    if (dash) paint.setLineDash(dash)
    paint.beginPath()
    let started = false
    let lastVoiced = -999
    const srcT = srcOf ?? ((t: number) => t)
    const i0 = Math.max(0, Math.floor(start / hop))
    const i1 = Math.max(i0, Math.ceil(end / hop))
    for (let k = i0; k <= i1; k++) {
      const t = k * hop
      const i = Math.max(0, Math.min(hz.length - 1, Math.round(srcT(t) / hop)))
      const midi = hzToMidi(hz[i]!)
      if (!Number.isFinite(midi)) {
        if (started && k - lastVoiced > maxGap) started = false
        continue
      }
      const x = xOf(t, left)
      const y = yMidi(midi)
      if (!started) {
        paint.moveTo(x, y)
        started = true
      } else paint.lineTo(x, y)
      lastVoiced = k
    }
    paint.stroke()
    paint.restore()
  }

  function noteBlobs(hz: Float32Array, hop: number) {
    const words = cachedTimedWords.value
    const raw = buildNoteBlobs(hz, hop, t0 - 0.08, t1 + 0.08, words)
    const gapT = Math.max(0.028, 8 / player.pxPerSec)
    for (let i = 0; i < raw.length - 1; i++) {
      const a = raw[i]!
      const b = raw[i + 1]!
      if (b.start - a.end >= gapT) continue
      const mid = (a.end + b.start) / 2
      a.end = Math.min(a.end, mid - gapT / 2)
      b.start = Math.max(b.start, mid + gapT / 2)
    }
    return raw.filter((n) => n.end - n.start >= 0.04)
  }

  function drawEnergyBlobs() {
    const maxHalf = Math.max(8, (split ? 0.7 : 0.88) * pxPerSemi)
    const step = Math.min(origHop, 1 / Math.max(40, player.pxPerSec))
    const cap = 0.008
    paint.save()
    paint.beginPath()
    paint.rect(left, f0Top, w - left, f0H)
    paint.clip()
    for (const note of noteBlobs(workHz, workHop)) {
      const a = Math.max(note.start, t0 - 0.03)
      const b = Math.min(note.end, t1 + 0.03)
      if (b - a < 0.03) continue
      const y = yMidi(note.midi)
      const top: number[] = []
      const bot: number[] = []
      const xs: number[] = []
      let peak = 2
      for (let t = a; t <= b + 1e-6; t += step) {
        const tt = Math.min(t, b)
        const edge = Math.min(1, (tt - note.start) / cap, (note.end - tt) / cap)
        const round = 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0, Math.min(1, edge)))
        const half = Math.max(1.2, energyAt(tt) * maxHalf) * (0.7 + 0.3 * round)
        if (half > peak) peak = half
        xs.push(xOf(tt, left))
        top.push(y - half)
        bot.push(y + half)
      }
      if (xs.length < 2) continue
      paint.beginPath()
      paint.moveTo(xs[0]!, top[0]!)
      for (let k = 1; k < xs.length; k++) paint.lineTo(xs[k]!, top[k]!)
      for (let k = xs.length - 1; k >= 0; k--) paint.lineTo(xs[k]!, bot[k]!)
      paint.closePath()
      const g = paint.createLinearGradient(0, y - peak, 0, y + peak)
      g.addColorStop(0, 'rgba(79, 59, 166, 0.18)')
      g.addColorStop(0.22, 'rgba(120, 90, 211, 0.38)')
      g.addColorStop(0.5, 'rgba(204, 190, 249, 0.83)')
      g.addColorStop(0.78, 'rgba(120, 90, 211, 0.38)')
      g.addColorStop(1, 'rgba(79, 59, 166, 0.18)')
      paint.fillStyle = g
      paint.fill()
      paint.strokeStyle = 'rgba(110, 89, 196, 0.48)'
      paint.lineWidth = 1
      paint.stroke()
    }
    paint.restore()
  }

  function fillBetweenF0(
    a: Float32Array,
    aHop: number,
    b: Float32Array,
    bHop: number,
    start: number,
    end: number,
    fill: string,
    srcOf?: (t: number) => number,
  ) {
    if (!a.length || !b.length) return
    const i0 = Math.max(0, Math.floor(start / aHop))
    const i1 = Math.min(a.length - 1, Math.ceil(end / aHop))
    const srcT = srcOf ?? ((t: number) => t)
    const maxGap = Math.max(1, Math.round(0.04 / aHop))
    let top: Array<{ x: number; y: number }> = []
    let bot: Array<{ x: number; y: number }> = []
    let lastIdx = -999

    const flush = () => {
      if (top.length < 2) {
        top = []
        bot = []
        return
      }
      paint.beginPath()
      paint.moveTo(top[0]!.x, top[0]!.y)
      for (const p of top) paint.lineTo(p.x, p.y)
      for (let k = bot.length - 1; k >= 0; k--) paint.lineTo(bot[k]!.x, bot[k]!.y)
      paint.closePath()
      paint.fillStyle = fill
      paint.fill()
      top = []
      bot = []
    }

    for (let i = i0; i <= i1; i++) {
      const t = i * aHop
      const ma = hzToMidi(a[i]!)
      const bi = Math.max(0, Math.min(b.length - 1, Math.round(srcT(t) / bHop)))
      const mb = hzToMidi(b[bi]!)
      if (!Number.isFinite(ma) || !Number.isFinite(mb) || Math.abs(ma - mb) > 24) {
        if (top.length && i - lastIdx > maxGap) flush()
        continue
      }
      top.push({ x: xOf(t, left), y: yMidi(ma) })
      bot.push({ x: xOf(t, left), y: yMidi(mb) })
      lastIdx = i
    }
    flush()
  }

  function drawVArrow(x: number, y0: number, y1: number, color: string, label: string) {
    if (!Number.isFinite(y0) || !Number.isFinite(y1) || Math.abs(y1 - y0) < 4) return
    paint.strokeStyle = color
    paint.fillStyle = color
    paint.lineWidth = 2
    paint.beginPath()
    paint.moveTo(x, y0)
    paint.lineTo(x, y1)
    paint.stroke()
    const dir = y1 > y0 ? 1 : -1
    paint.beginPath()
    paint.moveTo(x, y1)
    paint.lineTo(x - 5, y1 - 8 * dir)
    paint.lineTo(x + 5, y1 - 8 * dir)
    paint.closePath()
    paint.fill()
    paint.font = '11px sans-serif'
    paint.textAlign = 'left'
    paint.fillText(label, x + 8, (y0 + y1) / 2 + 4)
  }

  if (player.loopOn) {
    const lx0 = xOf(player.loopStart, left)
    const lx1 = xOf(player.loopEnd, left)
    paint.fillStyle = 'rgba(251,191,36,0.07)'
    paint.fillRect(lx0, 0, Math.max(2, lx1 - lx0), h - lyricH)
    paint.strokeStyle = 'rgba(251,191,36,0.55)'
    paint.lineWidth = 1
    paint.setLineDash([4, 3])
    paint.beginPath()
    paint.moveTo(lx0, 0)
    paint.lineTo(lx0, h - lyricH)
    paint.moveTo(lx1, 0)
    paint.lineTo(lx1, h - lyricH)
    paint.stroke()
    paint.setLineDash([])
  }
  function drawDetectedNotes() {
    const notes = songData.notes
    if (!notes.length || f0H <= 0) return
    const toViewTime = originalToViewTime.value
    paint.save()
    paint.beginPath()
    paint.rect(left, f0Top, w - left, f0H)
    paint.clip()
    paint.font = '10px "PingFang SC","Microsoft YaHei",sans-serif'
    paint.textBaseline = 'middle'
    paint.textAlign = 'left'
    for (const note of notes) {
      if (!Number.isFinite(note.midi) || note.end <= note.start) continue
      const start = Math.max(t0, toViewTime(note.start))
      const end = Math.min(t1, toViewTime(note.end))
      if (end <= start || note.midi < player.midiMin || note.midi > player.midiMax) continue
      const x = xOf(start, left)
      const y = yMidi(note.midi)
      const width = Math.max(1, xOf(end, left) - x)
      const height = Math.max(8, Math.min(16, pxPerSemi * 1.45))
      paint.beginPath()
      if (typeof paint.roundRect === 'function') paint.roundRect(x, y - height / 2, width, height, 3)
      else paint.rect(x, y - height / 2, width, height)
      paint.fillStyle = 'rgba(119, 95, 213, .24)'
      paint.fill()
      paint.strokeStyle = 'rgba(98, 81, 188, .70)'
      paint.lineWidth = 1
      paint.stroke()
      if (width >= 32) {
        const pitch = Math.round(note.midi)
        paint.fillStyle = '#343479'
        paint.fillText(NAMES[((pitch % 12) + 12) % 12] + String(Math.floor(pitch / 12) - 1), x + 5, y)
      }
    }
    paint.restore()
  }
  if (showF0) {
    drawEnergyBlobs()
    drawDetectedNotes()
    if (comparing) {
      const view0 = t0 - 0.05
      const view1 = t1 + 0.05

      // 1) 编辑片段高亮底带与顶部绿条提示
      paint.save()
      paint.beginPath()
      paint.rect(left, f0Top, Math.max(0, w - left), f0H)
      paint.clip()
      for (const [a, b] of editedF0Ranges) {
        const s = Math.max(a, view0)
        const e = Math.min(b, view1)
        if (e <= s) continue
        const x1 = xOf(s, left)
        const x2 = xOf(e, left)
        paint.fillStyle = 'rgba(21, 128, 61, 0.06)'
        paint.fillRect(x1, f0Top, Math.max(2, x2 - x1), f0H)
        paint.fillStyle = 'rgba(21, 128, 61, 0.55)'
        paint.fillRect(x1, f0Top, Math.max(2, x2 - x1), 3)
        paint.strokeStyle = 'rgba(21, 128, 61, 0.30)'
        paint.lineWidth = 1
        paint.setLineDash([3, 3])
        if (a >= view0 && a <= view1) {
          const xa = xOf(a, left)
          paint.beginPath()
          paint.moveTo(xa, f0Top)
          paint.lineTo(xa, f0Bottom)
          paint.stroke()
        }
        if (b >= view0 && b <= view1) {
          const xb = xOf(b, left)
          paint.beginPath()
          paint.moveTo(xb, f0Top)
          paint.lineTo(xb, f0Bottom)
          paint.stroke()
        }
        paint.setLineDash([])
      }
      paint.restore()

      // 2) 未修改区间画原曲线（橙实线）
      for (const [a, b] of complementRanges(view0, view1, editedF0Ranges)) {
        if (fixedHz.length) {
          strokeAlongF0(fixedHz, fixedHop, a, b, '#a85b2a', 1.7, 0.92)
        } else {
          strokeAlongF0(origHz, origHop, a, b, '#a85b2a', 1.7, 0.92, undefined, toOrig)
        }
      }

      // 3) 编辑片段内同屏对比：差值带 + 改前橙虚线 + 改后绿实线
      for (const [a, b] of editedF0Ranges) {
        const s = Math.max(a, view0)
        const e = Math.min(b, view1)
        if (e <= s) continue
        if (fixedHz.length) {
          fillBetweenF0(fixedHz, fixedHop, origHz, origHop, s, e, 'rgba(21, 128, 61, 0.14)', toOrig)
        }
        strokeAlongF0(origHz, origHop, s, e, '#d97706', 1.7, 0.82, [5, 3], toOrig)
        if (fixedHz.length) {
          strokeAlongF0(fixedHz, fixedHop, s, e, '#15803d', 2.3, 0.98)
        }
      }

      // 4) 左上角对比图例
      const ly = f0Top + (split ? 24 : 14)
      let lx = left + 8
      paint.save()
      paint.font = '11px "PingFang SC","Noto Sans CJK SC",sans-serif'
      paint.textAlign = 'left'
      paint.textBaseline = 'middle'

      paint.strokeStyle = '#d97706'
      paint.lineWidth = 1.7
      paint.setLineDash([4, 2])
      paint.beginPath()
      paint.moveTo(lx, ly)
      paint.lineTo(lx + 16, ly)
      paint.stroke()
      paint.setLineDash([])
      paint.fillStyle = '#b45309'
      paint.fillText('改前 F0', lx + 20, ly)
      lx += 72

      paint.strokeStyle = '#15803d'
      paint.lineWidth = 2.3
      paint.beginPath()
      paint.moveTo(lx, ly)
      paint.lineTo(lx + 16, ly)
      paint.stroke()
      paint.fillStyle = '#15803d'
      paint.fillText('改后 F0', lx + 20, ly)
      lx += 72

      paint.strokeStyle = '#a85b2a'
      paint.lineWidth = 1.7
      paint.beginPath()
      paint.moveTo(lx, ly)
      paint.lineTo(lx + 14, ly)
      paint.stroke()
      paint.fillStyle = '#a85b2a'
      paint.fillText('未改片段', lx + 18, ly)
      paint.restore()
    } else {
      strokeAlongF0(
        workHz,
        workHop,
        t0 - 0.05,
        t1 + 0.05,
        '#c42352',
        1.5,
        0.95,
        undefined,
        warpOn && workHz === origHz ? toOrig : undefined,
      )
    }
  }

  const pps = player.pxPerSec
  const showIssueLabels = pps >= ISSUE_LABEL_MIN_PX
  const showIssueBodies = pps >= ISSUE_DRAW_MIN_PX

  for (const iss of song.issues) {
    if (!issueVisible(iss)) continue
    const selected = player.selectedIssueId === iss.id
    if (!showIssueBodies && !selected) continue
    const { start: tStart, end: tEnd } = issueTimes(iss)
    if (tEnd < t0 || tStart > t1) continue
    const layer = issueLayer(iss)
    if (layer === 'f0' && !showF0) continue
    if (layer === 'mel' && !showMel) continue
    const x = xOf(tStart, left)
    const x2 = xOf(tEnd, left)
    const boxW = Math.max(8, x2 - x)
    const drawTextAndArrow = showIssueLabels || selected
    const color = issueColor(iss)
    const techDash =
      iss.type === '颤音不平稳'
        ? [4, 3]
        : iss.type === '长音'
          ? [6, 2]
          : iss.type === '滑音不流畅'
            ? [12, 5]
            : iss.type === '长音楼梯'
              ? [3, 3]
              : iss.category === 'technique'
                ? [2, 3]
                : undefined

    if (layer === 'f0') {
      const span = voicedMid(workHz, workHop, tStart, tEnd)
      if (!span || span.ratio < 0.35) continue
      const blobW = Math.max(2.4, 0.22 * pxPerSemi)
      if (!iss.fixed) {
        strokeAlongF0(workHz, workHop, tStart, tEnd, color, blobW + (selected ? 1.2 : 0.4), selected ? 0.38 : 0.22)
        strokeAlongF0(workHz, workHop, tStart, tEnd, selected ? '#302956' : color, Math.max(1.6, blobW * 0.35), 0.95, techDash)
      }
      const midX = xOf(span.t, left)
      const midY = yMidi(span.midi)
      if (iss.fixed && !comparing) {
        continue
      }
      if (iss.type === '半音纠错' || iss.type === '音高偏离') {
        const destMidi = iss.fixed
          ? hzToMidi(fixedHz[Math.max(0, Math.min(fixedHz.length - 1, Math.round(span.t / fixedHop)))]!)
          : span.midi + (iss.value || 0) / 100
        paint.beginPath()
        paint.arc(midX, midY, 3.5, 0, Math.PI * 2)
        paint.strokeStyle = '#a85b2a'
        paint.lineWidth = 2
        paint.stroke()
        if (iss.fixed && Number.isFinite(destMidi)) {
          paint.beginPath()
          paint.arc(midX, yMidi(destMidi), 3.5, 0, Math.PI * 2)
          paint.strokeStyle = '#23785f'
          paint.lineWidth = 2
          paint.stroke()
        }
        if (drawTextAndArrow && Number.isFinite(destMidi)) {
          drawVArrow(midX + 10, midY, yMidi(destMidi), iss.fixed ? '#23785f' : color, `${iss.value >= 0 ? '+' : ''}${Math.round(iss.value)}¢`)
        }
      } else if (drawTextAndArrow) {
        paint.fillStyle = iss.fixed ? '#23785f' : color
        paint.font = '11px sans-serif'
        paint.textAlign = 'left'
        const label =
          iss.type === '长音楼梯'
            ? iss.fixed
              ? `长音楼梯 ${Math.round(iss.value)}级 ✓`
              : `长音楼梯 ${Math.round(iss.value)}级`
            : iss.fixed
              ? `${iss.type} ✓`
              : iss.type
        paint.fillText(label, xOf(tStart, left) + 4, Math.max(f0Top + 12, yMidi(span.hi) - 6))
      }
      continue
    }

    if (layer === 'time' || iss.category === 'rhythm') {
      if (isRhythmCaption(iss)) continue
      const rx = xOf(tStart, left)
      const rx2 = xOf(tEnd, left)
      const rw = Math.max(8, rx2 - rx)
      const y = h - lyricH
      const rDetails = resolveRhythmDetails(iss, {
        variant: player.variant === 'fixed' ? 'fixed' : 'orig',
        mapOrigToView: originalToViewTime.value,
      })
      paint.fillStyle = hexAlpha(color, iss.fixed ? 0.12 : rDetails.isEstimated ? 0.16 : 0.28)
      paint.fillRect(rx, y - 22, rw, 22)
      paint.strokeStyle = selected ? '#302956' : color
      if (rDetails.isEstimated && !selected) paint.setLineDash([3, 2])
      paint.strokeRect(rx, y - 22, rw, 22)
      paint.setLineDash([])
      const shift = -(iss.value || 0) / 1000
      const xFrom = xOf(tStart, left)
      const targetT = rDetails.targetStartView ?? tStart + shift
      const markTo = xOf(targetT, left)
      paint.strokeStyle = color
      paint.lineWidth = 2
      paint.beginPath()
      paint.moveTo(xFrom, y - 11)
      paint.lineTo(markTo, y - 11)
      paint.stroke()
      if (drawTextAndArrow) {
        paint.fillStyle = color
        paint.font = '11px sans-serif'
        paint.textAlign = 'center'
        const prefix = rDetails.isEstimated ? '估 ' : ''
        paint.fillText(
          `${iss.fixed ? '✓ ' : ''}${prefix}${iss.value >= 0 ? '+' : ''}${Math.round(iss.value)}ms`,
          (xFrom + markTo) / 2,
          y - 26,
        )
      }
      continue
    }

    let y = melTop + 6
    let bh = Math.max(14, melH - 12)
    if (iss.type === '齿音爆破') {
      y = melTop + 6
      bh = Math.max(12, melH * 0.38)
    }
    paint.fillStyle = hexAlpha(color, iss.fixed ? 0.12 : 0.22)
    paint.fillRect(x, y, boxW, bh)
    paint.strokeStyle = selected ? '#302956' : color
    paint.setLineDash([4, 3])
    paint.strokeRect(x, y, boxW, bh)
    paint.setLineDash([])
    if (drawTextAndArrow) {
      paint.font = '11px sans-serif'
      paint.textAlign = 'left'
      const caption = iss.fixed ? iss.type + ' ✓' : iss.type
      const labelY = Math.max(melTop + 14, y + 14)
      paint.save()
      paint.lineWidth = 2
      paint.strokeStyle = '#0d0f14'
      paint.strokeText(caption, x + 4, labelY)
      paint.fillStyle = '#f1edf7'
      paint.fillText(caption, x + 4, labelY)
      paint.restore()
    }
  }

  cachedComparing = comparing
  cachedStretchSents = stretchSents
  if (pps >= WORD_DETAIL_MIN_PX && comparing && songData.sentencesFixed?.length) {
    const bandTop = h - lyricH - 20
    const bandBot = h - lyricH
    let labeled = false
    const nSent = Math.min(songData.sentences.length, songData.sentencesFixed.length)
    for (let si = 0; si < nSent; si++) {
      const fixedSent = songData.sentencesFixed[si]
      if (fixedSent && (fixedSent.end < t0 - 0.5 || fixedSent.start > t1 + 0.5)) continue
      const ow = songData.sentences[si]?.words ?? []
      const fw = fixedSent?.words ?? []
      const nWord = Math.min(ow.length, fw.length)
      for (let wi = 0; wi < nWord; wi++) {
        const a = ow[wi]!
        const b = fw[wi]!
        const dDur = wordDurationDelta(a, b)
        if (Math.abs(dDur) < 0.008) continue
        const ghostEnd = b.start + (a.end - a.start)
        const ox1 = xOf(b.start, left)
        const ox2 = xOf(ghostEnd, left)
        const nx1 = xOf(b.start, left)
        const nx2 = xOf(b.end, left)
        if (Math.max(ox2, nx2) < left || Math.min(ox1, nx1) > w) continue
        const grew = dDur > 0
        paint.beginPath()
        paint.moveTo(ox1, bandTop)
        paint.lineTo(ox2, bandTop)
        paint.lineTo(nx2, bandBot)
        paint.lineTo(nx1, bandBot)
        paint.closePath()
        paint.fillStyle = grew ? 'rgba(52,211,153,0.22)' : 'rgba(250,204,21,0.22)'
        paint.fill()
        paint.strokeStyle = grew ? 'rgba(35,120,95,0.75)' : 'rgba(160,112,32,0.75)'
        paint.lineWidth = 1
        paint.stroke()
        paint.setLineDash([3, 2])
        paint.beginPath()
        paint.moveTo(ox1, bandTop)
        paint.lineTo(ox2, bandTop)
        paint.stroke()
        paint.setLineDash([])
        const dms = Math.round(dDur * 1000)
        const tag = `${dms > 0 ? '+' : ''}${dms}ms`
        paint.fillStyle = grew ? '#257259' : '#875719'
        paint.font = '10px sans-serif'
        paint.textAlign = 'center'
        paint.textBaseline = 'middle'
        paint.fillText(tag, (nx1 + nx2) / 2, bandTop + 10)
        labeled = true
      }
    }
    if (labeled) {
      paint.textAlign = 'left'
      paint.textBaseline = 'alphabetic'
      paint.fillStyle = '#616783'
      paint.font = '10px sans-serif'
      paint.fillText('只标拉长/压短；整段平移不画', left + 8, bandTop - 4)
    }
  }
}


function timeAtClientX(clientX: number, canvasRect: DOMRect) {
  const plotX = Math.max(0, Math.min(player.viewWidthPx, clientX - canvasRect.left - AXIS_GUTTER))
  return player.viewStart + plotX / player.pxPerSec
}

function isInLyricLane(clientY: number, canvasRect: DOMRect) {
  return clientY - canvasRect.top >= canvasRect.height - LYRIC_LANE_H
}

const cachedTimedWords = computed<TimedWordRef[]>(() => {
  const sents = song.sentencesForVariant(player.variant)
  const out: TimedWordRef[] = []
  for (let sp = 0; sp < sents.length; sp++) {
    const s = sents[sp]!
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
})

function snapMidiTime(t: number, altFree = false): number {
  if (altFree) return Math.max(0, Number(t.toFixed(4)))
  const bpm = song.song?.bpm || 120
  const grid = 15 / Math.max(30, bpm) // 1/4 拍（十六分音符）网格
  if (grid * player.pxPerSec < 8) return Math.max(0, Number(t.toFixed(4)))
  return Math.max(0, Number((Math.round(t / grid) * grid).toFixed(4)))
}

function midiPitchAtClientY(clientY: number, rect: DOMRect, isDrum: boolean): number {
  const contentH = Math.max(40, rect.height - LYRIC_LANE_H)
  const localY = clientY - rect.top
  if (isDrum) {
    const padY = 18
    const usableH = Math.max(40, contentH - padY * 2)
    const laneH = usableH / DRUM_LANES.length
    const idx = Math.max(0, Math.min(DRUM_LANES.length - 1, Math.floor((localY - padY) / laneH)))
    return DRUM_LANES[idx]!.midi
  }
  const span = Math.max(1e-6, player.midiMax - player.midiMin)
  const raw = player.midiMin + ((contentH - 8 - localY) / Math.max(1, contentH - 16)) * span
  return Math.max(0, Math.min(127, Math.round(raw)))
}

function hitMidiNote(
  clientX: number,
  clientY: number,
  rect: DOMRect,
): { idx: number; kind: 'move' | 'resize'; note: MidiNote; isDrum: boolean; stemId: string } | null {
  if (!isInstrumentalStem.value || !props.midiEditMode || player.pointerMode === 'pan') return null
  const stem = activeStem.value
  const midiData = activeStemMidi.value
  if (!stem || !midiData) return null
  const contentH = rect.height - LYRIC_LANE_H
  const localY = clientY - rect.top
  const localX = clientX - rect.left
  if (localY < 0 || localY >= contentH || localX < AXIS_GUTTER) return null

  const isDrum = Boolean(midiData.is_drum || stem.kind.toLowerCase() === 'drums' || stem.kind.toLowerCase() === 'percussion')
  const notes = midiData.notes ?? []
  if (isDrum) {
    const padY = 18
    const usableH = Math.max(40, contentH - padY * 2)
    const laneH = usableH / DRUM_LANES.length
    const laneByMidi = new Map<number, number>()
    DRUM_LANES.forEach((lane, i) => laneByMidi.set(lane.midi, i))
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i]!
      if (n.end < player.viewStart || n.start > player.viewEnd) continue
      const laneIdx = laneByMidi.get(n.midi) ?? laneByMidi.get(38)!
      const yMid = padY + laneIdx * laneH + laneH / 2
      const x1 = xOf(n.start, AXIS_GUTTER)
      const x2 = x1 + Math.max(7, xOf(n.end, AXIS_GUTTER) - x1)
      const bh = Math.min(20, Math.max(10, laneH * 0.42))
      if (localX >= x1 - 2 && localX <= x2 + 4 && Math.abs(localY - yMid) <= bh / 2 + 3) {
        return { idx: i, kind: Math.abs(localX - x2) <= 5 ? 'resize' : 'move', note: n, isDrum: true, stemId: stem.id }
      }
    }
    return null
  }

  const span = Math.max(1e-6, player.midiMax - player.midiMin)
  const pxPerSemi = Math.max(1, contentH - 16) / span
  const yOfMidi = (m: number) => contentH - 8 - ((m - player.midiMin) / span) * Math.max(1, contentH - 16)
  const barH = Math.max(5, Math.min(18, pxPerSemi * 0.84))
  for (let i = notes.length - 1; i >= 0; i--) {
    const n = notes[i]!
    if (n.end < player.viewStart || n.start > player.viewEnd) continue
    const x1 = xOf(n.start, AXIS_GUTTER)
    const x2 = x1 + Math.max(4, xOf(n.end, AXIS_GUTTER) - x1)
    const yMid = yOfMidi(n.midi)
    if (localX >= x1 - 2 && localX <= x2 + 4 && Math.abs(localY - yMid) <= Math.max(5, barH / 2 + 2)) {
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

function hitWordEdge(
  clientX: number,
  clientY: number,
  canvasRect: DOMRect,
): { flatIdx: number; edge: 'start' | 'end'; word: TimedWordRef } | null {
  if (isInstrumentalStem.value || player.pointerMode === 'pan' || player.pxPerSec < WORD_DETAIL_MIN_PX) return null
  const localY = clientY - canvasRect.top
  const laneTop = canvasRect.height - LYRIC_LANE_H
  if (localY < laneTop + 2 || localY > laneTop + 34) return null
  const localX = clientX - canvasRect.left
  if (localX < AXIS_GUTTER - WORD_EDGE_HIT_PX) return null

  const words = cachedTimedWords.value
  let best: { flatIdx: number; edge: 'start' | 'end'; word: TimedWordRef; score: number } | null = null
  for (let i = 0; i < words.length; i++) {
    const w = words[i]!
    if (w.end < player.viewStart - 0.5 || w.start > player.viewEnd + 0.5) continue
    const x1 = xOf(w.start, AXIS_GUTTER)
    const x2 = xOf(w.end, AXIS_GUTTER)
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

function hitRhythmCaption(
  clientX: number,
  clientY: number,
  canvasRect: DOMRect,
): VisibleRhythmCaption | null {
  if (isInstrumentalStem.value || player.pointerMode === 'pan') return null
  const localY = clientY - canvasRect.top
  if (localY < canvasRect.height - 20 || localY > canvasRect.height) return null
  const localX = clientX - canvasRect.left
  if (localX < AXIS_GUTTER - 2) return null
  const pps = player.pxPerSec
  let best: { cap: VisibleRhythmCaption; dist: number } | null = null
  for (const cap of visibleRhythmCaptions.value) {
    if (cap.end < player.viewStart || cap.start > player.viewEnd) continue
    const visible =
      pps >= ISSUE_LABEL_MIN_PX ||
      player.selectedIssueId === cap.id ||
      hoveredRhythmIssueId.value === cap.id
    if (!visible) continue
    const rx = xOf(cap.start, AXIS_GUTTER)
    const rx2 = xOf(cap.end, AXIS_GUTTER)
    const boxW = Math.max(20, rx2 - rx)
    if (localX >= rx - 2 && localX <= rx + boxW + 2) {
      const dist = Math.abs(localX - (rx + boxW / 2))
      if (!best || dist < best.dist) best = { cap, dist }
    }
  }
  return best?.cap ?? null
}

function wordAtTime(t: number, preferNearest = false): TimedWordRef | null {
  const words = cachedTimedWords.value
  if (!words.length) return null
  // 先精确命中（给字块极小容差，便于点击窄字）
  const pad = Math.max(0.015, 4 / Math.max(1, player.pxPerSec))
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

function hitSelectionEdge(clientX: number, canvasRect: DOMRect): 'resize-start' | 'resize-end' | null {
  const sel = player.timelineSelection
  if (!sel || player.pointerMode === 'pan') return null
  const localX = clientX - canvasRect.left
  if (localX < AXIS_GUTTER - EDGE_HIT_PX) return null
  const startX = xOf(sel.start, AXIS_GUTTER)
  const endX = xOf(sel.end, AXIS_GUTTER)
  const dStart = Math.abs(localX - startX)
  const dEnd = Math.abs(localX - endX)
  if (dStart <= EDGE_HIT_PX && dStart <= dEnd) return 'resize-start'
  if (dEnd <= EDGE_HIT_PX) return 'resize-end'
  return null
}

function stopEdgePan() {
  if (edgePanRaf) cancelAnimationFrame(edgePanRaf)
  edgePanRaf = 0
}

function buildWordEdgePatches(g: WordEdgeGesture, nextTime: number): WordTimingPatch[] {
  const words = cachedTimedWords.value
  const target = words[g.flatIdx]
  if (!target) return []
  const t = Number(Math.max(g.minTime, Math.min(g.maxTime, nextTime)).toFixed(3))
  const patches: WordTimingPatch[] = []
  if (g.edge === 'start') {
    patches.push({
      sentence_index: target.sentenceIndex,
      word_index: target.wordIndex,
      start: t,
      end: target.end,
    })
    if (g.coupledFlatIdx != null) {
      const prev = words[g.coupledFlatIdx]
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
    if (g.coupledFlatIdx != null) {
      const nxt = words[g.coupledFlatIdx]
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

function applySelectionForPointer(clientX: number, clientY: number, rect: DOMRect, altKey = false) {
  if (!gesture || gesture.mode === 'pan') return
  const t = timeAtClientX(clientX, rect)
  if (gesture.mode === 'midi-move') {
    const dt = t - gesture.anchorTime
    const dur = Math.max(0.04, gesture.origEnd - gesture.origStart)
    const maxDur = song.song?.duration ?? 3600
    const rawStart = Math.max(0, Math.min(maxDur - dur, gesture.origStart + dt))
    const nextStart = snapMidiTime(rawStart, altKey)
    const nextEnd = Number((nextStart + dur).toFixed(4))
    const nextMidi = midiPitchAtClientY(clientY, rect, gesture.isDrum)
    if (
      Math.abs(nextStart - gesture.origStart) > 1e-4 ||
      nextMidi !== gesture.origMidi
    ) {
      gesture.moved = true
    }
    if (nextMidi !== gesture.lastPreviewMidi) {
      gesture.lastPreviewMidi = nextMidi
      triggerNote(nextMidi, gesture.origNotes[gesture.noteIdx]?.velocity ?? 88, 0.16, props.midiInstrument)
    }
    const noteIdx = gesture.noteIdx
    const updated = gesture.origNotes.map((n, i) =>
      i === noteIdx ? { ...n, start: nextStart, end: nextEnd, midi: nextMidi } : n,
    )
    song.setStemMidiNotes(gesture.stemId, updated, false, player.variant)
    sceneDirty = true
    scheduleDraw()
    return
  }
  if (gesture.mode === 'midi-resize') {
    const snappedEnd = snapMidiTime(t, altKey)
    const nextEnd = Math.max(Number((gesture.origStart + 0.05).toFixed(4)), snappedEnd)
    if (Math.abs(nextEnd - gesture.origEnd) > 1e-4) gesture.moved = true
    const noteIdx = gesture.noteIdx
    const updated = gesture.origNotes.map((n, i) =>
      i === noteIdx ? { ...n, end: nextEnd } : n,
    )
    song.setStemMidiNotes(gesture.stemId, updated, false, player.variant)
    sceneDirty = true
    scheduleDraw()
    return
  }
  if (gesture.mode === 'word-edge') {
    const clamped = Number(Math.max(gesture.minTime, Math.min(gesture.maxTime, t)).toFixed(3))
    const patches = buildWordEdgePatches(gesture, clamped)
    if (!patches.length) return
    gesture.currentTime = clamped
    gesture.lastPatches = patches
    song.applyWordTimingPatches(gesture.variant, patches)
    if (gesture.syncSelection) {
      const p0 = patches[0]!
      player.selectTimeRange(p0.start, p0.end)
    }
    scheduleDraw()
    return
  }
  if (gesture.mode === 'range') {
    player.selectedIssueId = null
    player.selectTimeRange(gesture.startTime, t)
  } else if (gesture.mode === 'lyric-range') {
    const targetWord = wordAtTime(t, true)
    if (targetWord) {
      player.selectedIssueId = null
      player.selectTimeRange(
        Math.min(gesture.anchorWord.start, targetWord.start),
        Math.max(gesture.anchorWord.end, targetWord.end),
      )
    }
  } else if (gesture.mode === 'resize-start' || gesture.mode === 'resize-end') {
    let nextTime = t
    if (isInLyricLane(clientY, rect)) {
      const snapped = wordAtTime(t, true)
      if (snapped) {
        nextTime = t <= gesture.anchorTime ? snapped.start : snapped.end
      }
    }
    player.selectedIssueId = null
    player.selectTimeRange(gesture.anchorTime, nextTime)
  }
}

function ensureEdgePan() {
  if (edgePanRaf) return
  const tick = () => {
    edgePanRaf = 0
    const el = canvas.value
    if (!el || !gesture || gesture.mode === 'pan') return
    const rect = el.getBoundingClientRect()
    const plotLeft = rect.left + AXIS_GUTTER
    const plotRight = rect.right
    const edgeMargin = 26
    let dir = 0
    let strength = 0
    if (lastClientX < plotLeft + edgeMargin) {
      dir = -1
      strength = Math.min(1, (plotLeft + edgeMargin - lastClientX) / 48)
    } else if (lastClientX > plotRight - edgeMargin) {
      dir = 1
      strength = Math.min(1, (lastClientX - (plotRight - edgeMargin)) / 48)
    }
    if (dir !== 0) {
      const dt = (dir * (10 + 18 * strength)) / Math.max(1, player.pxPerSec)
      const prevStart = player.viewStart
      player.pan(dt)
      if (player.viewStart !== prevStart) {
        if (gesture.mode === 'range' || gesture.mode === 'lyric-range') gesture.moved = true
        applySelectionForPointer(lastClientX, lastClientY, rect)
      }
      edgePanRaf = requestAnimationFrame(tick)
    }
  }
  edgePanRaf = requestAnimationFrame(tick)
}

function onWheel(e: WheelEvent) {
  const el = canvas.value
  const delta = e.deltaY || (e.shiftKey ? e.deltaX : 0)
  if (!el || !delta || gesture) return
  const scale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? el.clientHeight : 1
  const pixels = Math.max(-180, Math.min(180, delta * scale))
  const factor = Math.exp(-pixels * 0.0016)
  const time = timeAtClientX(e.clientX, el.getBoundingClientRect())
  const midi = midiAtClientY(e.clientY)
  if (e.ctrlKey || e.metaKey) player.zoomBothAt(factor, time, midi)
  else if (e.shiftKey) player.zoomPitchAt(factor, midi)
  else player.zoomAt(factor, time)
}

function onDown(e: PointerEvent) {
  const el = canvas.value
  if (!el || gesture || !e.isPrimary || (e.button !== 0 && e.button !== 1)) return
  const rect = el.getBoundingClientRect()
  const inLyric = isInLyricLane(e.clientY, rect)
  const pan = player.pointerMode === 'pan' || e.button === 1 || (e.shiftKey && !inLyric)
  if (!pan && e.clientX < rect.left + AXIS_GUTTER) return
  e.preventDefault()
  el.focus({ preventScroll: true })
  lastClientX = e.clientX
  lastClientY = e.clientY

  // 0) 伴奏钢琴卷帘编辑模式：单击/拖动/拉伸音符
  if (!pan && !inLyric && isInstrumentalStem.value && props.midiEditMode) {
    const hit = hitMidiNote(e.clientX, e.clientY, rect)
    if (hit) {
      selectedMidiIdx.value = hit.idx
      triggerNote(hit.note.midi, hit.note.velocity, 0.18, props.midiInstrument)
      const origNotes = (activeStemMidi.value?.notes ?? []).map((n) => ({ ...n }))
      el.setPointerCapture(e.pointerId)
      if (hit.kind === 'resize') {
        gesture = {
          mode: 'midi-resize',
          pointerId: e.pointerId,
          stemId: hit.stemId,
          noteIdx: hit.idx,
          origNotes,
          origStart: hit.note.start,
          origEnd: hit.note.end,
          moved: false,
        }
      } else {
        gesture = {
          mode: 'midi-move',
          pointerId: e.pointerId,
          stemId: hit.stemId,
          noteIdx: hit.idx,
          isDrum: hit.isDrum,
          origNotes,
          anchorTime: timeAtClientX(e.clientX, rect),
          origStart: hit.note.start,
          origEnd: hit.note.end,
          origMidi: hit.note.midi,
          lastPreviewMidi: hit.note.midi,
          moved: false,
        }
      }
      sceneDirty = true
      scheduleDraw()
      return
    }
    if (selectedMidiIdx.value != null) {
      selectedMidiIdx.value = null
      sceneDirty = true
      scheduleDraw()
    }
  }

  // 1) 下方歌词带单字起止线：优先命中最靠近鼠标的单字边界（拖动直接调整该字起止）
  if (!pan && inLyric) {
    const wordEdge = hitWordEdge(e.clientX, e.clientY, rect)
    if (wordEdge) {
      const words = cachedTimedWords.value
      const { flatIdx, edge, word } = wordEdge
      const prev = flatIdx > 0 ? words[flatIdx - 1]! : null
      const nxt = flatIdx + 1 < words.length ? words[flatIdx + 1]! : null
      const songDur = song.song?.duration ?? Math.max(word.end + 10, 60)

      let coupledFlatIdx: number | null = null
      let minTime = 0
      let maxTime = songDur
      const origSnapshot: WordTimingPatch[] = [
        {
          sentence_index: word.sentenceIndex,
          word_index: word.wordIndex,
          start: word.start,
          end: word.end,
        },
      ]

      const decouple = e.shiftKey || e.altKey
      if (edge === 'start') {
        const sameSentencePrev = prev != null && prev.sentenceIndex === word.sentenceIndex
        if (!decouple && sameSentencePrev && word.start - prev.end <= COUPLE_GAP_S) {
          coupledFlatIdx = flatIdx - 1
          minTime = prev.start + MIN_WORD_DUR
          origSnapshot.push({
            sentence_index: prev.sentenceIndex,
            word_index: prev.wordIndex,
            start: prev.start,
            end: prev.end,
          })
        } else {
          minTime = prev ? prev.end : 0
        }
        maxTime = word.end - MIN_WORD_DUR
      } else {
        minTime = word.start + MIN_WORD_DUR
        const sameSentenceNext = nxt != null && nxt.sentenceIndex === word.sentenceIndex
        if (!decouple && sameSentenceNext && nxt.start - word.end <= COUPLE_GAP_S) {
          coupledFlatIdx = flatIdx + 1
          maxTime = nxt.end - MIN_WORD_DUR
          origSnapshot.push({
            sentence_index: nxt.sentenceIndex,
            word_index: nxt.wordIndex,
            start: nxt.start,
            end: nxt.end,
          })
        } else {
          maxTime = nxt ? nxt.start : songDur
        }
      }

      if (maxTime >= minTime) {
        const curSel = player.timelineSelection
        const syncSelection = Boolean(
          curSel &&
            Math.abs(curSel.start - word.start) < 0.025 &&
            Math.abs(curSel.end - word.end) < 0.025,
        )
        const variant = player.variant === 'fixed' && song.song?.sentencesFixed?.length ? 'fixed' : 'orig'
        el.setPointerCapture(e.pointerId)
        gesture = {
          mode: 'word-edge',
          pointerId: e.pointerId,
          variant,
          flatIdx,
          edge,
          coupledFlatIdx,
          minTime,
          maxTime,
          origSnapshot,
          lastPatches: [],
          currentTime: edge === 'start' ? word.start : word.end,
          wordText: word.text,
          syncSelection,
        }
        hoverWordEdge.value = null
        scheduleDraw()
        return
      }
    }
  }

  // 1.5) 底部抢拖拍标签：点击选中并展示来源与建议落点
  if (!pan && inLyric) {
    const cap = hitRhythmCaption(e.clientX, e.clientY, rect)
    if (cap) {
      player.selectedIssueId = cap.id
      player.selectedSentence = cap.sentenceIndex
      player.seek(cap.start)
      scheduleDraw()
      return
    }
  }

  // 2) 已有选区时，拖左右边缘直接微调选区
  if (!pan) {
    const edge = hitSelectionEdge(e.clientX, rect)
    if (edge && player.timelineSelection) {
      el.setPointerCapture(e.pointerId)
      gesture = {
        mode: edge,
        pointerId: e.pointerId,
        anchorTime: edge === 'resize-start' ? player.timelineSelection.end : player.timelineSelection.start,
        previous: player.timelineSelection,
      }
      return
    }
  }

  // 3) 下方歌词带：划字选区（自动吸附字边界）+ Shift 连选 + 双击选整句（仅详情级缩放时启用）
  if (!pan && inLyric && player.pxPerSec >= WORD_DETAIL_MIN_PX) {
    const t = timeAtClientX(e.clientX, rect)
    const hitWord = wordAtTime(t, false)
    if (hitWord) {
      if (e.shiftKey && lastLyricAnchor) {
        player.selectedIssueId = null
        player.selectTimeRange(
          Math.min(lastLyricAnchor.start, hitWord.start),
          Math.max(lastLyricAnchor.end, hitWord.end),
        )
        player.selectedSentence = hitWord.sentenceIndex
        return
      }
      el.setPointerCapture(e.pointerId)
      gesture = {
        mode: 'lyric-range',
        pointerId: e.pointerId,
        startX: e.clientX,
        anchorWord: hitWord,
        moved: false,
        previous: player.timelineSelection,
      }
      return
    }
  }

  el.setPointerCapture(e.pointerId)
  gesture = pan
    ? { mode: 'pan', pointerId: e.pointerId, lastX: e.clientX, lastY: e.clientY }
    : {
        mode: 'range',
        pointerId: e.pointerId,
        startX: e.clientX,
        startTime: timeAtClientX(e.clientX, rect),
        moved: false,
        previous: player.timelineSelection,
      }
}

function onMove(e: PointerEvent) {
  const el = canvas.value
  if (!el) return
  const rect = el.getBoundingClientRect()
  lastClientX = e.clientX
  lastClientY = e.clientY
  if (!gesture) {
    if (player.pointerMode === 'pan') {
      hoverCursor.value = null
      if (hoverWordEdge.value || hoveredRhythmIssueId.value) {
        hoverWordEdge.value = null
        hoveredRhythmIssueId.value = null
        scheduleDraw()
      }
      return
    }
    const rhythmCap = hitRhythmCaption(e.clientX, e.clientY, rect)
    if (rhythmCap) {
      hoverCursor.value = 'pointer'
      if (hoverWordEdge.value) hoverWordEdge.value = null
      if (hoveredRhythmIssueId.value !== rhythmCap.id) {
        hoveredRhythmIssueId.value = rhythmCap.id
        scheduleDraw()
      }
      return
    }
    if (hoveredRhythmIssueId.value) {
      hoveredRhythmIssueId.value = null
      scheduleDraw()
    }
    const wordEdge = hitWordEdge(e.clientX, e.clientY, rect)
    if (wordEdge) {
      hoverCursor.value = 'ew-resize'
      const nextHover: HoverWordEdge = {
        flatIdx: wordEdge.flatIdx,
        edge: wordEdge.edge,
        time: wordEdge.edge === 'start' ? wordEdge.word.start : wordEdge.word.end,
        text: wordEdge.word.text,
        start: wordEdge.word.start,
        end: wordEdge.word.end,
      }
      const prev = hoverWordEdge.value
      if (!prev || prev.flatIdx !== nextHover.flatIdx || prev.edge !== nextHover.edge) {
        hoverWordEdge.value = nextHover
        scheduleDraw()
      }
      return
    }
    if (hoverWordEdge.value) {
      hoverWordEdge.value = null
      scheduleDraw()
    }
    if (isInstrumentalStem.value && props.midiEditMode) {
      const midiHit = hitMidiNote(e.clientX, e.clientY, rect)
      if (midiHit) {
        hoverCursor.value = midiHit.kind === 'resize' ? 'ew-resize' : 'grab'
        return
      }
    }
    if (hitSelectionEdge(e.clientX, rect)) {
      hoverCursor.value = 'ew-resize'
    } else if (isInLyricLane(e.clientY, rect) && player.pxPerSec >= WORD_DETAIL_MIN_PX) {
      hoverCursor.value = 'lyric'
    } else {
      hoverCursor.value = null
    }
    return
  }
  if (gesture.pointerId !== e.pointerId) return
  if (gesture.mode === 'pan') {
    player.pan((gesture.lastX - e.clientX) / player.pxPerSec)
    player.panPitch((gesture.lastY - e.clientY) / f0Metrics().pxPerSemi)
    gesture.lastX = e.clientX
    gesture.lastY = e.clientY
    return
  }
  if (gesture.mode === 'range' || gesture.mode === 'lyric-range') {
    if (!gesture.moved && Math.abs(e.clientX - gesture.startX) < DRAG_THRESHOLD_PX) return
    gesture.moved = true
  }
  applySelectionForPointer(e.clientX, e.clientY, rect, e.altKey)
  ensureEdgePan()
}

function onUp(e: PointerEvent) {
  const el = canvas.value
  if (!el || !gesture || gesture.pointerId !== e.pointerId) return
  stopEdgePan()
  const completed = gesture
  const rect = el.getBoundingClientRect()
  if (completed.mode !== 'pan') onMove(e)
  gesture = null
  if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId)

  if (completed.mode === 'midi-move' || completed.mode === 'midi-resize') {
    const editedNote = activeStemMidi.value?.notes?.[completed.noteIdx]
    const sorted = [...(activeStemMidi.value?.notes ?? [])].sort((a, b) => a.start - b.start || a.midi - b.midi)
    song.setStemMidiNotes(completed.stemId, sorted, true, player.variant)
    if (editedNote) {
      const nextIdx = sorted.indexOf(editedNote)
      selectedMidiIdx.value = nextIdx >= 0 ? nextIdx : null
    }
    sceneDirty = true
    scheduleDraw()
    if (completed.moved) {
      emit('midi-notes-commit', completed.stemId, completed.origNotes, sorted.map((n) => ({ ...n })))
    }
    return
  }

  if (completed.mode === 'word-edge') {
    const patches = completed.lastPatches
    const changed = patches.some((p, i) => {
      const orig = completed.origSnapshot[i]
      return orig && (Math.abs(p.start - orig.start) >= 0.001 || Math.abs(p.end - orig.end) >= 0.001)
    })
    scheduleDraw()
    if (changed && patches.length) {
      void song.saveWordTimings(completed.variant, patches).catch((err) => {
        song.applyWordTimingPatches(completed.variant, completed.origSnapshot)
        if (completed.syncSelection && completed.origSnapshot[0]) {
          player.selectTimeRange(completed.origSnapshot[0].start, completed.origSnapshot[0].end)
        }
        song.reportError(err, 'network')
        scheduleDraw()
      })
    }
    return
  }

  if (completed.mode === 'lyric-range') {
    lastLyricAnchor = completed.anchorWord
    player.selectedSentence = completed.anchorWord.sentenceIndex
    if (!completed.moved) {
      const nowMs = Date.now()
      const isDbl = Boolean(
        lastLyricTap &&
          nowMs - lastLyricTap.at < 360 &&
          lastLyricTap.sentenceIndex === completed.anchorWord.sentenceIndex,
      )
      if (isDbl) {
        lastLyricTap = null
        player.selectedIssueId = null
        player.selectTimeRange(completed.anchorWord.sentenceStart, completed.anchorWord.sentenceEnd)
        player.seek(completed.anchorWord.sentenceStart)
      } else {
        lastLyricTap = { at: nowMs, sentenceIndex: completed.anchorWord.sentenceIndex }
        player.selectedIssueId = null
        player.selectTimeRange(completed.anchorWord.start, completed.anchorWord.end)
        player.seek(completed.anchorWord.start)
      }
    }
    return
  }
  if (completed.mode === 'range' && !completed.moved) {
    player.clearTimeRange()
    seekAndSelectIssue(timeAtClientX(e.clientX, rect))
  }
}

function onCancel(e: PointerEvent) {
  if (!gesture || gesture.pointerId !== e.pointerId) return
  stopEdgePan()
  if (gesture.mode === 'midi-move' || gesture.mode === 'midi-resize') {
    song.setStemMidiNotes(gesture.stemId, gesture.origNotes, true, player.variant)
    sceneDirty = true
    scheduleDraw()
  } else if (gesture.mode === 'word-edge') {
    song.applyWordTimingPatches(gesture.variant, gesture.origSnapshot)
    if (gesture.syncSelection && gesture.origSnapshot[0]) {
      player.selectTimeRange(gesture.origSnapshot[0].start, gesture.origSnapshot[0].end)
    }
    scheduleDraw()
  } else if (gesture.mode !== 'pan') {
    const moved = gesture.mode === 'range' || gesture.mode === 'lyric-range' ? gesture.moved : true
    if (moved) {
      const previous = gesture.previous
      if (previous) player.selectTimeRange(previous.start, previous.end)
      else player.clearTimeRange()
    }
  }
  gesture = null
}

function onDblClick(e: MouseEvent) {
  const el = canvas.value
  if (!el || !isInstrumentalStem.value || !props.midiEditMode) return
  const stem = activeStem.value
  const midiData = activeStemMidi.value
  if (!stem || !midiData) return
  const rect = el.getBoundingClientRect()
  if (isInLyricLane(e.clientY, rect) || e.clientX < rect.left + AXIS_GUTTER) return
  if (hitMidiNote(e.clientX, e.clientY, rect)) return

  const isDrum = Boolean(midiData.is_drum || stem.kind.toLowerCase() === 'drums' || stem.kind.toLowerCase() === 'percussion')
  const start = snapMidiTime(timeAtClientX(e.clientX, rect), e.altKey)
  const dur = Math.max(0.12, Math.min(1.0, 30 / Math.max(30, song.song?.bpm || 120)))
  const end = Number((start + dur).toFixed(4))
  const midi = midiPitchAtClientY(e.clientY, rect, isDrum)
  const prevNotes = midiData.notes.map((n) => ({ ...n }))
  const newNote: MidiNote = { start, end, midi, velocity: 88 }
  const nextNotes = [...prevNotes, newNote].sort((a, b) => a.start - b.start || a.midi - b.midi)
  song.setStemMidiNotes(stem.id, nextNotes, true, player.variant)
  selectedMidiIdx.value = nextNotes.indexOf(newNote)
  triggerNote(midi, 88, Math.min(0.35, dur), props.midiInstrument)
  sceneDirty = true
  scheduleDraw()
  emit('midi-notes-commit', stem.id, prevNotes, nextNotes.map((n) => ({ ...n })))
}

function onContextMenu(e: MouseEvent) {
  const el = canvas.value
  if (!el || !isInstrumentalStem.value || !props.midiEditMode) return
  const rect = el.getBoundingClientRect()
  const hit = hitMidiNote(e.clientX, e.clientY, rect)
  if (!hit) return
  e.preventDefault()
  const prevNotes = (activeStemMidi.value?.notes ?? []).map((n) => ({ ...n }))
  const nextNotes = prevNotes.filter((_, i) => i !== hit.idx)
  song.setStemMidiNotes(hit.stemId, nextNotes, true, player.variant)
  selectedMidiIdx.value = null
  sceneDirty = true
  scheduleDraw()
  emit('midi-notes-commit', hit.stemId, prevNotes, nextNotes.map((n) => ({ ...n })))
}

function onKey(e: KeyboardEvent) {
  if ((e.key === 'Delete' || e.key === 'Backspace') && isInstrumentalStem.value && props.midiEditMode && selectedMidiIdx.value != null) {
    const stem = activeStem.value
    const notes = activeStemMidi.value?.notes
    if (stem && notes && selectedMidiIdx.value >= 0 && selectedMidiIdx.value < notes.length) {
      e.preventDefault()
      const prevNotes = notes.map((n) => ({ ...n }))
      const nextNotes = prevNotes.filter((_, i) => i !== selectedMidiIdx.value)
      song.setStemMidiNotes(stem.id, nextNotes, true, player.variant)
      selectedMidiIdx.value = null
      sceneDirty = true
      scheduleDraw()
      emit('midi-notes-commit', stem.id, prevNotes, nextNotes.map((n) => ({ ...n })))
      return
    }
  }
  if (e.key === 'Escape' && (gesture || player.timelineSelection)) {
    const active = gesture
    const pointerId = active?.pointerId
    gesture = null
    if (active?.mode === 'midi-move' || active?.mode === 'midi-resize') {
      song.setStemMidiNotes(active.stemId, active.origNotes, true, player.variant)
      sceneDirty = true
      scheduleDraw()
      if (pointerId != null && canvas.value?.hasPointerCapture(pointerId)) {
        canvas.value.releasePointerCapture(pointerId)
      }
      e.preventDefault()
      return
    }
    if (active?.mode === 'word-edge') {
      song.applyWordTimingPatches(active.variant, active.origSnapshot)
      if (active.syncSelection && active.origSnapshot[0]) {
        player.selectTimeRange(active.origSnapshot[0].start, active.origSnapshot[0].end)
      }
      scheduleDraw()
      if (pointerId != null && canvas.value?.hasPointerCapture(pointerId)) {
        canvas.value.releasePointerCapture(pointerId)
      }
      e.preventDefault()
      return
    }
    if (pointerId != null && canvas.value?.hasPointerCapture(pointerId)) {
      canvas.value.releasePointerCapture(pointerId)
    }
    player.clearTimeRange()
    e.preventDefault()
  } else if (e.key === 'Escape' && player.selectedIssueId) {
    player.selectedIssueId = null
    scheduleDraw()
    e.preventDefault()
  }
  if (e.key === '+' || e.key === '=' || e.key === '-') {
    const middle = (player.viewStart + player.viewEnd) / 2
    player.zoomAt(e.key === '-' ? 0.8 : 1.25, middle)
    e.preventDefault()
  }
}

function seekAndSelectIssue(t: number) {
  player.seek(t)
  const hit = song.issues.find((i) => {
    if (!issueVisible(i)) return false
    const r = issueTimes(i)
    if (t < r.start || t > r.end) return false
    const layer = i.layer || ({ pitch: 'f0', technique: 'f0', timbre: 'mel', rhythm: 'time' }[i.category] ?? 'f0')
    if (layer === 'f0' && player.viewLayer === 'mel') return false
    if (layer === 'mel' && player.viewLayer === 'f0') return false
    return true
  })
  player.selectedIssueId = hit?.id ?? null
  if (hit) player.selectedSentence = hit.sentenceIndex
  else {
    const s = song.sentencesForVariant(player.variant).find((x) => t >= x.start && t <= x.end)
    if (s) player.selectedSentence = s.index
  }
}

function onResize() {
  layout()
  scheduleDraw()
}

let drawRaf = 0
function scheduleDraw() {
  if (drawRaf) return
  drawRaf = requestAnimationFrame(() => {
    drawRaf = 0
    draw()
  })
}

let resizeObserver: ResizeObserver | undefined

onMounted(() => {
  sceneDirty = true
  if (wrap.value) {
    resizeObserver = new ResizeObserver(onResize)
    resizeObserver.observe(wrap.value)
  }
  layout()
  draw()
})
onUnmounted(() => {
  if (drawRaf) cancelAnimationFrame(drawRaf)
  stopEdgePan()
  resizeObserver?.disconnect()
  sceneCanvas = null
  melCanvas = null
  melImgData = null
})

watch(
  () => [
    player.viewStart,
    player.pxPerSec,
    player.viewWidthPx,
    player.variant,
    player.selectedStemId,
    player.viewLayer,
    player.selectedIssueId,
    player.issueCategory,
    player.issueType,
    player.loopOn,
    player.loopStart,
    player.loopEnd,
    player.selectedSentence,
    player.midiMin,
    player.midiMax,
    song.issues,
    song.fixedCount,
    song.editedRegions,
    song.hasVocalEdits,
    song.stemMidiMap,
    song.stemMidiLoading,
    song.stemMidiError,
    song.song?.mel,
    song.song?.melFixed,
    song.song?.f0Orig,
    song.song?.f0Fixed,
    song.song?.notes,
    song.song?.sentences,
    song.song?.sentencesFixed,
    song.displaySentences,
    () => props.midiEditMode,
    selectedMidiIdx,
  ],
  () => {
    sceneDirty = true
    scheduleDraw()
  },
)

watch(
  () => [player.currentTime, player.timelineSelection],
  scheduleDraw,
)
</script>

<template>
  <div class="track-editor" :style="{ '--timeline-gutter': AXIS_GUTTER + 'px' }">
    <div class="timeline" aria-label="时间尺">
      <div class="timeline-label">时间</div>
      <div class="time-ruler" aria-label="随谱面缩放的时间刻度">
        <span v-for="tick in timelineTicks" :key="tick.time" class="ruler-tick" :style="{ left: tick.x + 'px' }">{{ tick.label }}</span>
        <i v-if="rulerPlayhead != null" class="ruler-playhead" :style="{ left: rulerPlayhead + 'px' }" aria-hidden="true"></i>
      </div>
    </div>
    <div
      v-if="props.showBeatGrid && visibleBeatMarkers.source !== 'none'"
      class="beat-timeline"
      aria-label="节拍与小节尺"
    >
      <div
        class="beat-timeline-label"
        :title="visibleBeatMarkers.source === 'beat_this' ? '实测拍点与小节强拍网格' : '按 BPM 估算的节拍网格，可在「伴奏编辑」中点击「重算拍点」'"
      >
        {{ visibleBeatMarkers.source === 'beat_this' ? '小节' : '估算拍' }}
      </div>
      <div class="beat-ruler" aria-label="小节与拍点刻度">
        <template v-for="m in visibleBeatMarkers.markers" :key="m.key">
          <button
            v-if="m.isDownbeat"
            type="button"
            class="beat-ruler-bar"
            :style="{ left: m.x + 'px' }"
            :title="`第 ${m.barNumber} 小节强拍（${clockLabel(m.time, true)}）· 点击跳转`"
            @click="player.seek(m.time)"
          >
            <span v-if="m.showLabel">{{ m.barNumber }}</span>
          </button>
          <i v-else class="beat-ruler-tick" :style="{ left: m.x + 'px' }" aria-hidden="true"></i>
        </template>
        <i v-if="rulerPlayhead != null" class="ruler-playhead" :style="{ left: rulerPlayhead + 'px' }" aria-hidden="true"></i>
      </div>
    </div>
    <div ref="wrap" class="wrap" :class="{ split: player.viewLayer === 'both' && !isInstrumentalStem }">
      <template v-if="isInstrumentalStem">
        <div class="midi-badge">
          <span>MIDI · {{ activeStemLabel }}</span>
          <span v-if="activeStemMidi" class="midi-count">{{ activeStemMidi.note_count }} 音符</span>
          <a
            v-if="activeMidiDownloadUrl && activeStemMidi && activeStemMidi.note_count > 0"
            class="midi-dl"
            :href="activeMidiDownloadUrl"
            download
          >下载 .mid</a>
        </div>
      </template>
      <template v-else>
        <span v-if="player.viewLayer !== 'f0'" class="view-label mel-label">① 频谱</span>
        <span v-if="player.viewLayer !== 'mel'" class="view-label pitch-label">② 音高曲线</span>
      </template>
      <div
        v-if="selectionRect"
        class="time-range"
        :class="{ 'start-visible': selectionRect.startVisible, 'end-visible': selectionRect.endVisible }"
        :style="selectionRect.style"
        aria-hidden="true"
      ></div>
      <div class="timeline-guides" :class="{ muted: props.showBeatGrid && visibleBeatMarkers.markers.length > 0 }" aria-hidden="true">
        <i v-for="tick in timelineTicks" :key="tick.time" :style="{ left: tick.x + 'px' }"></i>
      </div>
      <div v-if="props.showBeatGrid && visibleBeatMarkers.markers.length > 0" class="beat-guides" aria-hidden="true">
        <i
          v-for="m in visibleBeatMarkers.markers"
          :key="m.key"
          :class="m.isDownbeat ? 'downbeat-line' : 'beat-line'"
          :style="{ left: m.x + 'px' }"
        ></i>
      </div>
      <canvas
        ref="canvas"
        tabindex="0"
        aria-label="共用时间轴。滚轮缩放，拖动选区，Escape 清除"
        :class="{
          pan: player.pointerMode === 'pan',
          'resize-edge': hoverCursor === 'ew-resize',
          'lyric-hover': hoverCursor === 'lyric',
          'midi-grab': hoverCursor === 'grab',
          'rhythm-hover': hoverCursor === 'pointer',
        }"
        @wheel.prevent="onWheel"
        @pointerdown="onDown"
        @pointermove="onMove"
        @pointerleave="() => { hoverCursor = null; if (hoverWordEdge || hoveredRhythmIssueId) { hoverWordEdge = null; hoveredRhythmIssueId = null; scheduleDraw() } }"
        @pointerup="onUp"
        @pointercancel="onCancel"
        @lostpointercapture="onCancel"
        @dblclick="onDblClick"
        @contextmenu="onContextMenu"
        @keydown="onKey"
      />
      <div
        v-if="activeRhythmPopover"
        class="rhythm-popover"
        :class="{ interactive: activeRhythmPopover.interactive, estimated: activeRhythmPopover.cap.details.isEstimated }"
        :style="{ left: activeRhythmPopover.leftPx + 'px' }"
        role="tooltip"
      >
        <div class="rp-head">
          <strong class="rp-title" :style="{ color: activeRhythmPopover.cap.color }">
            {{ activeRhythmPopover.cap.fixed ? '✓ ' : '' }}{{ activeRhythmPopover.offsetText }}
          </strong>
          <span
            class="rp-badge"
            :class="activeRhythmPopover.cap.details.source === 'beat_this_dbn' ? 'beat-this' : 'ioi'"
          >
            {{ activeRhythmPopover.cap.details.sourceBadge }}
          </span>
          <span v-if="activeRhythmPopover.cap.details.subdivisionBadge" class="rp-sub">
            {{ activeRhythmPopover.cap.details.subdivisionBadge }}
          </span>
          <button
            v-if="activeRhythmPopover.interactive"
            type="button"
            class="rp-close"
            title="收起详情"
            @click.stop="player.selectedIssueId = null"
          >×</button>
        </div>
        <p class="rp-detail">{{ activeRhythmPopover.detailText }}</p>
        <div v-if="activeRhythmPopover.targetClock" class="rp-target">
          <span>
            起音 <b>{{ activeRhythmPopover.startClock }}</b> →
            {{ activeRhythmPopover.cap.details.isEstimated ? '估计落点' : '建议落点' }}
            <b>{{ activeRhythmPopover.targetClock }}</b>
          </span>
          <button
            v-if="activeRhythmPopover.interactive && activeRhythmPopover.cap.details.targetStartView != null"
            type="button"
            class="rp-jump"
            @click.stop="player.seek(activeRhythmPopover.cap.details.targetStartView!)"
          >跳至落点</button>
        </div>
        <p
          v-if="activeRhythmPopover.targetClock && (activeRhythmPopover.cap.details.targetRemapped || !activeRhythmPopover.cap.details.targetFromMeta)"
          class="rp-meta-note"
        >
          <template v-if="activeRhythmPopover.cap.details.targetRemapped && activeRhythmPopover.targetOrigClock">
            已随伸缩映射（原时间轴 {{ activeRhythmPopover.targetOrigClock }}）
          </template>
          <template v-if="activeRhythmPopover.cap.details.targetRemapped && !activeRhythmPopover.cap.details.targetFromMeta"> · </template>
          <template v-if="!activeRhythmPopover.cap.details.targetFromMeta">
            旧数据无落点字段，按偏移量回退估算
          </template>
        </p>
        <p v-if="activeRhythmPopover.cap.details.disclaimer" class="rp-disclaimer">
          {{ activeRhythmPopover.cap.details.disclaimer }}
        </p>
        <p v-if="song.rhythmStaleReason" class="rp-stale">
          ⚠ {{ song.rhythmStaleReason === 'beats_recomputed' ? '拍点已重算，该提示基于旧拍点，建议重新检测。' : '已有实测拍点，建议重新检测以更新节奏提示。' }}
        </p>
      </div>
    </div>
    <slot />
  </div>
</template>

<style scoped>
.track-editor { display: flex; flex: 1; flex-direction: column; min-height: 0; min-width: 0; }
.timeline { display: grid; grid-template-columns: var(--timeline-gutter) minmax(0, 1fr); grid-template-rows: 23px; flex: none; border-bottom: 1px solid var(--line); background: #f5f2ff; color: var(--text-dim); }
.timeline-label { display: grid; place-items: center; border-right: 1px solid var(--line); font-size: 10px; }
.time-ruler { position: relative; overflow: hidden; min-width: 0; }
.ruler-tick { position: absolute; top: 8px; height: 14px; border-left: 1px solid #9e96bc; padding-left: 4px; font: 10px/14px monospace; white-space: nowrap; }
.ruler-playhead { position: absolute; inset-block: 0; border-left: 1px solid #a46419; pointer-events: none; }
.timeline-guides { position: absolute; inset: 0 0 0 var(--timeline-gutter); z-index: 1; pointer-events: none; overflow: hidden; }
.timeline-guides i { position: absolute; inset-block: 0; border-left: 1px solid rgb(88 71 155 / 12%); }
.timeline-guides.muted i { border-left-color: rgb(88 71 155 / 5%); }
.beat-timeline { display: grid; grid-template-columns: var(--timeline-gutter) minmax(0, 1fr); grid-template-rows: 19px; flex: none; border-bottom: 1px solid var(--line); background: #efeaff; color: #5243a8; }
.beat-timeline-label { display: grid; place-items: center; border-right: 1px solid var(--line); font-size: 9.5px; font-weight: 660; color: #5b4bb8; cursor: help; }
.beat-ruler { position: relative; overflow: hidden; min-width: 0; }
.beat-ruler-bar { position: absolute; top: 0; bottom: 0; padding: 0 3px 0 4px; border: 0; border-left: 1.5px solid #6654d4; border-radius: 0; background: transparent; color: #4332a8; font: 700 10px/19px ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap; cursor: pointer; display: inline-flex; align-items: center; }
.beat-ruler-bar:hover { background: rgb(81 68 204 / 12%); color: #2b1d85; }
.beat-ruler-tick { position: absolute; bottom: 0; height: 6px; border-left: 1px solid rgb(102 84 212 / 42%); pointer-events: none; }
.beat-guides { position: absolute; inset: 0 0 52px var(--timeline-gutter); z-index: 1; pointer-events: none; overflow: hidden; }
.beat-guides .downbeat-line { position: absolute; inset-block: 0; border-left: 1.5px solid rgb(111 91 232 / 42%); }
.beat-guides .beat-line { position: absolute; inset-block: 0; border-left: 1px dashed rgb(111 91 232 / 20%); }
.wrap {
  flex: 1;
  min-width: 0;
  min-height: 0;
  position: relative;
}
.view-label { position: absolute; top: 7px; right: 9px; z-index: 1; padding: 3px 7px; border: 1px solid #dcd4ee; border-radius: 5px; background: #fffffff0; color: var(--text); font-size: 11px; pointer-events: none; }
.midi-badge { position: absolute; top: 7px; right: 9px; z-index: 2; display: inline-flex; align-items: center; gap: 7px; padding: 3px 8px; border: 1px solid #dcd4ee; border-radius: 5px; background: #fffffff5; color: var(--text); font-size: 11px; }
.midi-count { color: #596086; font-variant-numeric: tabular-nums; }
.midi-dl { color: var(--accent); text-decoration: none; border-left: 1px solid #dad1ee; padding-left: 7px; }
.midi-dl:hover { text-decoration: underline; }
.split .pitch-label { top: calc(40% - 5px); }
.time-range {
  position: absolute;
  inset-block: 0;
  z-index: 1;
  pointer-events: none;
  background: rgb(111 74 224 / 15%);
}
.time-range.start-visible { border-left: 1px solid #7962dc; }
.time-range.end-visible { border-right: 1px solid #7962dc; }
canvas {
  display: block;
  cursor: crosshair;
  touch-action: pan-y;
}
canvas:focus-visible {
  outline: 1px solid var(--accent);
  outline-offset: -1px;
}
canvas.pan {
  cursor: grab;
}
canvas.pan:active {
  cursor: grabbing;
}
canvas.resize-edge {
  cursor: ew-resize;
}
canvas.lyric-hover {
  cursor: text;
}
canvas.midi-grab {
  cursor: grab;
}
canvas.rhythm-hover {
  cursor: pointer;
}
.rhythm-popover {
  position: absolute;
  bottom: 58px;
  z-index: 4;
  width: 292px;
  max-width: calc(100% - 64px);
  padding: 8px 10px;
  border-radius: 9px;
  border: 1px solid #d5ccf5;
  background: rgba(255, 255, 255, 0.96);
  box-shadow: 0 8px 22px rgba(45, 36, 98, 0.14);
  color: #302956;
  font-size: 11px;
  line-height: 1.45;
  pointer-events: none;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.rhythm-popover.interactive {
  pointer-events: auto;
}
.rhythm-popover.estimated {
  border-style: dashed;
  border-color: #d9b566;
  background: rgba(255, 253, 245, 0.97);
}
.rp-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
}
.rp-title {
  font-size: 12px;
  font-weight: 700;
}
.rp-badge {
  display: inline-flex;
  align-items: center;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 10px;
  font-weight: 600;
}
.rp-badge.beat-this {
  background: #ede9fe;
  color: #4c35b8;
  border: 1px solid #cfc4f7;
}
.rp-badge.ioi {
  background: #fef3c7;
  color: #92400e;
  border: 1px dashed #d97706;
}
.rp-sub {
  display: inline-flex;
  align-items: center;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 10px;
  font-weight: 600;
  background: #f1f5f9;
  color: #475569;
  border: 1px solid #cbd5e1;
}
.rp-close {
  margin-left: auto;
  border: 0;
  background: transparent;
  color: #6b6399;
  font-size: 15px;
  line-height: 1;
  padding: 0 2px;
  cursor: pointer;
}
.rp-close:hover {
  color: #2f2563;
}
.rp-detail {
  margin: 0;
  color: #464266;
}
.rp-target {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 3px 6px;
  border-radius: 6px;
  background: #f6f4ff;
  color: #3a3269;
  font-variant-numeric: tabular-nums;
}
.rhythm-popover.estimated .rp-target {
  background: #fdf6e3;
}
.rp-jump {
  border: 1px solid #c9bdf5;
  background: #fff;
  color: #4d3cc2;
  border-radius: 5px;
  padding: 1px 6px;
  font-size: 10px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}
.rp-jump:hover {
  background: #5144cc;
  color: #fff;
  border-color: #5144cc;
}
.rp-meta-note {
  margin: 0;
  font-size: 10px;
  color: #6f6a8e;
}
.rp-disclaimer {
  margin: 0;
  padding: 3px 6px;
  border-radius: 5px;
  background: rgba(217, 119, 6, 0.08);
  color: #8a4b08;
  font-size: 10.5px;
}
.rp-stale {
  margin: 0;
  color: #b45309;
  font-size: 10.5px;
  font-weight: 600;
}
</style>
