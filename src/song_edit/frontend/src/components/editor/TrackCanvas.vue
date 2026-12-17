<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { stemMidiDownloadUrl, type BeatGridInfo, type WordTimingPatch } from '@/api/client'
import { issueBucket, issueMatchesChip, type MidiNote, type StemMidiData } from '@/api/types'
import type { TimelineSelection } from '@/utils/lyrics'
import { detectF0DiffRanges } from '@/utils/f0Compare'
import { triggerNote } from '@/utils/midiAudioPreview'
import { makeTimeMapper, mapIssueTimes } from '@/utils/timeMap'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import {
  AXIS_GUTTER,
  COUPLE_GAP_S,
  DRAG_THRESHOLD_PX,
  LYRIC_LANE_H,
  MIN_WORD_DUR,
  STEM_LABELS,
  WORD_DETAIL_MIN_PX,
  buildWordEdgePatches as buildWordEdgePatchesPure,
  clockLabel,
  collectTimedWords,
  computeF0Metrics,
  computeTimelineTicks,
  computeVisibleBeatMarkers,
  issueLayer,
  midiPitchAtLocalY,
  resolveBeatGridSource,
  snapMidiTime as snapMidiTimePure,
  timeToX,
  type BeatGridSource,
  type BeatMarker,
  type TimedWordRef,
} from './canvas/geometry'
import {
  buildActiveRhythmPopover,
  buildVisibleRhythmCaptions,
  type VisibleRhythmCaption,
} from './canvas/rhythmOverlay'
import {
  hitMidiNote as hitMidiNotePure,
  hitRhythmCaption as hitRhythmCaptionPure,
  hitSelectionEdge as hitSelectionEdgePure,
  hitWordEdge as hitWordEdgePure,
  wordAtTime as wordAtTimePure,
} from './canvas/hitTest'
import {
  drawLoopRegion,
  drawPitchGrid,
  drawSplitAndTimeGrid,
  drawWaveformBackground,
  sampleWaveformAt,
} from './canvas/drawWaveform'
import { drawMelSpectrogram, type MelScratchCache } from './canvas/drawMel'
import {
  computeVocalComparisonState,
  drawF0SceneLayer,
  drawIssuesOverlay,
  drawStretchTrapezoids,
} from './canvas/drawF0'
import { drawBottomLyricsAndPlayhead, type ActiveWordEdgeVisual } from './canvas/drawLyrics'
import { drawActiveMidiOverlay, drawMidiPianoRoll } from './canvas/drawMidi'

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

const timelineTicks = computed(() =>
  computeTimelineTicks(
    player.viewStart,
    player.viewEnd,
    song.song?.duration ?? 0,
    player.pxPerSec,
    player.viewWidthPx,
  ),
)

const originalToViewTime = computed(() => {
  const data = song.song
  if (player.variant === 'fixed' && data?.sentencesFixed?.length) {
    return makeTimeMapper(data.sentences, data.sentencesFixed)
  }
  return (time: number) => time
})

const beatGridSource = computed<BeatGridSource>(() =>
  resolveBeatGridSource(props.beatGrid, song.song?.bpm, song.song?.duration),
)

const visibleBeatMarkers = computed<{
  markers: BeatMarker[]
  source: BeatGridSource
}>(() =>
  computeVisibleBeatMarkers({
    showBeatGrid: props.showBeatGrid,
    source: beatGridSource.value,
    beatGrid: props.beatGrid,
    songBpm: song.song?.bpm,
    songDuration: song.song?.duration ?? 0,
    timeSignature: song.song?.timeSignature,
    viewStart: player.viewStart,
    viewEnd: player.viewEnd,
    pxPerSec: player.pxPerSec,
    viewWidthPx: player.viewWidthPx,
    mapOrigToView: originalToViewTime.value,
  }),
)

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

const visibleRhythmCaptions = computed<VisibleRhythmCaption[]>(() => {
  const data = song.song
  if (!data) return []
  return buildVisibleRhythmCaptions({
    issues: song.issues,
    variant: player.variant === 'fixed' ? 'fixed' : 'orig',
    sentences: data.sentences,
    sentencesFixed: data.sentencesFixed,
    mapOrigToView: originalToViewTime.value,
    isIssueVisible: issueVisible,
  })
})

const rulerPlayhead = computed(() => {
  const x = (player.currentTime - player.viewStart) * player.pxPerSec
  return x >= 0 && x <= player.viewWidthPx ? x : null
})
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

const activeRhythmPopover = computed(() =>
  buildActiveRhythmPopover({
    cap: activeRhythmCaption.value,
    viewStart: player.viewStart,
    viewEnd: player.viewEnd,
    pxPerSec: player.pxPerSec,
    viewWidthPx: player.viewWidthPx,
    hoveredRhythmIssueId: hoveredRhythmIssueId.value,
    selectedIssueId: player.selectedIssueId,
  }),
)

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

const melCache: MelScratchCache = { canvas: null, imgData: null }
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
  return timeToX(t, player.viewStart, player.pxPerSec, left)
}

function f0Metrics() {
  return computeF0Metrics(
    wrap.value?.clientHeight ?? 400,
    player.viewLayer,
    isInstrumentalStem.value,
    player.midiMin,
    player.midiMax,
  )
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

let cachedStretchSents = new Set<number>()
let cachedComparing = false

function buildActiveWordEdge(): ActiveWordEdgeVisual | null {
  if (gesture && gesture.mode === 'word-edge') {
    const cur = cachedTimedWords.value[gesture.flatIdx]
    return {
      time: gesture.currentTime,
      text: gesture.wordText,
      start: cur?.start ?? gesture.currentTime,
      end: cur?.end ?? gesture.currentTime,
      dragging: true,
      coupled: gesture.coupledFlatIdx != null,
    }
  }
  if (hoverWordEdge.value) {
    return {
      time: hoverWordEdge.value.time,
      text: hoverWordEdge.value.text,
      start: hoverWordEdge.value.start,
      end: hoverWordEdge.value.end,
      dragging: false,
      coupled: false,
    }
  }
  return null
}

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
  const lyricH = LYRIC_LANE_H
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
        const stem = activeStem.value
        const midiKey = stem ? `${player.variant}:${stem.id}` : ''
        drawMidiPianoRoll(sctx, {
          w,
          contentH,
          left,
          t0,
          t1,
          viewStart: player.viewStart,
          pxPerSec: player.pxPerSec,
          midiMin: player.midiMin,
          midiMax: player.midiMax,
          stem,
          stemLabel: activeStemLabel.value,
          midiData: activeStemMidi.value,
          isLoading: Boolean(midiKey && song.stemMidiLoading[midiKey]),
          errMsg: midiKey ? displayText(song.stemMidiError[midiKey]) : '',
          midiEditMode: props.midiEditMode,
          selectedMidiIdx: selectedMidiIdx.value,
        })
      } else {
        paintVocalScene(sctx, w, h, left, lyricH, contentH, t0, t1)
      }
    }
  }

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.drawImage(sceneCanvas, 0, 0, w, contentH)
  if (isInstrumentalStem.value) {
    drawActiveMidiOverlay(ctx, {
      w,
      contentH,
      left,
      t0,
      t1,
      viewStart: player.viewStart,
      pxPerSec: player.pxPerSec,
      currentTime: player.currentTime,
      midiMin: player.midiMin,
      midiMax: player.midiMax,
      stem: activeStem.value,
      midiData: activeStemMidi.value,
    })
  }
  drawBottomLyricsAndPlayhead(ctx, {
    w,
    h,
    left,
    lyricH,
    t0,
    t1,
    viewStart: player.viewStart,
    pxPerSec: player.pxPerSec,
    currentTime: player.currentTime,
    isInstrumentalStem: isInstrumentalStem.value,
    comparing: cachedComparing,
    stretchSents: cachedStretchSents,
    origSentences: data.sentences,
    fixedSentences: data.sentencesFixed,
    lyricSentences: song.sentencesForVariant(player.variant),
    activeSelection: player.timelineSelection,
    selectedSentenceGroupSet: selectedSentenceGroupSet.value,
    visibleRhythmCaptions: visibleRhythmCaptions.value,
    activeRhythmCaption: activeRhythmCaption.value,
    selectedIssueId: player.selectedIssueId,
    hoveredRhythmIssueId: hoveredRhythmIssueId.value,
    activeWordEdge: buildActiveWordEdge(),
  })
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
  const variant = player.variant === 'fixed' ? 'fixed' : 'orig'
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

  const origHopSec = songData.f0Orig.hopSec
  // 包络按自身帧数铺时间，和顶栏 minimap / audio.wav 一致。
  // 不能用 f0.length：RMVPE 网格有 300s 上限，超长歌 F0 更短，背景会整体提前。
  const origWfDur = Math.max(1e-6, songData.waveform.length * origHopSec)
  const toOrig = viewToOriginalTime.value
  const yMidi = (midi: number) => {
    const span = player.midiMax - player.midiMin
    return f0Bottom - 8 - ((midi - player.midiMin) / span) * Math.max(1, f0H - 16)
  }

  if (showMel && songData.mel && melH > 0) {
    drawMelSpectrogram(paint, melCache, {
      w,
      left,
      melTop,
      melH,
      t0,
      pxPerSec: player.pxPerSec,
      variant,
      mel: songData.mel,
      melFixed: songData.melFixed ?? null,
      issues: song.issues,
      editedRegions: song.editedRegions,
      hasVocalEdits: song.hasVocalEdits,
      toOrig,
      getIssueTimes: issueTimes,
    })
  }

  if (showF0) {
    const sen = song.displayGroupFor(player.selectedSentence)
    drawWaveformBackground(paint, {
      w,
      left,
      f0Top,
      f0H,
      viewStart: player.viewStart,
      pxPerSec: player.pxPerSec,
      waveform: songData.waveform,
      origWfDur,
      toOrig,
      selectedSentenceRange: sen ? { start: sen.start, end: sen.end } : null,
    })
    drawPitchGrid(paint, {
      w,
      left,
      f0Top,
      f0H,
      f0Bottom,
      midiMin: player.midiMin,
      midiMax: player.midiMax,
      split,
      yMidi,
    })
  }

  drawSplitAndTimeGrid(paint, {
    w,
    h,
    left,
    lyricH,
    f0Top,
    gap,
    split,
    t0,
    t1,
    viewStart: player.viewStart,
    pxPerSec: player.pxPerSec,
  })

  const origHz = songData.f0Orig.hz
  const origHop = songData.f0Orig.hopSec
  const fixedHz = songData.f0Fixed.hz
  const fixedHop = songData.f0Fixed.hopSec
  const comparison = computeVocalComparisonState({
    variant,
    origHz,
    origHop,
    fixedHz,
    fixedHop,
    sentences: songData.sentences,
    sentencesFixed: songData.sentencesFixed,
    issues: song.issues,
    editedRegions: song.editedRegions,
    hasVocalEdits: song.hasVocalEdits,
    f0DiffRanges: f0DiffRanges.value,
    getIssueTimes: issueTimes,
  })
  const pxPerSemi = Math.max(1, f0H - 16) / Math.max(1e-6, player.midiMax - player.midiMin)

  drawLoopRegion(paint, {
    h,
    left,
    lyricH,
    loopOn: player.loopOn,
    loopStart: player.loopStart,
    loopEnd: player.loopEnd,
    viewStart: player.viewStart,
    pxPerSec: player.pxPerSec,
  })

  if (showF0) {
    drawF0SceneLayer(paint, {
      w,
      left,
      f0Top,
      f0H,
      f0Bottom,
      t0,
      t1,
      viewStart: player.viewStart,
      pxPerSec: player.pxPerSec,
      pxPerSemi,
      midiMin: player.midiMin,
      midiMax: player.midiMax,
      split,
      origHz,
      origHop,
      fixedHz,
      fixedHop,
      workHz: comparison.workHz,
      workHop: comparison.workHop,
      comparing: comparison.comparing,
      warpOn: comparison.warpOn,
      editedF0Ranges: comparison.editedF0Ranges,
      notes: songData.notes,
      timedWords: cachedTimedWords.value,
      toOrig,
      toViewTime: originalToViewTime.value,
      energyAt: (t) => Math.max(0, sampleWaveformAt(songData.waveform, origWfDur, toOrig, t)),
      yMidi,
    })
  }

  drawIssuesOverlay(paint, {
    h,
    left,
    lyricH,
    melTop,
    melH,
    f0Top,
    t0,
    t1,
    viewStart: player.viewStart,
    pxPerSec: player.pxPerSec,
    pxPerSemi,
    showF0,
    showMel,
    variant,
    comparing: comparison.comparing,
    selectedIssueId: player.selectedIssueId,
    issues: song.issues,
    workHz: comparison.workHz,
    workHop: comparison.workHop,
    fixedHz,
    fixedHop,
    isIssueVisible: issueVisible,
    getIssueTimes: issueTimes,
    mapOrigToView: originalToViewTime.value,
    yMidi,
  })

  cachedComparing = comparison.comparing
  cachedStretchSents = comparison.stretchSents

  drawStretchTrapezoids(paint, {
    w,
    h,
    left,
    lyricH,
    t0,
    t1,
    viewStart: player.viewStart,
    pxPerSec: player.pxPerSec,
    comparing: comparison.comparing,
    sentences: songData.sentences,
    sentencesFixed: songData.sentencesFixed,
  })
}

function timeAtClientX(clientX: number, canvasRect: DOMRect) {
  const plotX = Math.max(0, Math.min(player.viewWidthPx, clientX - canvasRect.left - AXIS_GUTTER))
  return player.viewStart + plotX / player.pxPerSec
}

function isInLyricLane(clientY: number, canvasRect: DOMRect) {
  return clientY - canvasRect.top >= canvasRect.height - LYRIC_LANE_H
}

const cachedTimedWords = computed<TimedWordRef[]>(() =>
  collectTimedWords(song.sentencesForVariant(player.variant)),
)

function snapMidiTime(t: number, altFree = false): number {
  return snapMidiTimePure(t, song.song?.bpm, player.pxPerSec, altFree)
}

function midiPitchAtClientY(clientY: number, rect: DOMRect, isDrum: boolean): number {
  const contentH = Math.max(40, rect.height - LYRIC_LANE_H)
  return midiPitchAtLocalY(clientY - rect.top, contentH, isDrum, player.midiMin, player.midiMax)
}

function hitMidiNote(clientX: number, clientY: number, rect: DOMRect) {
  return hitMidiNotePure({
    clientX,
    clientY,
    rect,
    isInstrumentalStem: isInstrumentalStem.value,
    midiEditMode: props.midiEditMode,
    pointerMode: player.pointerMode,
    stem: activeStem.value,
    midiData: activeStemMidi.value,
    viewStart: player.viewStart,
    viewEnd: player.viewEnd,
    pxPerSec: player.pxPerSec,
    midiMin: player.midiMin,
    midiMax: player.midiMax,
  })
}

function hitWordEdge(clientX: number, clientY: number, canvasRect: DOMRect) {
  return hitWordEdgePure({
    clientX,
    clientY,
    canvasRect,
    isInstrumentalStem: isInstrumentalStem.value,
    pointerMode: player.pointerMode,
    pxPerSec: player.pxPerSec,
    viewStart: player.viewStart,
    viewEnd: player.viewEnd,
    words: cachedTimedWords.value,
  })
}

function hitRhythmCaption(clientX: number, clientY: number, canvasRect: DOMRect) {
  return hitRhythmCaptionPure({
    clientX,
    clientY,
    canvasRect,
    isInstrumentalStem: isInstrumentalStem.value,
    pointerMode: player.pointerMode,
    pxPerSec: player.pxPerSec,
    viewStart: player.viewStart,
    viewEnd: player.viewEnd,
    selectedIssueId: player.selectedIssueId,
    hoveredRhythmIssueId: hoveredRhythmIssueId.value,
    captions: visibleRhythmCaptions.value,
  })
}

function wordAtTime(t: number, preferNearest = false): TimedWordRef | null {
  return wordAtTimePure(cachedTimedWords.value, t, player.pxPerSec, preferNearest)
}

function hitSelectionEdge(clientX: number, canvasRect: DOMRect): 'resize-start' | 'resize-end' | null {
  return hitSelectionEdgePure({
    clientX,
    canvasRect,
    selection: player.timelineSelection,
    pointerMode: player.pointerMode,
    viewStart: player.viewStart,
    pxPerSec: player.pxPerSec,
  })
}

function stopEdgePan() {
  if (edgePanRaf) cancelAnimationFrame(edgePanRaf)
  edgePanRaf = 0
}

function buildWordEdgePatches(g: WordEdgeGesture, nextTime: number): WordTimingPatch[] {
  return buildWordEdgePatchesPure(cachedTimedWords.value, {
    flatIdx: g.flatIdx,
    edge: g.edge,
    coupledFlatIdx: g.coupledFlatIdx,
    minTime: g.minTime,
    maxTime: g.maxTime,
    nextTime,
  })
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
    const layer = issueLayer(i)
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
  melCache.canvas = null
  melCache.imgData = null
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
