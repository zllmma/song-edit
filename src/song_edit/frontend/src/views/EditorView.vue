<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { computed, nextTick, ref, watch, onUnmounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import TransportBar from '@/components/editor/TransportBar.vue'
import OverviewMinimap from '@/components/editor/OverviewMinimap.vue'
import SentenceSidebar from '@/components/editor/SentenceSidebar.vue'
import StructureTimeline from '@/components/editor/StructureTimeline.vue'
import { useStructureEditor } from '@/composables/structureEditor'
import TrackCanvas from '@/components/editor/TrackCanvas.vue'
import TechniqueBar, { type SelectionWord } from '@/components/editor/TechniqueBar.vue'
import ArrangePanel from '@/components/editor/ArrangePanel.vue'
import type { AudioStem, MidiNote } from '@/api/types'
import { makeTimeMapper } from '@/utils/timeMap'
import { playMidiSequence, stopMidiPreview } from '@/utils/midiAudioPreview'
import {
  activateRepairRun,
  cancelJob,
  deleteRepairRun,
  exportUrl,
  fetchArrangeState,
  fetchMidiPreviewAudio,
  fetchRepairRuns,
  pollJob,
  renderMidiAccompaniment,
  resetToOriginal,
  saveArrangeChords,
  saveMixParams,
  saveStemMidi,
  sendChatStream,
  startAnalyze,
  startArrangeBeats,
  startStructure,
  saveStructure,
  type StructureSegment,
  startArrangeGenerate,
  startArrangeHarmonize,
  startArrangeRestyle,
  startMelody,
  startStretch,
  startTechnique,
  toAppError,
  type ArrangeGenerateRequest,
  type ArrangeRestyleRequest,
  type ArrangeState,
  type BeatGridInfo,
  type ChatStreamEvent,
  type ChordSegment,
  type MelodyRequest,
  type MidiInstrument,
  type RenderMidiRequest,
  type RepairRunSummary,
  type StretchRequest,
  type TechniqueRequest,
} from '@/api/client'
import PipelineStatusBar from '@/components/editor/PipelineStatusBar.vue'

const route = useRoute()
const router = useRouter()
const song = useSongStore()
const player = usePlayerStore()
const loading = ref(false)
const loadError = ref('')
let loadSeq = 0
const runs = ref<RepairRunSummary[]>([])
const currentRun = ref('')
const versionState = ref<'loading' | 'ready' | 'error'>('loading')

function bindPlayer() {
  if (!song.song) return
  player.resetForSong()
  if (song.song.mixParams) {
    player.setMixGains(song.song.mixParams.vocalGain, song.song.mixParams.accompGain)
  }
  player.viewLayer = 'both'
  const fixedReady = runs.value.length > 0 || song.fixedCount > 0 || Boolean(song.song.sentencesFixed?.length)
  player.bindAudio(
    song.audioOrigUrl,
    fixedReady ? song.audioFixedUrl : null,
    fixedReady ? song.audioFixedAccompUrl : null,
  )
  if (song.song.f0Orig) player.fitToF0(song.song.f0Orig.hz)
  player.selectedSentence = 0
  player.viewStart = Math.max(0, (song.song.sentences[0]?.start ?? 0) - 0.4)
}

watch(
  () => String(route.params.songId || ''),
  async (id) => {
    const seq = ++loadSeq
    if (!id) {
      void router.replace('/')
      return
    }
    if (song.songId === id && song.song) {
      bindPlayer()
      return
    }
    loading.value = true
    loadError.value = ''
    try {
      await song.openExisting(id)
      if (seq !== loadSeq) return
      bindPlayer()
    } catch (e) {
      if (seq !== loadSeq) return
      loadError.value = e instanceof Error ? e.message : String(e)
      void router.replace('/')
    } finally {
      if (seq === loadSeq) loading.value = false
    }
  },
  { immediate: true },
)

onUnmounted(() => {
  player.releaseAudio()
  song.unload()
})
type ChatTraceItem = {
  name?: string
  text: string
  state: 'running' | 'done' | 'error'
}

type ChatEntry = {
  id: number
  role: 'user' | 'assistant'
  text: string
  statusText?: string
  trace?: ChatTraceItem[]
  steps?: { label: string }[]
  warnings?: string[]
}

const prompt = ref('')
const promptInput = ref<HTMLInputElement | null>(null)
const conversation = ref<ChatEntry[]>([])
const conversationBox = ref<HTMLDivElement | null>(null)
const restoring = ref(false)
const showTechniqueBar = ref(false)
const showArrangePanel = ref(false)
const showBeatGrid = ref(true)
const arrangeState = ref<ArrangeState | null>(null)
const arrangeLoading = ref(false)
const staleBannerDismissed = ref(false)
let arrangeRequest = 0
let lastBeatGridFp: string | null = null
const midiEditMode = ref(false)
const midiInstrument = ref<MidiInstrument>('piano')
const midiPreviewPlaying = ref(false)
const midiPreviewLoading = ref(false)
const midiUndoMap = ref<Record<string, MidiNote[][]>>({})
const midiOrigMap = ref<Record<string, MidiNote[]>>({})
const activeChatJobId = ref<string | null>(null)
let midiPreviewAbort: AbortController | null = null
let midiPreviewAudio: HTMLAudioElement | null = null
let midiPreviewUrl: string | null = null
let activeAbort: AbortController | null = null
let cancellingJobId: string | null = null
let versionRequest = 0
let messageId = 0
let editorActive = true

const onNonVocalStem = computed(() => {
  if (!player.selectedStemId) return false
  const found = stems.value.find((s) => s.id === player.selectedStemId)
  const k = (found?.kind || '').toLowerCase()
  return k !== '' && k !== 'vocals' && k !== 'vocal'
})

const hasAccompaniment = computed(() => stems.value.some((s) => (s.kind || '').toLowerCase() === 'accompaniment'))

const activeStemObj = computed(() => {
  if (!onNonVocalStem.value || !player.selectedStemId) return null
  return stems.value.find((s) => s.id === player.selectedStemId) ?? null
})

const activeStemMidiNotes = computed<MidiNote[]>(() => {
  const sid = activeStemObj.value?.id
  if (!sid) return []
  return song.getStemMidi(sid, player.variant)?.notes ?? []
})

function midiHistoryKey(stemId: string): string {
  const version = player.variant === 'fixed' ? currentRun.value : 'orig'
  return `${version}:${stemId}`
}

const activeMidiDirty = computed(() => {
  const sid = activeStemObj.value?.id
  return Boolean(sid && (midiUndoMap.value[midiHistoryKey(sid)]?.length ?? 0) > 0)
})

const activeMidiCanUndo = computed(() => activeMidiDirty.value)

function stopMidiPreviewPlay() {
  if (midiPreviewAbort) {
    midiPreviewAbort.abort()
    midiPreviewAbort = null
  }
  if (midiPreviewAudio) {
    midiPreviewAudio.onended = null
    midiPreviewAudio.onerror = null
    midiPreviewAudio.pause()
    midiPreviewAudio.src = ''
    midiPreviewAudio = null
  }
  if (midiPreviewUrl) {
    URL.revokeObjectURL(midiPreviewUrl)
    midiPreviewUrl = null
  }
  stopMidiPreview()
  midiPreviewLoading.value = false
  midiPreviewPlaying.value = false
}

function onMidiNotesCommit(stemId: string, prevNotes: MidiNote[], nextNotes: MidiNote[]) {
  const key = midiHistoryKey(stemId)
  if (!midiOrigMap.value[key]) {
    midiOrigMap.value = { ...midiOrigMap.value, [key]: prevNotes.map((n) => ({ ...n })) }
  }
  const stack = [...(midiUndoMap.value[key] ?? []), prevNotes.map((n) => ({ ...n }))].slice(-40)
  midiUndoMap.value = { ...midiUndoMap.value, [key]: stack }
  if (song.songId && song.usingBackend) {
    void saveStemMidi(song.songId, stemId, nextNotes, midiInstrument.value, player.variant).catch(() => {})
  }
}

function undoMidiNotes() {
  const sid = activeStemObj.value?.id
  if (!sid) return
  const key = midiHistoryKey(sid)
  const stack = [...(midiUndoMap.value[key] ?? [])]
  const prev = stack.pop()
  if (!prev) return
  midiUndoMap.value = { ...midiUndoMap.value, [key]: stack }
  song.setStemMidiNotes(sid, prev, true, player.variant)
  if (song.songId && song.usingBackend) {
    void saveStemMidi(song.songId, sid, prev, midiInstrument.value, player.variant).catch(() => {})
  }
}

function resetMidiNotes() {
  const sid = activeStemObj.value?.id
  if (!sid) return
  const key = midiHistoryKey(sid)
  const orig = midiOrigMap.value[key]
  if (!orig) return
  midiUndoMap.value = { ...midiUndoMap.value, [key]: [] }
  song.setStemMidiNotes(sid, orig.map((n) => ({ ...n })), true, player.variant)
  if (song.songId && song.usingBackend) {
    void saveStemMidi(song.songId, sid, orig, midiInstrument.value, player.variant).catch(() => {})
  }
}

async function previewMidiNotes(payload: { instrument: MidiInstrument; reverb: number }) {
  stopMidiPreviewPlay()
  const notes = activeStemMidiNotes.value
  if (!notes.length) return
  const sel = player.timelineSelection
  const from = Math.max(0, sel ? sel.start : player.viewStart)
  const rawTo = sel ? sel.end : Math.min(player.viewEnd, player.viewStart + 16)
  const to = Math.min(from + 30, Math.max(from + 0.1, rawTo))
  const visible = notes.filter((n) => n.end > from && n.start < to)
  if (!visible.length) return
  player.pause()

  if (!song.usingBackend) {
    midiPreviewPlaying.value = true
    playMidiSequence(notes, from, to, payload.instrument, () => {
      midiPreviewPlaying.value = false
    })
    return
  }

  const controller = new AbortController()
  midiPreviewAbort = controller
  midiPreviewLoading.value = true
  try {
    const { blob } = await fetchMidiPreviewAudio(
      {
        instrument: payload.instrument,
        notes: visible,
        start: from,
        end: to,
        reverb: payload.reverb,
      },
      controller.signal,
    )
    if (controller.signal.aborted || !editorActive) return
    if (midiPreviewAbort === controller) midiPreviewAbort = null
    const url = URL.createObjectURL(blob)
    const audio = new Audio(url)
    midiPreviewUrl = url
    midiPreviewAudio = audio
    audio.onended = () => {
      stopMidiPreviewPlay()
    }
    audio.onerror = () => {
      stopMidiPreviewPlay()
    }
    midiPreviewLoading.value = false
    midiPreviewPlaying.value = true
    await audio.play()
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
    stopMidiPreviewPlay()
    reply('assistant', `MIDI 预听失败：${toAppError(e).message}`)
  }
}

watch(
  () => [player.selectedStemId, player.variant, midiInstrument.value],
  () => {
    stopMidiPreviewPlay()
  },
)

const selectionWords = computed<SelectionWord[]>(() => {
  const sel = player.timelineSelection
  if (!sel) return []
  const sents = song.sentencesForVariant(player.variant)
  const out: SelectionWord[] = []
  for (const s of sents) {
    if (s.end < sel.start - 0.02 || s.start > sel.end + 0.02) continue
    for (const w of s.words ?? []) {
      const txt = (w.text || '').trim()
      if (!txt) continue
      if (w.end > sel.start + 0.01 && w.start < sel.end - 0.01) {
        out.push({ text: txt, start: w.start, end: w.end })
      }
    }
  }
  return out
})

watch(() => player.timelineSelection, (sel) => {
  if (!sel) showTechniqueBar.value = false
})

async function applyRegionTechnique(payload: TechniqueRequest) {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return
  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const position = player.currentTime
  const layer = player.viewLayer
  try {
    song.stage = 'fix'
    song.progress = 10
    song.message = '正在对选区施加歌唱技巧处理…'
    const jobId = await startTechnique(id, payload, controller.signal)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    activeChatJobId.value = jobId
    const completed = await pollJob(
      jobId,
      (job) => {
        if (controller.signal.aborted || !editorActive || song.songId !== id) return
        song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
        song.progress = job.progress
        song.message = job.message
        song.waitingGpu = Boolean(job.waiting)
      },
      400,
      10 * 60 * 1000,
      controller.signal,
    )
    activeChatJobId.value = null
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    if (completed.status === 'cancelled') {
      song.stage = 'ready'
      song.waitingGpu = false
      song.message = completed.message || '已停止'
      reply('assistant', '已停止当前请求。')
      return
    }
    await song.openExisting(id)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    await refreshVersions(id)
    player.bindAudio(
      song.audioOrigUrl,
      hasFixedAudio.value ? song.audioFixedUrl : null,
      hasFixedAudio.value ? song.audioFixedAccompUrl : null,
    )
    player.viewLayer = layer
    if (completed.repair_run_id && hasFixedAudio.value) {
      player.selectMix('fixed')
    }
    await nextTick()
    player.seek(Math.min(position, song.song?.duration ?? position))
    reply('assistant', `已完成：${completed.message || '技巧处理完成'}（已记录到右侧操作历史）。`)
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
    song.stage = 'ready'
    song.waitingGpu = false
    reply('assistant', `技巧处理失败：${toAppError(e).message}`)
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

async function applyRegionStretch(payload: StretchRequest) {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return
  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const position = player.currentTime
  const layer = player.viewLayer
  try {
    song.stage = 'fix'
    song.progress = 12
    song.message = '正在调整节拍时长…'
    const jobId = await startStretch(id, payload, controller.signal)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    activeChatJobId.value = jobId
    const completed = await pollJob(
      jobId,
      (job) => {
        if (controller.signal.aborted || !editorActive || song.songId !== id) return
        song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
        song.progress = job.progress
        song.message = job.message
        song.waitingGpu = Boolean(job.waiting)
      },
      300,
      10 * 60 * 1000,
      controller.signal,
    )
    activeChatJobId.value = null
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    if (completed.status === 'cancelled') {
      song.stage = 'ready'
      song.waitingGpu = false
      song.message = completed.message || '已停止'
      reply('assistant', '已停止当前请求。')
      return
    }
    await song.openExisting(id)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    await refreshVersions(id)
    player.bindAudio(
      song.audioOrigUrl,
      hasFixedAudio.value ? song.audioFixedUrl : null,
      hasFixedAudio.value ? song.audioFixedAccompUrl : null,
    )
    player.viewLayer = layer
    if (completed.repair_run_id && hasFixedAudio.value) {
      player.selectMix('fixed')
    }
    const delta = payload.delta_sec ?? ((payload.delta_beats ?? 0) * (60 / (payload.bpm || song.song?.bpm || 120)))
    const newEnd = Math.min(song.song?.duration ?? payload.end + delta, Math.max(payload.start + 0.05, payload.end + delta))
    player.selectTimeRange(payload.start, newEnd)
    await nextTick()
    player.seek(Math.min(position, song.song?.duration ?? position))
    reply('assistant', `已完成：${completed.message || '节拍伸缩完成'}（已记录到右侧操作历史）。`)
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
    song.stage = 'ready'
    song.waitingGpu = false
    reply('assistant', `节拍伸缩失败：${toAppError(e).message}`)
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

async function applyRegionMelody(payload: MelodyRequest) {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return
  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const position = player.currentTime
  const layer = player.viewLayer
  try {
    song.stage = 'fix'
    song.progress = 12
    song.message = '正在执行改旋律合成…'
    const jobId = await startMelody(id, payload, controller.signal)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    activeChatJobId.value = jobId
    const completed = await pollJob(
      jobId,
      (job) => {
        if (controller.signal.aborted || !editorActive || song.songId !== id) return
        song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
        song.progress = job.progress
        song.message = job.message
        song.waitingGpu = Boolean(job.waiting)
      },
      300,
      10 * 60 * 1000,
      controller.signal,
    )
    activeChatJobId.value = null
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    if (completed.status === 'cancelled') {
      song.stage = 'ready'
      song.waitingGpu = false
      song.message = completed.message || '已停止'
      reply('assistant', '已停止当前请求。')
      return
    }
    await song.openExisting(id)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    await refreshVersions(id)
    player.bindAudio(
      song.audioOrigUrl,
      hasFixedAudio.value ? song.audioFixedUrl : null,
      hasFixedAudio.value ? song.audioFixedAccompUrl : null,
    )
    player.viewLayer = layer
    if (completed.repair_run_id && hasFixedAudio.value) {
      player.selectMix('fixed')
    }
    await nextTick()
    player.seek(Math.min(position, song.song?.duration ?? position))
    reply('assistant', `已完成：${completed.message || '改旋律完成'}（已记录到右侧操作历史）。`)
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
    song.stage = 'ready'
    song.waitingGpu = false
    reply('assistant', `改旋律失败：${toAppError(e).message}`)
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

async function applyMidiRender(payload: RenderMidiRequest) {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return
  stopMidiPreviewPlay()
  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const position = player.currentTime
  const layer = player.viewLayer
  try {
    const req: RenderMidiRequest = { ...payload }
    if (!req.pattern) {
      req.notes = activeStemMidiNotes.value.map((n) => ({ ...n }))
    }
    song.stage = 'fix'
    song.progress = 14
    song.message = '正在合成伴奏 MIDI 并融回伴奏…'
    const jobId = await renderMidiAccompaniment(id, req, controller.signal)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    activeChatJobId.value = jobId
    const completed = await pollJob(
      jobId,
      (job) => {
        if (controller.signal.aborted || !editorActive || song.songId !== id) return
        song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
        song.progress = job.progress
        song.message = job.message
        song.waitingGpu = Boolean(job.waiting)
      },
      300,
      10 * 60 * 1000,
      controller.signal,
    )
    activeChatJobId.value = null
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    if (completed.status === 'cancelled') {
      song.stage = 'ready'
      song.waitingGpu = false
      song.message = completed.message || '已停止'
      reply('assistant', '已停止当前请求。')
      return
    }
    if (req.stem_id) {
      const hKey = midiHistoryKey(req.stem_id)
      const nextUndo = { ...midiUndoMap.value }
      delete nextUndo[hKey]
      midiUndoMap.value = nextUndo
      const nextOrig = { ...midiOrigMap.value }
      delete nextOrig[hKey]
      midiOrigMap.value = nextOrig
    }
    await song.openExisting(id)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    await refreshVersions(id)
    player.bindAudio(
      song.audioOrigUrl,
      hasFixedAudio.value ? song.audioFixedUrl : null,
      hasFixedAudio.value ? song.audioFixedAccompUrl : null,
    )
    player.viewLayer = layer
    if (completed.repair_run_id && hasFixedAudio.value) {
      player.selectMix('fixed')
    }
    await nextTick()
    player.seek(Math.min(position, song.song?.duration ?? position))
    reply('assistant', `已完成：${completed.message || '伴奏 MIDI 渲染完成'}（已记录到右侧操作历史）。`)
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
    song.stage = 'ready'
    song.waitingGpu = false
    reply('assistant', `伴奏 MIDI 渲染失败：${toAppError(e).message}`)
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

function beatGridFingerprint(bg: BeatGridInfo | null | undefined): string {
  if (!bg) return ''
  const beats = bg.beats ?? []
  const downbeats = bg.downbeats ?? []
  if (!beats.length && !downbeats.length) return ''
  return JSON.stringify([bg.source, beats, downbeats])
}

async function loadArrangeState(id: string, opts: { detectBeatChange?: boolean } = {}) {
  const seq = ++arrangeRequest
  if (!id || !song.usingBackend) {
    arrangeState.value = null
    arrangeLoading.value = false
    song.setMeasuredBeats([])
    lastBeatGridFp = null
    return
  }
  arrangeLoading.value = true
  try {
    const data = await fetchArrangeState(id)
    if (seq !== arrangeRequest || id !== song.songId) return
    arrangeState.value = data
    const nextFp = beatGridFingerprint(data.beatGrid)
    song.setMeasuredBeats(data.beatGrid?.beats ?? [])
    if (opts.detectBeatChange && nextFp && lastBeatGridFp !== null && nextFp !== lastBeatGridFp) {
      song.markBeatsRecomputed()
      staleBannerDismissed.value = false
    }
    lastBeatGridFp = nextFp
  } catch {
    if (seq === arrangeRequest) {
      arrangeState.value = null
      song.setMeasuredBeats([])
    }
  } finally {
    if (seq === arrangeRequest) arrangeLoading.value = false
  }
}

function toggleArrangePanel() {
  showArrangePanel.value = !showArrangePanel.value
  if (showArrangePanel.value) {
    showTechniqueBar.value = false
    if (song.songId && !arrangeState.value && !arrangeLoading.value) {
      void loadArrangeState(song.songId)
    }
  }
}

function toggleTechniqueBar() {
  showTechniqueBar.value = !showTechniqueBar.value
  if (showTechniqueBar.value) {
    showArrangePanel.value = false
  }
}

async function handleArrangeSaveChords(segments: ChordSegment[]) {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return
  try {
    const saved = await saveArrangeChords(id, segments)
    if (!editorActive || song.songId !== id) return
    if (arrangeState.value) {
      arrangeState.value = { ...arrangeState.value, chords: saved }
    } else {
      void loadArrangeState(id)
    }
    reply('assistant', `已保存和弦轨（共 ${saved.segments.length} 个小节段），可直接点击「生成伴奏」按新和弦重编。`)
  } catch (e) {
    reply('assistant', `保存和弦失败：${toAppError(e).message}`)
  }
}

async function runArrangeJob(
  label: string,
  submitFn: (id: string, signal: AbortSignal) => Promise<string>,
  opts: { refreshAudio?: boolean } = {},
): Promise<boolean> {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return false
  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const position = player.currentTime
  const layer = player.viewLayer
  try {
    song.stage = 'fix'
    song.progress = 10
    song.message = `正在${label}…`
    const jobId = await submitFn(id, controller.signal)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return false
    activeChatJobId.value = jobId
    const completed = await pollJob(
      jobId,
      (job) => {
        if (controller.signal.aborted || !editorActive || song.songId !== id) return
        song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
        song.progress = job.progress
        song.message = job.message
        song.waitingGpu = Boolean(job.waiting)
      },
      400,
      15 * 60 * 1000,
      controller.signal,
    )
    activeChatJobId.value = null
    if (controller.signal.aborted || !editorActive || song.songId !== id) return false
    if (completed.status === 'cancelled') {
      song.stage = 'ready'
      song.waitingGpu = false
      song.message = completed.message || '已停止'
      reply('assistant', '已停止当前请求。')
      return false
    }
    await song.openExisting(id)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return false
    await loadArrangeState(id)
    if (opts.refreshAudio) {
      await refreshVersions(id)
      player.bindAudio(
        song.audioOrigUrl,
        hasFixedAudio.value ? song.audioFixedUrl : null,
        hasFixedAudio.value ? song.audioFixedAccompUrl : null,
      )
      player.viewLayer = layer
      if (completed.repair_run_id && hasFixedAudio.value) {
        player.selectMix('fixed')
      }
      await nextTick()
      player.seek(Math.min(position, song.song?.duration ?? position))
      const msg = `已完成：${completed.message || label}（已记录到右侧操作历史）。`
      reply('assistant', msg)
    } else {
      song.stage = 'ready'
      song.waitingGpu = false
      const msg = `已完成：${completed.message || label}。`
      reply('assistant', msg)
    }
    return true
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return false
    song.stage = 'ready'
    song.waitingGpu = false
    reply('assistant', `${label}失败：${toAppError(e).message}`)
    return false
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

async function detectStructure(audioOnly: boolean) {
  const revision = arrangeState.value?.structure?.revision ?? null
  await runArrangeJob('识别歌曲结构', (id, signal) => startStructure(id, revision, audioOnly, signal))
}

async function persistStructure(revision: string, rows: StructureSegment[]) {
  const id = song.songId
  if (!id || !arrangeState.value || restoring.value) return
  restoring.value = true
  try {
    const saved = await saveStructure(id, revision, rows)
    if (song.songId !== id || !arrangeState.value) return
    arrangeState.value.structure = saved
    if (song.song) song.song.sections = saved.segments.map((r, i) => ({
      start: r.start, label: r.label, end: saved.segments[i + 1]?.start ?? saved.duration,
    }))
    reply('assistant', '已保存歌曲结构和伴奏切点。')
  } catch (e) {
    if (song.songId === id) reply('assistant', '结构保存失败，草稿已保留。' + toAppError(e).message)
  } finally {
    if (song.songId === id) restoring.value = false
  }
}

async function handleArrangeDetectBeats() {
  await runArrangeJob('检测拍点', (id, signal) => startArrangeBeats(id, 'auto', signal))
}

async function handleReanalyzeIssues() {
  const id = song.songId
  if (!id || !song.usingBackend || restoring.value || running.value) return
  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const position = player.currentTime
  const layer = player.viewLayer
  const prevVariant = player.variant
  try {
    song.stage = 'analyze'
    song.progress = 15
    song.waitingGpu = false
    song.message = '按当前拍点重新检测音高与节奏…'
    const jobId = await startAnalyze(id, player.detectMode)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    activeChatJobId.value = jobId
    const completed = await pollJob(
      jobId,
      (job) => {
        if (controller.signal.aborted || !editorActive || song.songId !== id) return
        song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
        song.progress = job.progress
        song.message = job.message
        song.waitingGpu = Boolean(job.waiting)
      },
      400,
      10 * 60 * 1000,
      controller.signal,
    )
    activeChatJobId.value = null
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    if (completed.status === 'cancelled') {
      song.stage = 'ready'
      song.waitingGpu = false
      song.message = completed.message || '已停止'
      reply('assistant', '已停止当前请求。')
      return
    }
    song.clearBeatsRecomputed()
    staleBannerDismissed.value = false
    await song.openExisting(id)
    if (controller.signal.aborted || !editorActive || song.songId !== id) return
    if (player.selectedIssueId && !song.issues.some((i) => i.id === player.selectedIssueId)) {
      player.selectedIssueId = null
    }
    await loadArrangeState(id)
    await refreshVersions(id)
    player.bindAudio(
      song.audioOrigUrl,
      hasFixedAudio.value ? song.audioFixedUrl : null,
      hasFixedAudio.value ? song.audioFixedAccompUrl : null,
    )
    player.viewLayer = layer
    if (prevVariant === 'fixed' && hasFixedAudio.value) {
      player.selectMix('fixed')
    }
    await nextTick()
    player.seek(Math.min(position, song.song?.duration ?? position))
    reply('assistant', `已完成重新检测：共 ${song.issues.length} 处标注。`)
  } catch (e) {
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
    song.stage = 'ready'
    song.waitingGpu = false
    reply('assistant', `重新检测失败：${toAppError(e).message}`)
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

async function handleArrangeHarmonize(payload: { chord_style: string; chords_per_bar: number }) {
  await runArrangeJob('自动配和弦', (id, signal) => startArrangeHarmonize(id, payload, signal))
}

// Both generation workers operate on the active (possibly time-stretched) audio.
function activeRange<T extends ArrangeGenerateRequest | ArrangeRestyleRequest>(payload: T): T {
  const data = song.song
  if (player.variant === 'fixed' || !data?.sentencesFixed?.length || payload.start == null || payload.end == null) return payload
  const map = makeTimeMapper(data.sentences, data.sentencesFixed)
  return { ...payload, start: Math.max(0, map(payload.start)), end: map(payload.end) }
}

async function handleArrangeGenerate(payload: ArrangeGenerateRequest) {
  await runArrangeJob(
    '生成伴奏',
    (id, signal) => startArrangeGenerate(id, activeRange(payload), signal),
    { refreshAudio: true },
  )
}

async function handleArrangeRestyle(payload: ArrangeRestyleRequest) {
  await runArrangeJob(
    '润色伴奏',
    (id, signal) => startArrangeRestyle(id, activeRange(payload), signal),
    { refreshAudio: true },
  )
}

function handleArrangeSeek(time: number) {
  player.seek(Math.max(0, Math.min(time, song.song?.duration ?? time)))
}

function stopRequest() {
  const jid = activeChatJobId.value
  if (jid) {
    if (cancellingJobId === jid) return
    cancellingJobId = jid
    song.message = '正在停止…'
    void cancelJob(jid)
      .then((res) => {
        if (!editorActive || activeChatJobId.value !== jid) return
        if (res.message) song.message = res.message
      })
      .catch((e) => {
        if (!editorActive || activeChatJobId.value !== jid) return
        reply('assistant', `停止请求失败：${toAppError(e).message}`)
      })
      .finally(() => {
        if (cancellingJobId === jid) cancellingJobId = null
      })
    return
  }
  if (activeAbort) {
    activeAbort.abort()
    activeAbort = null
  }
  if (restoring.value) {
    restoring.value = false
    song.stage = 'ready'
    song.waitingGpu = false
    song.message = '已停止'
    reply('assistant', '已停止当前请求。')
  }
}

const versions = computed(() => runs.value.map((run, i) => ({ ...run, number: i + 1 })))
function formatSelectionTime(seconds: number) {
  const centiseconds = Math.round(seconds * 100)
  const mins = Math.floor(centiseconds / 6000)
  const secs = String(Math.floor(centiseconds / 100) % 60).padStart(2, '0')
  const frac = String(centiseconds % 100).padStart(2, '0')
  return mins + ':' + secs + '.' + frac
}

const stemKindNames = new Map([
  ['vocals', '人声'], ['vocal', '人声'], ['drums', '鼓组'], ['percussion', '打击乐'],
  ['bass', '贝斯'], ['piano', '钢琴'], ['epiano', '电钢琴'], ['keys', '键盘'],
  ['guitar', '吉他'], ['eguitar_clean', '清音电吉他'], ['eguitar_dist', '失真电吉他'],
  ['strings', '弦乐'], ['winds', '管乐'], ['brass', '铜管'], ['other', '其他乐器'],
  ['accompaniment', '伴奏'],
])
const stems = computed(() =>
  player.variant === 'fixed' && song.song?.stemsFixed?.length
    ? song.song.stemsFixed
    : (song.song?.stems ?? []),
)

function stemLabel(stem: AudioStem) {
  return stem.label ?? stemKindNames.get(stem.kind.toLowerCase()) ?? stem.kind
}

let mixSaveTimer: number | null = null
function persistMixParams() {
  const id = song.songId
  if (!id || !song.usingBackend) return
  if (mixSaveTimer != null) window.clearTimeout(mixSaveTimer)
  mixSaveTimer = window.setTimeout(() => {
    mixSaveTimer = null
    void saveMixParams(id, player.vocalGainDb, player.accompGainDb).catch(() => {})
  }, 350)
}

function resetMixGains() {
  player.setMixGains(0, 0)
  persistMixParams()
}

function formatDb(v: number) {
  return (v > 0 ? '+' : '') + v.toFixed(1) + ' dB'
}

const hasFixedAudio = computed(() => (Boolean(currentRun.value) || song.fixedCount > 0) && Boolean(song.audioFixedUrl))
const running = computed(() => ['align', 'detect', 'analyze', 'fix'].includes(song.stage))
const structureEditor = useStructureEditor(
  computed(() => arrangeState.value?.structure ?? null),
  computed(() => !song.usingBackend || running.value || restoring.value || arrangeLoading.value || !arrangeState.value),
)

function openStructureEditor() {
  structureEditor.showStructure.value = true
  if (!showArrangePanel.value) toggleArrangePanel()
}

async function refreshVersions(id: string) {
  const seq = ++versionRequest
  if (!id || !song.usingBackend) {
    runs.value = []
    currentRun.value = ''
    versionState.value = 'ready'
    return
  }
  versionState.value = 'loading'
  try {
    const state = await fetchRepairRuns(id)
    if (seq !== versionRequest || id !== song.songId) return
    runs.value = state.runs.filter((run) => run.status === 'success').sort((a, b) =>
      a.started_at.localeCompare(b.started_at) || a.run_id.localeCompare(b.run_id),
    )
    currentRun.value = state.current?.run_id ?? ''
    if (currentRun.value && song.audioFixedUrl) {
      player.bindAudio(song.audioOrigUrl, song.audioFixedUrl, song.audioFixedAccompUrl)
    } else if (!currentRun.value) {
      player.bindAudio(song.audioOrigUrl, null, null)
    }
    versionState.value = 'ready'
  } catch {
    if (seq === versionRequest) versionState.value = 'error'
  }
}

watch(() => song.songId, (id) => {
  if (activeAbort) {
    activeAbort.abort()
    activeAbort = null
  }
  activeChatJobId.value = null
  cancellingJobId = null
  restoring.value = false
  midiEditMode.value = false
  midiUndoMap.value = {}
  midiOrigMap.value = {}
  stopMidiPreviewPlay()
  prompt.value = ''
  conversation.value = []
  runs.value = []
  currentRun.value = ''
  arrangeState.value = null
  staleBannerDismissed.value = false
  lastBeatGridFp = null
  void refreshVersions(id ?? '')
  void loadArrangeState(id ?? '')
}, { immediate: true })

watch(() => song.stage, (stage) => {
  if (stage === 'ready' && song.songId) void refreshVersions(song.songId)
})

function operationTitle(run: RepairRunSummary & { number: number }) {
  const raw = (run.summary || '').trim() || `${run.issue_ids.length} 处修复`
  const cleaned = displayText(raw).trim()
  const hasInterval = /\d+(?:\.\d+)?\s*[–-]\s*\d+(?:\.\d+)?s/.test(cleaned)
  if (!hasInterval && run.regions?.length) {
    let lo = Number.POSITIVE_INFINITY
    let hi = Number.NEGATIVE_INFINITY
    for (const r of run.regions) {
      if (Array.isArray(r) && r.length >= 2) {
        lo = Math.min(lo, Number(r[0]))
        hi = Math.max(hi, Number(r[1]))
      }
    }
    if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) {
      return `#${run.number} ${cleaned}（${lo.toFixed(1)}–${hi.toFixed(1)}s）`
    }
  }
  return `#${run.number} ${cleaned}`
}

function versionDate(run: RepairRunSummary) {
  const date = new Date(run.finished_at || run.started_at)
  if (!Number.isFinite(date.getTime())) return ''
  return new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false,
  }).format(date)
}

function scrollConversationBottom() {
  void nextTick(() => {
    const box = conversationBox.value
    if (box) box.scrollTop = box.scrollHeight
  })
}

function reply(role: 'user' | 'assistant', text: string) {
  conversation.value.push({ id: ++messageId, role, text })
  scrollConversationBottom()
}

const switchingRunId = ref<string | null>(null)
const deletingRunId = ref<string | null>(null)

async function switchToVersion(runId: string | null, label: string): Promise<string> {
  const id = song.songId
  if (!id || versionState.value !== 'ready') return '操作历史暂时不可用，请稍后再试。'
  if ((runId ?? '') === currentRun.value) return '当前已处于这一步。'
  if (running.value || restoring.value) return '歌曲正在处理，完成后可以回退。'
  restoring.value = true
  switchingRunId.value = runId ?? '__orig__'
  try {
    const position = player.currentTime
    const layer = player.viewLayer
    player.pause()
    if (runId) {
      await activateRepairRun(id, runId)
    } else {
      await resetToOriginal(id)
    }
    if (!editorActive || song.songId !== id) return ''
    await song.openExisting(id)
    if (!editorActive || song.songId !== id) return ''
    await refreshVersions(id)
    if (song.song?.mixParams) {
      player.setMixGains(song.song.mixParams.vocalGain, song.song.mixParams.accompGain)
    }
    const fixedActive = Boolean(currentRun.value && song.audioFixedUrl)
    player.bindAudio(
      song.audioOrigUrl,
      fixedActive ? song.audioFixedUrl : null,
      fixedActive ? song.audioFixedAccompUrl : null,
    )
    player.viewLayer = layer
    player.selectMix(fixedActive ? 'fixed' : 'orig')
    await nextTick()
    player.seek(Math.min(position, song.song?.duration ?? position))
    return `已回到${label}。`
  } catch {
    if (editorActive && song.songId === id) void refreshVersions(id)
    return '这次未能确认回退结果，请查看右侧操作历史。'
  } finally {
    switchingRunId.value = null
    restoring.value = false
  }
}

async function onClickRollback(runId: string | null, label: string) {
  const msg = await switchToVersion(runId, label)
  if (editorActive && msg) reply('assistant', msg)
}

async function onClickDeleteVersion(runId: string, label: string) {
  const id = song.songId
  if (!id || running.value || restoring.value || deletingRunId.value !== null) return
  if (!window.confirm(`确认删除「${label}」？该版本快照将被删除，无法恢复。`)) {
    return
  }
  const deletingCurrent = runId === currentRun.value
  deletingRunId.value = runId
  restoring.value = true
  try {
    const position = player.currentTime
    const layer = player.viewLayer
    if (deletingCurrent) player.pause()
    const res = await deleteRepairRun(id, runId)
    if (!editorActive || song.songId !== id) return
    if (deletingCurrent) {
      await song.openExisting(id)
      if (!editorActive || song.songId !== id) return
      await refreshVersions(id)
      if (song.song?.mixParams) {
        player.setMixGains(song.song.mixParams.vocalGain, song.song.mixParams.accompGain)
      }
      const fixedActive = Boolean(currentRun.value && song.audioFixedUrl)
      player.bindAudio(
        song.audioOrigUrl,
        fixedActive ? song.audioFixedUrl : null,
        fixedActive ? song.audioFixedAccompUrl : null,
      )
      player.viewLayer = layer
      player.selectMix(fixedActive ? 'fixed' : 'orig')
      await nextTick()
      player.seek(Math.min(position, song.song?.duration ?? position))
      reply(
        'assistant',
        res.repair_run_id
          ? `已删除${label}，当前已切回上一版本。`
          : `已删除${label}，当前已回到原始状态。`,
      )
    } else {
      await refreshVersions(id)
      reply('assistant', `已删除${label}。`)
    }
  } catch (e) {
    if (editorActive && song.songId === id) void refreshVersions(id)
    reply('assistant', `删除失败：${toAppError(e).message}`)
  } finally {
    deletingRunId.value = null
    restoring.value = false
  }
}

async function handleCommand(text: string) {
  const id = song.songId
  if (!id || !song.usingBackend) {
    return '当前为本地示例模式，暂不支持编辑助手。请连接后端并上传歌曲后再试。'
  }
  if (running.value) return '歌曲正在处理，完成后再发指令。'

  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  const history = conversation.value
    .slice(-8, -1)
    .filter((entry) => entry.text.trim().length > 0)
    .map((entry) => ({ role: entry.role, content: entry.text }))

  const liveEntry: ChatEntry = {
    id: ++messageId,
    role: 'assistant',
    text: '',
    statusText: '思考中…',
    trace: [],
  }
  conversation.value.push(liveEntry)
  const live = conversation.value[conversation.value.length - 1]
  scrollConversationBottom()

  const handleStreamEvent = (ev: ChatStreamEvent) => {
    if (!live) return
    if (ev.type === 'status' && ev.text) {
      live.statusText = ev.text
    } else if (ev.type === 'tool') {
      const label = ev.text || ev.name || '调用工具…'
      live.statusText = label
      if (!live.trace) live.trace = []
      live.trace.push({ name: ev.name, text: label, state: 'running' })
    } else if (ev.type === 'tool_done') {
      const trace = live.trace ?? []
      const target = [...trace].reverse().find((t) => t.name === ev.name && t.state === 'running')
      if (target) {
        target.state = ev.ok === false ? 'error' : 'done'
        if (ev.text) target.text = `${target.text.replace(/…$/, '')}：${ev.text}`
      } else if (ev.text) {
        trace.push({ name: ev.name, text: ev.text, state: ev.ok === false ? 'error' : 'done' })
      }
      live.trace = trace
    }
    scrollConversationBottom()
  }

  try {
    const sel = player.timelineSelection
    const res = await sendChatStream(
      id,
      {
        message: text,
        history,
        selection: sel ? [sel.start, sel.end] : null,
      },
      handleStreamEvent,
      controller.signal,
    )
    if (controller.signal.aborted || !editorActive || song.songId !== id) return ''

    if (res.ui_action?.type === 'select') {
      player.selectTimeRange(res.ui_action.start, res.ui_action.end)
      player.jumpTo(res.ui_action.start, res.ui_action.end)
    }
    if (live) {
      live.statusText = ''
      live.text = res.say || ''
      const rawSteps = res.plan?.steps
      if (Array.isArray(rawSteps) && rawSteps.length) {
        live.steps = rawSteps.map((s) => ({
          label: String(s?.label || s?.action || ''),
        })).filter((s) => s.label)
      }
      const rawWarnings = res.plan?.warnings
      if (Array.isArray(rawWarnings) && rawWarnings.length) {
        live.warnings = rawWarnings.map((w) => String(w)).filter(Boolean)
      }
      scrollConversationBottom()
    } else if (res.say) {
      reply('assistant', res.say)
    }

    if (res.job_id) {
      activeChatJobId.value = res.job_id
      const position = player.currentTime
      const layer = player.viewLayer
      song.stage = 'fix'
      song.progress = 10
      song.message = res.say || '正在执行编辑任务…'
      const completed = await pollJob(
        res.job_id,
        (job) => {
          if (controller.signal.aborted || !editorActive || song.songId !== id) return
          song.stage = (job.stage === 'ready' ? 'ready' : job.stage) as typeof song.stage
          song.progress = job.progress
          song.message = job.message
          song.waitingGpu = Boolean(job.waiting)
        },
        400,
        10 * 60 * 1000,
        controller.signal,
      )
      activeChatJobId.value = null
      if (controller.signal.aborted || !editorActive || song.songId !== id) return ''
      if (completed.status === 'cancelled') {
        song.stage = 'ready'
        song.waitingGpu = false
        song.message = completed.message || '已停止'
        return '已停止当前请求。'
      }
      await song.openExisting(id)
      if (controller.signal.aborted || !editorActive || song.songId !== id) return ''
      await refreshVersions(id)
      void loadArrangeState(id, { detectBeatChange: true })
      if (song.song?.mixParams) {
        player.setMixGains(song.song.mixParams.vocalGain, song.song.mixParams.accompGain)
      }
      player.bindAudio(
        song.audioOrigUrl,
        hasFixedAudio.value ? song.audioFixedUrl : null,
        hasFixedAudio.value ? song.audioFixedAccompUrl : null,
      )
      player.viewLayer = layer
      if (completed.repair_run_id && hasFixedAudio.value) {
        player.selectMix('fixed')
      }
      await nextTick()
      player.seek(Math.min(position, song.song?.duration ?? position))
      const doneMsg = completed.message || '处理完成'
      return completed.repair_run_id ? `已完成：${doneMsg}（已记录到右侧操作历史）。` : `已完成：${doneMsg}。`
    }
    return ''
  } catch (e) {
    if (live) {
      live.statusText = ''
      if (!live.text && (!live.trace || !live.trace.length)) {
        const idx = conversation.value.findIndex((item) => item.id === live.id)
        if (idx >= 0) conversation.value.splice(idx, 1)
      }
    }
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) {
      return ''
    }
    song.stage = 'ready'
    song.waitingGpu = false
    const errMsg = `执行失败：${toAppError(e).message}`
    if (live && !live.text) {
      live.text = errMsg
      return ''
    }
    return errMsg
  } finally {
    if (activeAbort === controller) activeAbort = null
    activeChatJobId.value = null
    restoring.value = false
  }
}

async function submit() {
  const text = prompt.value.trim()
  if (!text || restoring.value) return
  prompt.value = ''
  reply('user', text)
  const answer = await handleCommand(text)
  if (editorActive && answer) reply('assistant', answer)
}

const assistantQuickPrompts: ReadonlyArray<{ label: string; prompt: string }> = [
  { label: '抒情柔化', prompt: '把这段唱得更抒情柔和一些' },
  { label: '干声净化', prompt: '把这段呼吸声和齿音清理干净' },
  { label: '副歌提气', prompt: '把这段唱得更有爆发力' },
  { label: '流行钢琴伴奏', prompt: '用流行抒情钢琴弦乐风格重新编配这段伴奏' },
  { label: '伴奏改色·爵士', prompt: '把这段伴奏改色成温暖爵士风，保持节拍对齐' },
  { label: '摇滚重编', prompt: '把这段伴奏重编成更有张力的摇滚乐队风格' },
]

async function useQuickPrompt(text: string) {
  if (restoring.value) return
  prompt.value = text
  await nextTick()
  promptInput.value?.focus()
}

const assistantProfileTags = computed<string[]>(() => {
  const data = song.song
  if (!data) return []
  const prof = data.musicProfile
  const tags: string[] = []
  const keyName = prof?.key?.name
  if (keyName) tags.push(keyName)
  const bpm = prof?.bpm ?? data.bpm
  const ts = prof?.time_signature || data.timeSignature || '4/4'
  if (bpm && Number.isFinite(bpm)) {
    tags.push(`${Math.round(Number(bpm))} BPM · ${ts}`)
  } else if (ts) {
    tags.push(ts)
  }
  const lo = prof?.vocal_range?.low_name
  const hi = prof?.vocal_range?.high_name
  if (lo && hi) tags.push(`音域 ${lo}–${hi}`)
  if (typeof prof?.chord_count === 'number' && prof.chord_count > 0) {
    tags.push(`${prof.chord_count} 段和弦`)
  }
  return tags
})

onUnmounted(() => {
  editorActive = false
  stopMidiPreviewPlay()
  if (mixSaveTimer != null) {
    window.clearTimeout(mixSaveTimer)
    mixSaveTimer = null
  }
  if (activeAbort) {
    activeAbort.abort()
    activeAbort = null
  }
  activeChatJobId.value = null
  cancellingJobId = null
  versionRequest++
})
</script>

<template>
  <div v-if="song.song && song.songId === String(route.params.songId || '')" class="editor">
    <TransportBar />
    <OverviewMinimap />
    <div class="workspace">
      <aside class="left-rail" aria-label="音轨与歌词">
        <section class="panel tracks">
          <header class="panel-heading"><h2>音轨</h2><span v-if="stems.length">{{ stems.length }} 条分轨</span></header>
          <div class="tracks-list">
            <button
              class="track"
              :class="{ selected: player.variant === 'orig' && !player.selectedStemId, 'scope-active': player.variant === 'orig' && Boolean(player.selectedStemId) }"
              :aria-pressed="player.variant === 'orig' && !player.selectedStemId"
              @click="player.selectMix('orig')"
            >
              <span class="track-icon" aria-hidden="true">∿</span>
              <span class="track-title">原始音频</span>
              <i v-if="player.variant === 'orig' && !player.selectedStemId" class="active-dot" aria-hidden="true"></i>
            </button>
            <button
              v-if="hasFixedAudio"
              class="track"
              :class="{ selected: player.variant === 'fixed' && !player.selectedStemId, 'scope-active': player.variant === 'fixed' && Boolean(player.selectedStemId) }"
              :aria-pressed="player.variant === 'fixed' && !player.selectedStemId"
              @click="player.selectMix('fixed')"
            >
              <span class="track-icon repaired" aria-hidden="true">∿</span>
              <span class="track-title">修复结果</span>
              <i v-if="player.variant === 'fixed' && !player.selectedStemId" class="active-dot" aria-hidden="true"></i>
            </button>
            <div v-if="hasFixedAudio && player.variant === 'fixed' && !player.selectedStemId" class="live-mixer" aria-label="实时双轨混听">
              <div class="mixer-modes">
                <button type="button" :class="{ active: player.mixMonitorMode === 'both' }" @click="player.mixMonitorMode = 'both'">混音</button>
                <button type="button" :class="{ active: player.mixMonitorMode === 'vocals' }" @click="player.mixMonitorMode = 'vocals'">只听人声</button>
                <button type="button" :class="{ active: player.mixMonitorMode === 'accomp' }" :disabled="!hasAccompaniment" @click="player.mixMonitorMode = 'accomp'">只听伴奏</button>
              </div>
              <label class="mixer-fader">
                <span>人声</span>
                <input v-model.number="player.vocalGainDb" type="range" min="-18" max="12" step="0.5" @input="persistMixParams" />
                <em>{{ formatDb(player.vocalGainDb) }}</em>
              </label>
              <label v-if="hasAccompaniment" class="mixer-fader">
                <span>伴奏</span>
                <input v-model.number="player.accompGainDb" type="range" min="-24" max="12" step="0.5" @input="persistMixParams" />
                <em>{{ formatDb(player.accompGainDb) }}</em>
              </label>
              <div v-if="player.mixLoading || player.mixError || player.vocalGainDb !== 0 || player.accompGainDb !== 0" class="mixer-foot">
                <span v-if="player.mixLoading">正在准备双轨…</span>
                <span v-else-if="player.mixError" class="mixer-err">{{ player.mixError }}</span>
                <button v-if="player.vocalGainDb !== 0 || player.accompGainDb !== 0" type="button" class="mixer-reset" @click="resetMixGains">归零</button>
              </div>
            </div>
            <div class="stem-group">
              <h3>{{ player.variant === 'fixed' && hasFixedAudio ? '分离音轨（修复结果）' : '分离音轨（原始音频）' }}</h3>
              <p v-if="!stems.length" class="stems-empty">暂无分轨结果</p>
              <button
                v-for="stem in stems"
                :key="stem.id"
                type="button"
                class="track stem"
                :class="{ selected: player.selectedStemId === stem.id }"
                :aria-pressed="player.selectedStemId === stem.id"
                :title="stemLabel(stem)"
                @click="player.selectStem(stem)"
              >
                <span class="track-icon stem-icon" aria-hidden="true">∿</span>
                <span class="track-title">{{ stemLabel(stem) }}</span>
                <span v-if="stem.updated" class="stem-updated">已更新</span>
                <i v-if="player.selectedStemId === stem.id" class="active-dot" aria-hidden="true"></i>
              </button>
              <p v-if="player.stemError" class="stem-error" role="status">{{ player.stemError }}</p>
            </div>
          </div>
        </section>
        <section class="panel lyrics">
          <header class="panel-heading"><h2>歌词</h2><span>{{ song.displaySentences.length }} 句</span></header>
          <SentenceSidebar />
        </section>
      </aside>

      <main class="center">
        <section class="panel analysis">
          <header class="panel-heading">
            <div class="analysis-heading">
              <h2>谱面分析</h2>
              <button
                type="button"
                class="arrange-trigger"
                :class="{ active: showArrangePanel }"
                :disabled="!song.usingBackend"
                title="编辑歌曲结构、拍点和和弦，生成或润色伴奏"
                @click="toggleArrangePanel"
              >♫ 伴奏编辑</button>
              <button
                type="button"
                class="grid-trigger"
                :class="{ active: showBeatGrid }"
                :title="arrangeState?.beatGrid ? `显示/隐藏节拍网格（${arrangeState.beatGrid.bpm.toFixed(1)} BPM · ${arrangeState.beatGrid.downbeats?.length ?? 0} 小节强拍）` : '显示/隐藏节拍与小节强拍网格'"
                @click="showBeatGrid = !showBeatGrid"
              >⊞ 节拍网格</button>
              <span v-if="!player.timelineSelection" class="gesture-hint">滚轮缩放 · 拖谱面或下方歌词选区</span>
              <div v-else class="selection-readout">
                <span>{{ formatSelectionTime(player.timelineSelection.start) }} – {{ formatSelectionTime(player.timelineSelection.end) }} · {{ (player.timelineSelection.end - player.timelineSelection.start).toFixed(1) }}s</span>
                <button
                  type="button"
                  class="tech-trigger"
                  :class="{ active: showTechniqueBar }"
                  :disabled="!song.usingBackend || onNonVocalStem"
                  :title="onNonVocalStem ? '请切换回人声或原曲轨进行选区处理' : '对当前选区施加歌唱技巧、节拍伸缩或快速改旋律'"
                  @click="toggleTechniqueBar"
                >✦ 选区处理</button>
                <button type="button" aria-label="试听选区" title="试听选区" @click="player.playTimeRange()">▶</button>
                <button type="button" aria-label="清除选区" title="清除选区" @click="player.clearTimeRange()">×</button>
              </div>
            </div>
            <div class="legend" aria-label="谱面图例">
              <template v-if="player.variant === 'fixed'">
                <span><i class="legend-curve-before"></i>改前 F0</span>
                <span><i class="legend-curve-after"></i>改后 F0</span>
              </template>
              <span v-else><i class="legend-curve"></i>检测音高</span>
              <span v-if="player.viewLayer !== 'mel' && song.song.notes.length"><i class="legend-note"></i>{{ player.variant === 'fixed' ? '原始音符' : '检测音符' }}</span>
              <span><i class="legend-mark"></i>检测标注</span>
              <span v-if="showBeatGrid"><i class="legend-beat"></i>小节/拍点</span>
            </div>
          </header>
          <ArrangePanel
            v-show="showArrangePanel"
            :key="song.songId ?? undefined"
            :state="arrangeState"
            :editor="structureEditor"
            :loading="arrangeLoading"
            :busy="restoring"
            :disabled="!song.usingBackend || running"
            :selection="player.timelineSelection"
            :duration="song.song?.duration || 0"
            :rhythm-stale="Boolean(song.rhythmStaleReason)"
            :rhythm-stale-message="song.rhythmStaleMessage"
            @detect-beats="handleArrangeDetectBeats"
            @detect-structure="detectStructure"
            @save-structure="persistStructure"
            @reanalyze-issues="handleReanalyzeIssues"
            @harmonize="handleArrangeHarmonize"
            @save-chords="handleArrangeSaveChords"
            @generate="handleArrangeGenerate"
            @restyle="handleArrangeRestyle"
            @seek="handleArrangeSeek"
            @stop="stopRequest"
            @close="showArrangePanel = false"
          />
          <div
            v-if="!showArrangePanel && song.rhythmStaleReason && !staleBannerDismissed"
            class="rhythm-stale-banner"
            role="status"
          >
            <span>⚠ {{ song.rhythmStaleMessage }}</span>
            <div class="rhythm-stale-actions">
              <button
                type="button"
                class="rhythm-stale-btn"
                :disabled="!song.usingBackend || running || restoring"
                @click="handleReanalyzeIssues"
              >↻ 重新检测</button>
              <button
                type="button"
                class="rhythm-stale-close"
                title="暂时收起提示"
                @click="staleBannerDismissed = true"
              >×</button>
            </div>
          </div>
          <TechniqueBar
            v-else-if="showTechniqueBar && player.timelineSelection && !onNonVocalStem"
            :start="player.timelineSelection.start"
            :end="player.timelineSelection.end"
            :words="selectionWords"
            :bpm="song.song?.bpm || 120"
            :has-accompaniment="hasAccompaniment"
            :busy="restoring"
            :disabled="!song.usingBackend || running"
            @apply="applyRegionTechnique"
            @stretch="applyRegionStretch"
            @melody="applyRegionMelody"
            @stop="stopRequest"
            @close="showTechniqueBar = false"
          />
          <TrackCanvas
            :midi-edit-mode="false"
            :midi-instrument="midiInstrument"
            :beat-grid="arrangeState?.beatGrid ?? null"
            :show-beat-grid="showBeatGrid"
            @midi-notes-commit="onMidiNotesCommit"
          >
            <StructureTimeline
              v-if="song.usingBackend"
              :key="song.songId ?? undefined"
              :editor="structureEditor"
              @edit="openStructureEditor"
              @detect="detectStructure(false)"
            />
          </TrackCanvas>
        </section>

        <section class="panel assistant" aria-label="编辑助手">
          <header class="panel-heading assistant-heading">
            <div class="assistant-title-wrap">
              <span class="assistant-icon" aria-hidden="true">✦</span>
              <h2>编辑助手</h2>
              <span class="assistant-sub">改词 · 改旋律 · 修音 · 伴奏重编 · 混音</span>
            </div>
            <span class="assistant-scope">
              {{
                player.timelineSelection
                  ? `选区 ${formatSelectionTime(player.timelineSelection.start)} – ${formatSelectionTime(player.timelineSelection.end)}`
                  : '未选区 · 可按歌词或秒数定位'
              }}
            </span>
          </header>
          <div class="assistant-body">
            <div class="assistant-main">
              <div ref="conversationBox" class="conversation" role="log" aria-label="对话记录">
                <p v-if="!conversation.length" class="conversation-empty">
                  输入自然语言指令，或点击右侧快捷指令填入；支持单步微调与多步原子执行。
                </p>
                <div v-for="entry in conversation" :key="entry.id" class="chat-item" :class="entry.role">
                  <div v-if="entry.trace?.length" class="chat-trace">
                    <span v-for="(item, i) in entry.trace" :key="i" class="trace-chip" :class="item.state">
                      {{ item.state === 'running' ? '⏳' : item.state === 'error' ? '⚠' : '✓' }} {{ displayText(item.text) }}
                    </span>
                  </div>
                  <p v-if="entry.text">{{ entry.role === 'user' ? entry.text : displayText(entry.text) }}</p>
                  <p v-else-if="entry.statusText" class="chat-status">{{ displayText(entry.statusText) }}</p>
                  <ol v-if="entry.steps?.length" class="chat-steps">
                    <li v-for="(step, idx) in entry.steps" :key="idx">{{ idx + 1 }}. {{ displayText(step.label) }}</li>
                  </ol>
                  <ul v-if="entry.warnings?.length" class="chat-warnings">
                    <li v-for="(w, idx) in entry.warnings" :key="idx">⚠ {{ displayText(w) }}</li>
                  </ul>
                </div>
              </div>
              <form class="composer" @submit.prevent="submit">
                <input
                  ref="promptInput"
                  v-model="prompt"
                  aria-label="输入编辑指令"
                  placeholder="试试：把这段唱得更抒情 / 用流行钢琴重编这段伴奏 / 把副歌伴奏改色成电影弦乐风…"
                  maxlength="400"
                  :disabled="restoring"
                />
                <button v-if="restoring" type="button" class="stop-btn" @click="stopRequest">■ 停止</button>
                <button v-else type="submit" :disabled="!prompt.trim()">发送 ↑</button>
              </form>
            </div>
            <aside class="assistant-side" aria-label="歌曲画像与快捷指令">
              <div class="side-block">
                <span class="side-title">歌曲画像</span>
                <div v-if="assistantProfileTags.length" class="profile-tags">
                  <span v-for="tag in assistantProfileTags" :key="tag" class="profile-tag">{{ tag }}</span>
                </div>
                <span v-else class="side-muted">尚未提取乐理画像</span>
              </div>
              <div class="side-block">
                <span class="side-title">快捷指令</span>
                <div class="quick-chips">
                  <button
                    v-for="item in assistantQuickPrompts"
                    :key="item.label"
                    type="button"
                    class="quick-chip"
                    :disabled="restoring"
                    title="点击填入指令框，按回车发送"
                    @click="useQuickPrompt(item.prompt)"
                  >{{ item.label }}</button>
                </div>
              </div>
            </aside>
          </div>
        </section>
      </main>

      <aside class="panel versions" aria-label="操作历史">
        <header class="panel-heading">
          <h2>操作历史</h2>
          <span v-if="versions.length">{{ versions.length }} 步</span>
        </header>
        <p v-if="versionState === 'loading'" class="versions-info" role="status">读取操作历史…</p>
        <p v-else-if="versionState === 'error'" class="versions-info" role="status">暂时无法读取操作历史。</p>
        <p v-else-if="!versions.length" class="versions-info">执行编辑操作后，会在这里自动记录并支持回退或导出 WAV。</p>
        <ol v-if="versions.length && versionState === 'ready'" class="version-list">
          <li v-for="version in [...versions].reverse()" :key="version.run_id">
            <i class="version-dot" :class="{ current: version.run_id === currentRun }" aria-hidden="true"></i>
            <div class="version-body">
              <div class="version-top">
                <strong :title="operationTitle(version)">{{ operationTitle(version) }}</strong>
                <span v-if="version.run_id === currentRun" class="current-label">当前</span>
              </div>
              <small>{{ versionDate(version) }}</small>
              <div class="version-actions">
                <button
                  v-if="version.run_id !== currentRun"
                  type="button"
                  class="version-rollback"
                  :disabled="restoring || running"
                  @click="onClickRollback(version.run_id, '操作 #' + version.number)"
                >{{ switchingRunId === version.run_id ? '切换中…' : '↺ 回到此步' }}</button>
                <a
                  v-if="song.songId"
                  class="version-download"
                  :href="exportUrl(song.songId, { runId: version.run_id, vocalGain: player.vocalGainDb, accompGain: player.accompGainDb })"
                  :aria-label="'导出操作 #' + version.number + ' 的 WAV'"
                  download
                >↓ 导出</a>
                <button
                  type="button"
                  class="version-delete"
                  :disabled="restoring || running || deletingRunId !== null"
                  :aria-label="'删除操作 #' + version.number"
                  @click="onClickDeleteVersion(version.run_id, '操作 #' + version.number)"
                >{{ deletingRunId === version.run_id ? '删除中…' : '删除' }}</button>
              </div>
            </div>
          </li>
          <li>
            <i class="version-dot" :class="{ current: !currentRun }" aria-hidden="true"></i>
            <div class="version-body">
              <div class="version-top">
                <strong>原始状态</strong>
                <span v-if="!currentRun" class="current-label">当前</span>
              </div>
              <small>未编辑的原始人声与伴奏</small>
              <div v-if="currentRun" class="version-actions">
                <button
                  type="button"
                  class="version-rollback"
                  :disabled="restoring || running"
                  @click="onClickRollback(null, '原始状态')"
                >{{ switchingRunId === '__orig__' ? '切换中…' : '↺ 回到此步' }}</button>
              </div>
            </div>
          </li>
        </ol>
      </aside>
    </div>
    <PipelineStatusBar />
  </div>
  <div v-else-if="loading" class="boot">正在打开歌曲…</div>
  <div v-else-if="loadError" class="boot">{{ displayText(loadError) }}</div>
</template>

<style scoped>
.editor {
  height: 100%;
  min-height: 0;
  display: flex;
  flex-direction: column;
  background: radial-gradient(ellipse at 50% 0%, #ebe7fa, #f5f3fc 78%);
}
.workspace {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: clamp(180px, 16vw, 234px) minmax(0, 1fr) clamp(170px, 15vw, 218px);
  gap: 12px;
  padding: 12px;
}
.left-rail, .center { display: grid; gap: 12px; min-width: 0; min-height: 0; }
.left-rail { grid-template-rows: auto minmax(0, 1fr); }
.center { grid-template-rows: minmax(330px, 1fr) clamp(176px, 24vh, 236px); }
.panel { background: var(--bg-2); border: 1px solid var(--line); border-radius: 16px; box-shadow: var(--shadow); min-width: 0; min-height: 0; overflow: hidden; }
.panel-heading { display: flex; align-items: center; justify-content: space-between; gap: 8px; min-height: 42px; padding: 8px 13px; background: linear-gradient(180deg, #fff, #fcfbff); border-bottom: 1px solid var(--line); }
h2 { font-size: 13px; font-weight: 720; color: var(--text); }
.panel-heading > span { font-size: 11px; color: var(--text-dim); white-space: nowrap; }
.tracks { display: flex; flex-direction: column; max-height: min(50vh, 365px); }
.tracks-list { min-height: 0; overflow-y: auto; padding: 3px 0 6px; }
.track { margin: 4px 7px; padding: 5px 8px; width: calc(100% - 14px); min-height: 35px; display: flex; align-items: center; gap: 9px; text-align: left; border: 1px solid transparent; border-radius: 9px; background: transparent; color: var(--text); }
.track.selected { background: #efebff; border-color: #c8bdf5; }
.track.scope-active { background: #f7f4ff; border-color: #e2daf8; }
.track-title { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 12px; font-weight: 600; }
.track-icon { display: grid; place-items: center; border-radius: 5px; width: 22px; height: 22px; flex: 0 0 22px; background: #e7e0ff; color: #5144cc; font-size: 17px; line-height: 1; }
.track-icon.repaired { background: #e5ebff; color: #334aba; }
.live-mixer { margin: 2px 9px 6px; padding: 7px 8px; border-radius: 9px; background: #f6f3ff; border: 1px solid #dfd7fa; display: flex; flex-direction: column; gap: 5px; }
.mixer-modes { display: grid; grid-template-columns: repeat(3, 1fr); border: 1px solid #d5ccf5; border-radius: 6px; overflow: hidden; background: #fff; }
.mixer-modes button { padding: 3px 2px; border: 0; border-right: 1px solid #e7e1fa; border-radius: 0; background: transparent; color: #524b7f; font-size: 10px; font-weight: 600; min-height: 22px; }
.mixer-modes button:last-child { border-right: 0; }
.mixer-modes button.active { background: #5144cc; color: #fff; }
.mixer-modes button:disabled { opacity: 0.4; cursor: not-allowed; }
.mixer-fader { display: grid; grid-template-columns: 28px minmax(0, 1fr) 44px; align-items: center; gap: 5px; font-size: 10px; color: #4e4778; }
.mixer-fader input[type='range'] { width: 100%; accent-color: #5144cc; margin: 0; }
.mixer-fader em { font-style: normal; text-align: right; font-variant-numeric: tabular-nums; color: #5b5290; }
.mixer-foot { display: flex; align-items: center; justify-content: space-between; font-size: 10px; color: #6a6296; }
.mixer-err { color: var(--danger); }
.mixer-reset { margin-left: auto; padding: 1px 6px; min-height: 18px; font-size: 10px; border-radius: 4px; border: 1px solid #d4c9f5; background: #fff; color: #5144cc; }
.stem-group { margin: 5px 0 0; border-top: 1px solid var(--line); padding-top: 6px; }
.stem-updated { flex: none; color: #346960; background: #e1f4ee; font-size: 10px; padding: 2px 6px; border-radius: 5px; }
.stem-group h3 { margin: 0 13px 2px; font-size: 11px; font-weight: 600; color: var(--text-dim); }
.stem-icon { color: #5d4db3; background: #f1edfc; }
.stems-empty, .stem-error { margin: 6px 13px; color: var(--text-dim); font-size: 11px; }
.stem-error { color: var(--danger); }
.active-dot { flex: none; width: 6px; height: 6px; background: var(--accent); border-radius: 50%; margin-left: auto; }
.lyrics, .analysis { display: flex; flex-direction: column; }
.analysis-heading { display: flex; align-items: center; flex-wrap: wrap; gap: 4px 11px; min-width: 0; }
.arrange-trigger { padding: 2px 9px; min-height: 24px; border-radius: 6px; border: 1px solid #c9bdf4; background: #f4f0ff; color: #4a3bb8; font-size: 11px; font-weight: 660; white-space: nowrap; }
.arrange-trigger:hover:not(:disabled) { background: #e8e0ff; border-color: #9e8ef0; color: #362598; }
.arrange-trigger.active { background: #5144cc; border-color: #5144cc; color: #fff; }
.arrange-trigger:disabled { opacity: 0.45; cursor: not-allowed; }
.grid-trigger { padding: 2px 8px; min-height: 24px; border-radius: 6px; border: 1px solid #d5ccf5; background: #fff; color: #5b5290; font-size: 11px; font-weight: 600; white-space: nowrap; }
.grid-trigger:hover { background: #f2eeff; border-color: #b4a6f0; color: #3d2ea3; }
.grid-trigger.active { background: #ebe5ff; border-color: #9e8ef0; color: #4332a8; }
.rhythm-stale-banner { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; padding: 5px 12px; border-bottom: 1px dashed #e2b857; background: #fffbeb; color: #8a4b08; font-size: 11px; line-height: 1.4; }
.rhythm-stale-actions { display: inline-flex; align-items: center; gap: 6px; margin-left: auto; }
.rhythm-stale-btn { padding: 2px 8px; min-height: 22px; border-radius: 5px; border: 1px solid #d99b26; background: #fff; color: #92400e; font-size: 11px; font-weight: 650; cursor: pointer; white-space: nowrap; }
.rhythm-stale-btn:hover:not(:disabled) { background: #b45309; border-color: #b45309; color: #fff; }
.rhythm-stale-btn:disabled { opacity: 0.45; cursor: not-allowed; }
.rhythm-stale-close { border: 0; background: transparent; color: #a16207; font-size: 15px; line-height: 1; padding: 0 3px; cursor: pointer; }
.rhythm-stale-close:hover { color: #713f12; }
.gesture-hint { color: var(--text-dim); font-size: 11px; }
.selection-readout { display: inline-flex; align-items: center; gap: 5px; padding-left: 7px; border: 1px solid #c1b3f1; border-radius: 5px; color: #433090; background: #eee9fd; font-size: 11px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.selection-readout button { color: inherit; background: transparent; border: 0; border-radius: 0; padding: 0 6px; font-size: 15px; line-height: 20px; }
.selection-readout button.tech-trigger { font-size: 11px; font-weight: 660; padding: 0 7px; border-left: 1px solid #d4c9f5; border-right: 1px solid #d4c9f5; color: #5144cc; }
.selection-readout button.tech-trigger.active { background: #5144cc; color: #fff; }
.selection-readout button.tech-trigger:disabled { opacity: 0.45; cursor: not-allowed; }
.legend { display: flex; gap: 12px; color: var(--text-dim); font-size: 11px; }
.legend span { display: flex; gap: 5px; align-items: center; white-space: nowrap; }
.legend i { display: inline-block; width: 10px; height: 2px; border-radius: 2px; }
.legend-curve { background: #f04769; }
.legend-curve-before { background: transparent; border-top: 2px dashed #d97706; height: 0 !important; }
.legend-curve-after { background: #15803d; }
.legend-note { background: #6766ca; }
.legend-mark { background: #8050b6; }
.legend-beat { width: 2px !important; height: 10px !important; background: #6f5be8; }
.assistant { display: flex; flex-direction: column; padding: 0; background: #fff; }
.assistant-heading { min-height: 36px; padding: 6px 13px; }
.assistant-title-wrap { display: flex; align-items: center; gap: 8px; min-width: 0; }
.assistant-icon { display: grid; width: 20px; height: 20px; flex: 0 0 20px; place-items: center; border-radius: 6px; font-size: 11px; color: #fff; background: var(--accent-gradient); }
.assistant-sub { font-size: 11px; color: var(--text-dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.assistant-scope { font-size: 11px; color: #5b5290; font-variant-numeric: tabular-nums; white-space: nowrap; }
.assistant-body { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1.85fr) minmax(240px, 1fr); gap: 12px; padding: 9px 13px 11px; background: radial-gradient(ellipse at 20% 0%, #f3eeff, transparent 60%), #fff; }
.assistant-main { display: flex; flex-direction: column; gap: 8px; min-width: 0; min-height: 0; }
.conversation { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; color: var(--text-dim); font-size: 12px; scrollbar-width: thin; padding-right: 2px; }
.conversation-empty { margin: auto 0; font-size: 11px; color: #7a809c; }
.chat-item { padding: 2px 0; }
.chat-item p { padding: 1px 0; overflow-wrap: anywhere; }
.chat-item.user { align-self: flex-end; max-width: 88%; }
.chat-item.user p { padding: 4px 10px; border-radius: 10px 10px 3px 10px; background: #efebff; border: 1px solid #dcd3fb; color: var(--text); }
.chat-status { color: #5b5290; font-style: italic; }
.chat-trace { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 3px; }
.trace-chip { display: inline-flex; align-items: center; gap: 3px; padding: 1px 6px; border-radius: 5px; font-size: 10px; background: #f2efff; color: #5246a6; border: 1px solid #dfd7fb; }
.trace-chip.error { background: #fff1f2; color: #be123c; border-color: #fecdd3; }
.chat-steps { display: flex; flex-wrap: wrap; gap: 4px; list-style: none; margin-top: 4px; padding: 0; }
.chat-steps li { padding: 2px 7px; border-radius: 6px; background: #f5f2ff; border: 1px solid #ddd4fb; color: #433090; font-size: 11px; }
.chat-warnings { list-style: none; margin-top: 3px; padding: 0; color: #b45309; font-size: 11px; }
.composer { flex: none; display: flex; gap: 8px; padding: 4px 5px; border: 1px solid #cbc4ec; border-radius: 11px; background: #fff; min-height: 39px; }
.composer:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px #ece8ff; }
.composer input { min-width: 0; width: 100%; padding: 3px 7px; border: 0; background: transparent; font: inherit; font-size: 12px; color: var(--text); outline: none; }
.composer input::placeholder { color: #626987; }
.composer button { flex: none; border: 0; font-size: 12px; font-weight: 650; color: #fff; background: #5144cc; }
.composer button:hover { color: #fff; background: #4331b9; }
.composer button.stop-btn { color: #fff1f2; background: #e11d48; }
.composer button.stop-btn:hover { color: #fff1f2; background: #f43f5e; }
.assistant-side { display: flex; flex-direction: column; gap: 7px; min-width: 0; min-height: 0; overflow-y: auto; padding: 8px 10px; border-radius: 11px; background: #faf8ff; border: 1px solid #e6dffb; scrollbar-width: thin; }
.side-block { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.side-title { font-size: 11px; font-weight: 660; color: #5b5290; }
.side-muted { font-size: 11px; color: var(--text-dim); }
.profile-tags { display: flex; flex-wrap: wrap; gap: 4px; }
.profile-tag { padding: 2px 7px; border-radius: 6px; background: #fff; border: 1px solid #ded5fa; color: #433090; font-size: 11px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.quick-chips { display: flex; flex-wrap: wrap; gap: 5px; }
.quick-chip { padding: 3px 8px; min-height: 24px; border-radius: 999px; border: 1px solid #d5cbf6; background: #fff; color: #4938a8; font-size: 11px; font-weight: 560; white-space: nowrap; }
.quick-chip:hover:not(:disabled) { background: #efebff; border-color: var(--accent); color: #362598; }
.quick-chip:disabled { opacity: 0.45; cursor: not-allowed; }
.versions { overflow: auto; }
.versions-info { margin: 13px; font-size: 12px; color: var(--text-dim); }
.version-list { list-style: none; padding: 5px 12px 10px; }
.version-list li { display: flex; gap: 9px; align-items: flex-start; padding: 10px 0; font-size: 12px; border-bottom: 1px solid var(--line); }
.version-body { flex: 1; min-width: 0; }
.version-top { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 4px; }
.version-top strong { overflow-wrap: anywhere; line-height: 1.35; }
.version-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.version-rollback, .version-download, .version-delete { padding: 2px 7px; min-height: 22px; display: inline-flex; align-items: center; border: 1px solid #d6cff3; border-radius: 5px; color: #4736b0; background: #fff; text-decoration: none; font-size: 11px; white-space: nowrap; }
.version-rollback:hover:not(:disabled), .version-download:hover { background: #f1ebff; border-color: var(--accent); }
.version-delete { border-color: #e7d4db; color: #9f2d4c; }
.version-delete:hover:not(:disabled) { background: #fff1f2; border-color: #e11d48; color: #be123c; }
.version-rollback:disabled, .version-delete:disabled { opacity: 0.45; cursor: not-allowed; }
.version-rollback:focus-visible, .version-download:focus-visible, .version-delete:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.version-dot { flex: 0 0 6px; height: 6px; border-radius: 50%; background: #758398; margin-top: 6px; }
.version-dot.current { background: var(--accent); }
.current-label { flex: none; color: var(--accent); font-size: 11px; margin-left: 3px; }
.version-list small { display: block; margin-top: 3px; color: var(--text-dim); }
.boot { display: grid; height: 100%; place-items: center; color: var(--text-dim); }
@media (max-width: 1080px) {
  .assistant-body { grid-template-columns: 1fr; gap: 8px; overflow-y: auto; }
  .assistant-side { overflow-y: visible; }
  .assistant-sub { display: none; }
}
@media (max-width: 880px) {
  .editor { height: auto; min-height: 100%; }
  .workspace { grid-template-columns: minmax(150px, 23vw) minmax(0, 1fr); }
  .versions { grid-column: 1 / -1; }
  .center { grid-template-rows: minmax(370px, 52vh) minmax(180px, auto); }
}
@media (max-width: 580px) {
  .workspace { grid-template-columns: minmax(0, 1fr); gap: 8px; padding: 8px; }
  .left-rail { grid-template-columns: 1fr 1fr; grid-template-rows: minmax(0, 220px); gap: 8px; }
  .center { display: grid; gap: 8px; }
  .legend { gap: 7px; flex-wrap: wrap; justify-content: flex-end; }
}
@media (max-height: 740px) and (min-width: 881px) {
  .workspace { overflow: auto; }
  .center { grid-template-rows: minmax(295px, 1fr) minmax(168px, 25vh); }
}
</style>