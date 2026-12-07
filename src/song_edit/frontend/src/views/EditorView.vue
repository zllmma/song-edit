<script setup lang="ts">
import { computed, nextTick, ref, watch, onUnmounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import TransportBar from '@/components/editor/TransportBar.vue'
import OverviewMinimap from '@/components/editor/OverviewMinimap.vue'
import SentenceSidebar from '@/components/editor/SentenceSidebar.vue'
import TrackCanvas from '@/components/editor/TrackCanvas.vue'
import TechniqueBar, { type SelectionWord } from '@/components/editor/TechniqueBar.vue'
import type { AudioStem } from '@/api/types'
import {
  activateRepairRun,
  cancelJob,
  exportUrl,
  fetchRepairRuns,
  pollJob,
  resetToOriginal,
  saveMixParams,
  sendChat,
  startMelody,
  startStretch,
  startTechnique,
  toAppError,
  type MelodyRequest,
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
const runs = ref<RepairRunSummary[]>([])
const currentRun = ref('')
const versionState = ref<'loading' | 'ready' | 'error'>('loading')
const prompt = ref('')
const conversation = ref<{ id: number; role: 'user' | 'assistant'; text: string }[]>([])
const conversationBox = ref<HTMLDivElement | null>(null)
const restoring = ref(false)
const showTechniqueBar = ref(false)
const activeChatJobId = ref<string | null>(null)
let activeAbort: AbortController | null = null
let versionRequest = 0
let messageId = 0
let editorActive = true

const onNonVocalStem = computed(() => {
  if (!player.selectedStemId) return false
  const found = stems.value.find((s) => s.id === player.selectedStemId)
  const k = (found?.kind || '').toLowerCase()
  return k !== '' && k !== 'vocals' && k !== 'vocal'
})

const hasAccompaniment = computed(() =>
  stems.value.some((s) => (s.kind || '').toLowerCase() === 'accompaniment'),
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
    song.message = '正在执行 WSOLA 节拍伸缩…'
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

function stopRequest() {
  const jid = activeChatJobId.value
  activeChatJobId.value = null
  if (activeAbort) {
    activeAbort.abort()
    activeAbort = null
  }
  if (jid) {
    void cancelJob(jid).catch(() => {})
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
  ['bass', '贝斯'], ['piano', '钢琴'], ['keys', '键盘'], ['guitar', '吉他'],
  ['strings', '弦乐'], ['winds', '管乐'], ['brass', '铜管'], ['other', '其他乐器'],
  ['accompaniment', '伴奏'],
])
const stems = computed(() => song.song?.stems ?? [])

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
  restoring.value = false
  prompt.value = ''
  conversation.value = []
  runs.value = []
  currentRun.value = ''
  void refreshVersions(id ?? '')
}, { immediate: true })

watch(() => song.stage, (stage) => {
  if (stage === 'ready' && song.songId) void refreshVersions(song.songId)
})

function operationTitle(run: RepairRunSummary & { number: number }) {
  const summary = (run.summary || '').trim() || `${run.issue_ids.length} 处修复`
  return `#${run.number} ${summary}`
}

function versionDate(run: RepairRunSummary) {
  const date = new Date(run.finished_at || run.started_at)
  if (!Number.isFinite(date.getTime())) return ''
  return new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false,
  }).format(date)
}

function reply(role: 'user' | 'assistant', text: string) {
  conversation.value.push({ id: ++messageId, role, text })
  void nextTick(() => {
    const box = conversationBox.value
    if (box) box.scrollTop = box.scrollHeight
  })
}

const switchingRunId = ref<string | null>(null)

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

async function handleCommand(text: string) {
  if (/^(?:回退|恢复|回到)(?:到|至)?\s*(?:原始|原版|初始|原始状态|操作\s*0|版本\s*0|第?\s*0\s*步)。?$/i.test(text)) {
    return switchToVersion(null, '原始状态')
  }
  const restore = text.match(/^(?:回退|恢复|回到)(?:到|至)?\s*(?:操作|步骤|第|版本|v|#)\s*(\d+)\s*步?。?$/i)
  if (restore) {
    const target = versions.value.find((version) => version.number === Number(restore[1]))
    if (!target) return '右侧操作历史中没有这一步。'
    return switchToVersion(target.run_id, '操作 #' + target.number)
  }
  if (/操作|步骤|版本|历史|回退/.test(text)) {
    if (versionState.value !== 'ready') return '操作历史暂时不可用，请稍后再试。'
    return versions.value.length
      ? '已记录的操作：' + versions.value.map((version) => operationTitle(version)).join('、') + '。输入「回到第 1 步」或「回退到操作 1」即可切换。'
      : '这首歌还没有已记录的编辑操作。'
  }
  if (/原唱|原声|原音/.test(text) && /听|播放|切换/.test(text)) {
    player.selectMix('orig')
    return '已切换到原始音频。'
  }
  if (/修后|修复结果/.test(text) && /听|播放|切换/.test(text)) {
    if (!hasFixedAudio.value) return '这首歌暂时没有可试听的修复结果。'
    player.selectMix('fixed')
    return '已切换到修复结果。'
  }
  if (/两种|两张|同时|叠加|全部/.test(text) && /谱|曲线|视图|叠加/.test(text)) {
    player.viewLayer = 'both'
    return '已同时显示频谱和音高曲线。'
  }
  if (/显示|只看|切换|查看|打开/.test(text)) {
    if (/频谱|mel/i.test(text)) {
      player.viewLayer = 'mel'
      return '已切换到频谱。'
    }
    if (/曲线|音高|f0/i.test(text)) {
      player.viewLayer = 'f0'
      return '已切换到音高曲线。'
    }
  }
  const id = song.songId
  if (!id || !song.usingBackend) {
    return '当前为本地示例模式，仅支持切换谱面视图。上传歌曲连接后端后可使用智能体改词、改旋律和修音。'
  }
  if (running.value) return '歌曲正在处理，完成后再发指令。'

  restoring.value = true
  const controller = new AbortController()
  activeAbort = controller
  activeChatJobId.value = null
  try {
    const history = conversation.value
      .slice(-8, -1)
      .map((entry) => ({ role: entry.role, content: entry.text }))
    const sel = player.timelineSelection
    const res = await sendChat(
      id,
      {
        message: text,
        history,
        selection: sel ? [sel.start, sel.end] : null,
      },
      controller.signal,
    )
    if (controller.signal.aborted || !editorActive || song.songId !== id) return ''

    if (res.ui_action?.type === 'select') {
      player.selectTimeRange(res.ui_action.start, res.ui_action.end)
      player.jumpTo(res.ui_action.start, res.ui_action.end)
    }
    if (res.say) reply('assistant', res.say)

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
        return '已停止当前请求。'
      }
      await song.openExisting(id)
      if (controller.signal.aborted || !editorActive || song.songId !== id) return ''
      await refreshVersions(id)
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
    if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) {
      return ''
    }
    song.stage = 'ready'
    song.waitingGpu = false
    return `执行失败：${toAppError(e).message}`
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

onUnmounted(() => {
  editorActive = false
  if (mixSaveTimer != null) {
    window.clearTimeout(mixSaveTimer)
    mixSaveTimer = null
  }
  if (activeAbort) {
    activeAbort.abort()
    activeAbort = null
  }
  activeChatJobId.value = null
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
              :class="{ selected: player.variant === 'orig' && !player.selectedStemId }"
              :aria-pressed="player.variant === 'orig' && !player.selectedStemId"
              @click="player.selectMix('orig')"
            >
              <span class="track-icon" aria-hidden="true">∿</span>
              <span class="track-title">原始音频</span>
              <i v-if="player.variant === 'orig' && !player.selectedStemId" class="active-dot" aria-hidden="true"></i>
            </button>
            <button v-if="hasFixedAudio" class="track" :class="{ selected: player.variant === 'fixed' }" :aria-pressed="player.variant === 'fixed'" @click="player.selectMix('fixed')">
              <span class="track-icon repaired" aria-hidden="true">∿</span>
              <span class="track-title">修复结果</span>
              <i v-if="player.variant === 'fixed'" class="active-dot" aria-hidden="true"></i>
            </button>
            <div v-if="hasFixedAudio && player.variant === 'fixed'" class="live-mixer" aria-label="实时双轨混听">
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
              <h3>分离音轨</h3>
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
              <span v-if="!player.timelineSelection" class="gesture-hint">滚轮缩放 · 拖谱面或下方歌词选区</span>
              <div v-else class="selection-readout">
                <span>{{ formatSelectionTime(player.timelineSelection.start) }} – {{ formatSelectionTime(player.timelineSelection.end) }} · {{ (player.timelineSelection.end - player.timelineSelection.start).toFixed(1) }}s</span>
                <button
                  type="button"
                  class="tech-trigger"
                  :class="{ active: showTechniqueBar }"
                  :disabled="!song.usingBackend || onNonVocalStem"
                  :title="onNonVocalStem ? '请切换回人声或原曲轨进行选区处理' : '对当前选区施加歌唱技巧、节拍伸缩或快速改旋律'"
                  @click="showTechniqueBar = !showTechniqueBar"
                >✦ 选区处理</button>
                <button type="button" aria-label="试听选区" title="试听选区" @click="player.playTimeRange()">▶</button>
                <button type="button" aria-label="清除选区" title="清除选区" @click="player.clearTimeRange()">×</button>
              </div>
            </div>
            <div class="legend" aria-label="谱面图例">
              <span><i class="legend-curve"></i>{{ player.variant === 'fixed' ? '原始 / 修后 F0' : '检测音高' }}</span>
              <span v-if="player.viewLayer !== 'mel' && song.song.notes.length"><i class="legend-note"></i>{{ player.variant === 'fixed' ? '原始音符' : '检测音符' }}</span>
              <span><i class="legend-mark"></i>检测标注</span>
            </div>
          </header>
          <TechniqueBar
            v-if="showTechniqueBar && player.timelineSelection && !onNonVocalStem"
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
          <TrackCanvas />
        </section>

        <section class="panel assistant" aria-label="编辑助手">
          <div class="assistant-inner">
            <header class="assistant-header">
              <span class="assistant-icon" aria-hidden="true">✦</span>
              <div><h2>编辑助手</h2><p>支持改词、改旋律、修音美化、混音、切换视图与操作回退。</p></div>
            </header>
            <div v-if="conversation.length" ref="conversationBox" class="conversation" role="log" aria-label="对话记录">
              <p v-for="entry in conversation" :key="entry.id" :class="entry.role">{{ entry.text }}</p>
            </div>
            <form class="composer" @submit.prevent="submit">
              <input v-model="prompt" aria-label="输入编辑指令" placeholder="试试：给选中这段加点颤音 / 把这段升高三度 / 把「…」改成…" maxlength="400" :disabled="restoring" />
              <button v-if="restoring" type="button" class="stop-btn" @click="stopRequest">■ 停止</button>
              <button v-else type="submit" :disabled="!prompt.trim()">发送 ↑</button>
            </form>
          </div>
        </section>
      </main>

      <aside class="panel versions" aria-label="操作历史">
        <header class="panel-heading"><h2>操作历史</h2><span v-if="versions.length">{{ versions.length }} 步</span></header>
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
  <div v-else-if="loadError" class="boot">{{ loadError }}</div>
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
.center { grid-template-rows: minmax(340px, 1fr) clamp(162px, 22vh, 221px); }
.panel { background: var(--bg-2); border: 1px solid var(--line); border-radius: 16px; box-shadow: var(--shadow); min-width: 0; min-height: 0; overflow: hidden; }
.panel-heading { display: flex; align-items: center; justify-content: space-between; gap: 8px; min-height: 42px; padding: 8px 13px; background: linear-gradient(180deg, #fff, #fcfbff); border-bottom: 1px solid var(--line); }
h2 { font-size: 13px; font-weight: 720; color: var(--text); }
.panel-heading > span { font-size: 11px; color: var(--text-dim); white-space: nowrap; }
.tracks { display: flex; flex-direction: column; max-height: min(50vh, 365px); }
.tracks-list { min-height: 0; overflow-y: auto; padding: 3px 0 6px; }
.track { margin: 4px 7px; padding: 5px 8px; width: calc(100% - 14px); min-height: 35px; display: flex; align-items: center; gap: 9px; text-align: left; border: 1px solid transparent; border-radius: 9px; background: transparent; color: var(--text); }
.track.selected { background: #efebff; border-color: #c8bdf5; }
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
.stem-group h3 { margin: 0 13px 2px; font-size: 11px; font-weight: 600; color: var(--text-dim); }
.stem-icon { color: #5d4db3; background: #f1edfc; }
.stems-empty, .stem-error { margin: 6px 13px; color: var(--text-dim); font-size: 11px; }
.stem-error { color: var(--danger); }
.active-dot { flex: none; width: 6px; height: 6px; background: var(--accent); border-radius: 50%; margin-left: auto; }
.lyrics, .analysis { display: flex; flex-direction: column; }
.analysis-heading { display: flex; align-items: center; flex-wrap: wrap; gap: 4px 11px; min-width: 0; }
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
.legend-note { background: #6766ca; }
.legend-mark { background: #8050b6; }
.assistant { display: flex; padding: 13px 16px; background: radial-gradient(ellipse at 28% 0%, #f0eaff, transparent 65%), #fff; }
.assistant-inner { display: flex; flex-direction: column; gap: 10px; width: min(100%, 670px); margin: auto; max-height: 100%; }
.assistant-header { display: flex; align-items: center; gap: 10px; }
.assistant-header h2 { font-size: 15px; }
.assistant-header p { margin-top: 1px; font-size: 11px; color: var(--text-dim); }
.assistant-icon { display: grid; width: 32px; height: 32px; flex: 0 0 32px; place-items: center; border-radius: 9px; font-size: 16px; color: #fff; background: var(--accent-gradient); }
.conversation { min-height: 22px; max-height: 94px; overflow: auto; color: var(--text-dim); font-size: 12px; scrollbar-width: thin; }
.conversation p { padding: 3px 0; overflow-wrap: anywhere; }
.conversation .user { color: var(--text); }
.composer { display: flex; gap: 8px; padding: 5px; border: 1px solid #cbc4ec; border-radius: 12px; background: #fff; min-height: 43px; }
.composer:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px #ece8ff; }
.composer input { min-width: 0; width: 100%; padding: 4px 7px; border: 0; background: transparent; font: inherit; color: var(--text); outline: none; }
.composer input::placeholder { color: #626987; }
.composer button { flex: none; border: 0; font-size: 12px; font-weight: 650; color: #fff; background: #5144cc; }
.composer button:hover { color: #fff; background: #4331b9; }
.composer button.stop-btn { color: #fff1f2; background: #e11d48; }
.composer button.stop-btn:hover { color: #fff1f2; background: #f43f5e; }
.versions { overflow: auto; }
.versions-info { margin: 13px; font-size: 12px; color: var(--text-dim); }
.version-list { list-style: none; padding: 5px 12px 10px; }
.version-list li { display: flex; gap: 9px; align-items: flex-start; padding: 10px 0; font-size: 12px; border-bottom: 1px solid var(--line); }
.version-body { flex: 1; min-width: 0; }
.version-top { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 4px; }
.version-top strong { overflow-wrap: anywhere; line-height: 1.35; }
.version-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.version-rollback, .version-download { padding: 2px 7px; min-height: 22px; display: inline-flex; align-items: center; border: 1px solid #d6cff3; border-radius: 5px; color: #4736b0; background: #fff; text-decoration: none; font-size: 11px; white-space: nowrap; }
.version-rollback:hover:not(:disabled), .version-download:hover { background: #f1ebff; border-color: var(--accent); }
.version-rollback:disabled { opacity: 0.45; cursor: not-allowed; }
.version-rollback:focus-visible, .version-download:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.version-dot { flex: 0 0 6px; height: 6px; border-radius: 50%; background: #758398; margin-top: 6px; }
.version-dot.current { background: var(--accent); }
.current-label { flex: none; color: var(--accent); font-size: 11px; margin-left: 3px; }
.version-list small { display: block; margin-top: 3px; color: var(--text-dim); }
.boot { display: grid; height: 100%; place-items: center; color: var(--text-dim); }
@media (max-width: 880px) {
  .editor { height: auto; min-height: 100%; }
  .workspace { grid-template-columns: minmax(150px, 23vw) minmax(0, 1fr); }
  .versions { grid-column: 1 / -1; }
  .center { grid-template-rows: minmax(370px, 52vh) minmax(150px, 24vh); }
}
@media (max-width: 580px) {
  .workspace { grid-template-columns: minmax(0, 1fr); gap: 8px; padding: 8px; }
  .left-rail { grid-template-columns: 1fr 1fr; grid-template-rows: minmax(0, 220px); gap: 8px; }
  .center { display: grid; gap: 8px; }
  .legend { gap: 7px; flex-wrap: wrap; justify-content: flex-end; }
}
@media (max-height: 740px) and (min-width: 881px) {
  .workspace { overflow: auto; }
  .center { grid-template-rows: minmax(295px, 1fr) minmax(140px, 23vh); }
}
</style>