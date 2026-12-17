import { computed, markRaw, ref } from 'vue'
import { defineStore } from 'pinia'
import { issueBucket, type Issue, type IssueCategory, type MelSpec, type MidiNote, type SongData, type StemMidiData } from '@/api/types'
import { mergeTimeRanges } from '@/utils/f0Compare'
import { mergeSentencesForDisplay } from '@/utils/lyrics'
import { hasLegacyWordRhythmIssues, isWordRhythmType } from '@/utils/rhythmIssue'
import { buildMockSong } from '@/api/mock'
import {
  audioUrl,
  backendUp,
  createDemoSong,
  fetchIssues,
  fetchF0,
  fetchMel,
  fetchRepairRuns,
  fetchSegments,
  fetchStemMidi,
  loadSongBundle,
  patchWordTimings,
  pollJob,
  startAnalyze,
  startFix,
  startUnfix,
  startProcess,
  uploadSong,
  formatSpeed,
  toAppError,
  type AppErrorInfo,
  type AppErrorKind,
  type SongMeta,
  type WordTimingPatch,
} from '@/api/client'

export type PipelineStage = 'idle' | 'align' | 'detect' | 'analyze' | 'fix' | 'ready'
export type RhythmStaleReason = 'beats_recomputed' | 'legacy_ioi' | null

export const useSongStore = defineStore('song', () => {
  const song = ref<SongData | null>(null)
  const issues = ref<Issue[]>([])
  const analyzed = ref(false)
  const stage = ref<PipelineStage>('idle')
  const progress = ref(0)
  const message = ref('')
  const lastError = ref<AppErrorInfo | null>(null)
  const waitingGpu = ref(false)
  const uploadSpeed = ref('')
  const fileName = ref('')
  const songId = ref<string | null>(null)
  const audioOrigUrl = ref<string | null>(null)
  const audioFixedUrl = ref<string | null>(null)
  const audioFixedAccompUrl = ref<string | null>(null)
  const usingBackend = ref(false)
  const stemMidiMap = ref<Record<string, StemMidiData>>({})
  const stemMidiLoading = ref<Record<string, boolean>>({})
  const stemMidiError = ref<Record<string, string>>({})
  const editedRegions = ref<Array<[number, number]>>([])
  const hasVocalEdits = ref(false)
  const beatsRecomputedAfterAnalyze = ref(false)
  const measuredBeats = ref<number[]>([])
  let loadGen = 0

  const openCount = computed(() => issues.value.filter((i) => !i.fixed).length)
  const fixedCount = computed(() => issues.value.filter((i) => i.fixed).length)
  const highCount = computed(
    () => issues.value.filter((i) => !i.fixed && i.severity === 'high').length,
  )
  const rhythmStaleReason = computed<RhythmStaleReason>(() => {
    if (!issues.value.some((issue) => isWordRhythmType(issue.type))) return null
    if (beatsRecomputedAfterAnalyze.value) {
      return 'beats_recomputed'
    }
    const beats = measuredBeats.value
    if (beats.length && issues.value.some(({ meta }) => {
      if (meta?.rhythm_source !== 'beat_this_dbn' || !meta.beat_interval || meta.beat_index == null) return false
      const i = meta.beat_index
      return beats[i] !== meta.beat_interval[0] || beats[i + 1] !== meta.beat_interval[1]
    })) return 'beats_recomputed'
    if (beats.length && hasLegacyWordRhythmIssues(issues.value)) {
      return 'legacy_ioi'
    }
    return null
  })
  const rhythmStaleMessage = computed(() => {
    if (rhythmStaleReason.value === 'beats_recomputed') {
      return '拍点已更新，现有节奏/抢拖拍提示基于旧拍点，可能已过期（未自动重跑）。'
    }
    if (rhythmStaleReason.value === 'legacy_ioi') {
      return '已有实测拍点，建议重新检测抢拍和拖拍。'
    }
    return ''
  })

  function markBeatsRecomputed() {
    if (analyzed.value || issues.value.length > 0) {
      beatsRecomputedAfterAnalyze.value = true
    }
  }

  function clearBeatsRecomputed() {
    beatsRecomputedAfterAnalyze.value = false
  }

  function setMeasuredBeats(beats: number[]) {
    measuredBeats.value = beats
  }

  const displaySentences = computed(() => mergeSentencesForDisplay(song.value?.sentences ?? []))

  function reportError(e: unknown, fallbackKind: AppErrorKind = 'task') {
    lastError.value = toAppError(e, fallbackKind)
  }

  function dismissError() {
    lastError.value = null
  }

  function sentencesForVariant(variant: 'orig' | 'fixed') {
    const data = song.value
    if (!data) return []
    if (variant === 'fixed' && data.sentencesFixed?.length) return data.sentencesFixed
    return data.sentences
  }

  function sentenceStatus(index: number): 'ok' | 'mid' | 'high' {
    const group = displaySentences.value.find((g) => g.sourceIndices.includes(index))
    const idxs = new Set(group?.sourceIndices ?? [index])
    const list = issues.value.filter((i) => idxs.has(i.sentenceIndex) && !i.fixed)
    if (list.some((i) => i.severity === 'high')) return 'high'
    if (list.length) return 'mid'
    return 'ok'
  }

  function displayGroupFor(index: number) {
    return displaySentences.value.find((g) => g.sourceIndices.includes(index)) ?? null
  }

  function fillDuration(data: SongData) {
    const hop = data.f0Orig?.hopSec || data.f0Fixed?.hopSec || 512 / 44100
    const wfDur = (data.waveform?.length ?? 0) * hop
    data.duration = Math.max(data.duration || 0, wfDur)
  }

  /** 波形 / F0 / Mel / 歌词 / 音符采样不要进 Vue 深度响应，否则切到 fixed 时每帧触发大量 Proxy 拦截。 */
  function freezeBuffers(data: SongData) {
    if (data.waveform) data.waveform = markRaw(data.waveform)
    if (data.f0Orig) {
      if (data.f0Orig.hz) data.f0Orig.hz = markRaw(data.f0Orig.hz)
      data.f0Orig = markRaw(data.f0Orig)
    }
    if (data.f0Fixed) {
      if (data.f0Fixed.hz) data.f0Fixed.hz = markRaw(data.f0Fixed.hz)
      data.f0Fixed = markRaw(data.f0Fixed)
    }
    if (data.sentences) data.sentences = markRaw(data.sentences)
    if (data.sentencesFixed) data.sentencesFixed = markRaw(data.sentencesFixed)
    if (data.notes) data.notes = markRaw(data.notes)
    if (data.mel) {
      if (data.mel.u8) data.mel.u8 = markRaw(data.mel.u8)
      data.mel = markRaw(data.mel)
    }
    if (data.melFixed) {
      freezeMel(data.melFixed)
      data.melFixed = markRaw(data.melFixed)
    }
  }

  function freezeMel(mel: MelSpec | null | undefined) {
    if (!mel) return
    if (mel.u8) mel.u8 = markRaw(mel.u8)
    markRaw(mel)
  }

  function attachSong(data: SongData) {
    freezeBuffers(data)
    fillDuration(data)
    song.value = data
  }

  function applyFixedView(
    nextF0: SongData['f0Fixed'],
    nextMel: MelSpec | null,
    fixedSent: SongData['sentences'] | undefined,
  ) {
    const data = song.value
    if (!data) return
    if (nextF0?.hz) nextF0.hz = markRaw(nextF0.hz)
    if (nextF0) markRaw(nextF0)
    freezeMel(nextMel)
    data.f0Fixed = nextF0
    data.melFixed = nextMel
    data.sentencesFixed = fixedSent?.length ? markRaw(fixedSent) : undefined
    syncDurationFromF0()
  }

  function attachIssues(list: Issue[]) {
    // 仅隐藏逐字抢拖拍建议，保留句子快慢提示和后端原始检测数据。
    issues.value = list.filter((issue) => !isWordRhythmType(issue.type))
  }

  /** 离开编辑器：丢掉当前歌的特征，避免波形/F0/Mel 一直占着。 */
  function unload() {
    loadGen += 1
    song.value = null
    issues.value = []
    analyzed.value = false
    audioOrigUrl.value = null
    audioFixedUrl.value = null
    audioFixedAccompUrl.value = null
    songId.value = null
    stage.value = 'idle'
    progress.value = 0
    message.value = ''
    waitingGpu.value = false
    uploadSpeed.value = ''
    stemMidiMap.value = {}
    stemMidiLoading.value = {}
    stemMidiError.value = {}
    editedRegions.value = []
    hasVocalEdits.value = false
    beatsRecomputedAfterAnalyze.value = false
    measuredBeats.value = []
  }

  function stale(token: number) {
    return token !== loadGen
  }

  function stillThis(token: number, id: string) {
    return !stale(token) && songId.value === id
  }

  function beginLoad(id: string) {
    const token = ++loadGen
    usingBackend.value = true
    if (songId.value !== id) {
      song.value = null
      issues.value = []
      analyzed.value = false
      audioOrigUrl.value = null
      audioFixedUrl.value = null
      stemMidiMap.value = {}
      stemMidiLoading.value = {}
      stemMidiError.value = {}
      editedRegions.value = []
      hasVocalEdits.value = false
      beatsRecomputedAfterAnalyze.value = false
      measuredBeats.value = []
    }
    songId.value = id
    lastError.value = null
    return token
  }

  function syncDurationFromF0() {
    const data = song.value
    if (!data) return
    fillDuration(data)
    const hop = data.f0Fixed?.hopSec || data.f0Orig?.hopSec
    if (!hop) return
    const origN = data.f0Orig?.hz?.length ?? 0
    const fixN = data.f0Fixed?.hz?.length ?? 0
    data.duration = Math.max(data.duration || 0, origN * hop, fixN * hop)
  }

  function applyLocal(builtName: string, meta: SongMeta = {}) {
    const built = buildMockSong()
    built.song.name = builtName
    built.song.bpm = meta.bpm ?? 100
    built.song.timeSignature = meta.timeSignature || '4/4'
    attachSong(built.song)
    issues.value = []
    analyzed.value = false
    beatsRecomputedAfterAnalyze.value = false
    measuredBeats.value = []
    audioOrigUrl.value = null
    audioFixedUrl.value = null
    audioFixedAccompUrl.value = null
    stage.value = 'ready'
    progress.value = 100
    message.value = '本地示例数据（后端未连接）'
  }

  async function openExisting(id: string) {
    const token = beginLoad(id)
    stage.value = 'detect'
    progress.value = 40
    message.value = '读取已有特征…'
    try {
      const repairState = await fetchRepairRuns(id)
      if (stale(token)) return
      const currentRunId = repairState.current?.run_id
      const data = await loadSongBundle(id, currentRunId)
      if (stale(token)) return
      stemMidiMap.value = {}
      stemMidiLoading.value = {}
      stemMidiError.value = {}
      attachSong(data)
      fileName.value = data.name
      const list = await fetchIssues(id)
      if (stale(token)) return
      attachIssues(list)
      analyzed.value = list.length > 0
      if (song.value && currentRunId) {
        const nextMel = await fetchMel(id, 'fixed', currentRunId)
        if (stale(token) || !song.value) return
        freezeMel(nextMel)
        song.value.melFixed = nextMel
        const orderedRuns = [...repairState.runs].sort(
          (a, b) => a.started_at.localeCompare(b.started_at) || a.run_id.localeCompare(b.run_id),
        )
        const curIdx = orderedRuns.findIndex((r) => r.run_id === currentRunId)
        const activeRuns = curIdx >= 0 ? orderedRuns.slice(0, curIdx + 1) : orderedRuns
        const collected: Array<[number, number]> = []
        let vocalEdited = false
        for (const r of activeRuns) {
          const op = (r.operation || '').toLowerCase()
          if (op === 'midi' || op === 'mix') continue
          vocalEdited = true
          if (op === 'fix' || op === 'unfix') continue
          if (r.regions?.length) collected.push(...r.regions)
        }
        const curOp = (repairState.current?.operation || '').toLowerCase()
        if (curOp !== 'midi' && curOp !== 'mix' && nextMel?.regions?.length) {
          collected.push(...nextMel.regions)
        }
        editedRegions.value = mergeTimeRanges(collected)
        hasVocalEdits.value = vocalEdited || list.some((i) => i.fixed)
      } else {
        editedRegions.value = []
        hasVocalEdits.value = list.some((i) => i.fixed)
      }
      const hasAcc = (data.stems ?? []).some((s) => s.kind.toLowerCase() === 'accompaniment')
      const accVer = data.accompVersion || 'orig'
      audioOrigUrl.value = audioUrl(id, 'orig')
      audioFixedUrl.value = currentRunId ? audioUrl(id, 'vocals_fixed', currentRunId) : audioUrl(id, 'vocals_fixed')
      audioFixedAccompUrl.value = hasAcc
        ? `${audioUrl(id, 'accomp_fixed')}&v=${encodeURIComponent(accVer)}`
        : null
      stage.value = 'ready'
      progress.value = 100
      message.value = '已打开上次结果'
    } catch (e) {
      if (stillThis(token, id)) {
        stage.value = 'ready'
        waitingGpu.value = false
        reportError(e, 'network')
        message.value = '歌曲读取未完成'
      }
      throw e
    }
  }

  async function ingest(id: string, hasFile: boolean) {
    const token = beginLoad(id)
    const jobId = await startProcess(id)
    await pollJob(jobId, (job) => {
      if (stale(token)) return
      stage.value = (job.stage === 'ready' ? 'ready' : job.stage) as PipelineStage
      progress.value = job.progress
      message.value = job.message
      waitingGpu.value = Boolean(job.waiting)
    })
    if (stale(token)) return
    attachSong(await loadSongBundle(id))
    if (stale(token)) return
    issues.value = []
    analyzed.value = false
    beatsRecomputedAfterAnalyze.value = false
    measuredBeats.value = []
    if (hasFile) {
      const hasAcc = (song.value?.stems ?? []).some((s) => s.kind.toLowerCase() === 'accompaniment')
      audioOrigUrl.value = audioUrl(id, 'orig')
      audioFixedUrl.value = audioUrl(id, 'vocals_fixed')
      audioFixedAccompUrl.value = hasAcc ? audioUrl(id, 'accomp_fixed') : null
    } else {
      audioOrigUrl.value = null
      audioFixedUrl.value = null
      stemMidiMap.value = {}
      stemMidiLoading.value = {}
      stemMidiError.value = {}
      editedRegions.value = []
      hasVocalEdits.value = false
      beatsRecomputedAfterAnalyze.value = false
      measuredBeats.value = []
    }
    stage.value = 'ready'
    progress.value = 100
    waitingGpu.value = false
  }

  async function loadFromFile(file: File, meta: SongMeta = {}) {
    fileName.value = file.name
    stage.value = 'align'
    progress.value = 1
    waitingGpu.value = false
    uploadSpeed.value = ''
    message.value = '上传音频…'
    if (await backendUp()) {
      const id = await uploadSong(file, meta, (p) => {
        const ratio = p.total > 0 ? p.loaded / p.total : 0
        progress.value = Math.max(1, Math.min(10, Math.round(ratio * 10)))
        const pct = Math.round(ratio * 100)
        message.value = `上传音频 ${pct}%`
        uploadSpeed.value = formatSpeed(p.speedBps)
      })
      uploadSpeed.value = ''
      message.value = '上传完成，开始处理…'
      progress.value = 12
      await ingest(id, true)
      waitingGpu.value = false
      return
    }
    applyLocal(file.name.replace(/\.[^.]+$/, ''), meta)
  }

  async function loadDemo(meta: SongMeta = {}) {
    fileName.value = '示例曲目.wav'
    stage.value = 'align'
    progress.value = 5
    message.value = '加载示例…'
    if (await backendUp()) {
      const id = await createDemoSong(meta)
      await ingest(id, true)
      return
    }
    applyLocal('示例曲目', meta)
  }

  async function analyze(detect: 'algorithm' | 'model' = 'algorithm') {
    if (!song.value || !songId.value) return
    const token = loadGen
    const id = songId.value
    stage.value = 'analyze'
    progress.value = 20
    waitingGpu.value = false
    lastError.value = null
    message.value = detect === 'model' ? '模型检测音高节奏…' : '算法检测音高节奏…'
    if (usingBackend.value) {
      try {
        const jobId = await startAnalyze(id, detect)
        await pollJob(jobId, (job) => {
          if (!stillThis(token, id)) return
          stage.value = (job.stage === 'ready' ? 'ready' : job.stage) as PipelineStage
          progress.value = job.progress
          message.value = job.message
          waitingGpu.value = Boolean(job.waiting)
        })
        if (!stillThis(token, id)) return
        attachIssues(await fetchIssues(id))
        if (!stillThis(token, id)) return
        analyzed.value = true
        beatsRecomputedAfterAnalyze.value = false
        if (song.value) {
          const nextF0 = await fetchF0(id, 'fixed')
          if (!stillThis(token, id) || !song.value) return
          if (nextF0?.hz) nextF0.hz = markRaw(nextF0.hz)
          song.value.sentencesFixed = undefined
          song.value.melFixed = null
          song.value.f0Fixed = nextF0
          fillDuration(song.value)
        }
        if (!stillThis(token, id)) return
        audioFixedUrl.value = audioUrl(id, 'fixed') + `&t=${Date.now()}`
        stage.value = 'ready'
        progress.value = 100
        waitingGpu.value = false
      } catch (e) {
        if (stillThis(token, id)) {
          stage.value = 'ready'
          waitingGpu.value = false
          reportError(e)
          message.value = '分析未完成'
        }
        throw e
      }
      return
    }
    attachIssues(buildMockSong().issues.map((i) => ({ ...i, fixed: false })))
    analyzed.value = true
    beatsRecomputedAfterAnalyze.value = false
    stage.value = 'ready'
    progress.value = 100
    message.value = '分析完成'
  }

  function issuesByCategory(cat: IssueCategory | 'all') {
    return issues.value.filter((i) => cat === 'all' || issueBucket(i) === cat)
  }

  async function fixIssues(ids: string[]) {
    if (!songId.value) return
    const token = loadGen
    const id = songId.value
    stage.value = 'fix'
    progress.value = 30
    waitingGpu.value = false
    lastError.value = null
    message.value = '执行修复…'
    if (usingBackend.value) {
      try {
        const jobId = await startFix(id, ids)
        const completed = await pollJob(jobId, (job) => {
          if (!stillThis(token, id)) return
          stage.value = (job.stage === 'ready' ? 'ready' : job.stage) as PipelineStage
          progress.value = job.progress
          message.value = job.message
          waitingGpu.value = Boolean(job.waiting)
        })
        const completedRunId = completed.repair_run_id
        if (!completedRunId) throw new Error('修复任务未返回结果版本，请重新打开歌曲')
        if (!stillThis(token, id)) return
        const [nextIssues, nextF0, nextMel, fixedSent] = await Promise.all([
          fetchIssues(id),
          fetchF0(id, 'fixed', completedRunId),
          fetchMel(id, 'fixed', completedRunId),
          fetchSegments(id, 'fixed', completedRunId),
        ])
        if (!stillThis(token, id) || !song.value) return
        attachIssues(nextIssues)
        applyFixedView(nextF0, nextMel, fixedSent)
        if (nextMel?.regions?.length) {
          editedRegions.value = mergeTimeRanges([...editedRegions.value, ...nextMel.regions])
        }
        hasVocalEdits.value = hasVocalEdits.value || nextIssues.some((i) => i.fixed)
        const hasAcc = (song.value?.stems ?? []).some((s) => s.kind.toLowerCase() === 'accompaniment')
        const accVer = song.value?.accompVersion || 'orig'
        audioFixedUrl.value = audioUrl(id, 'vocals_fixed', completedRunId)
        audioFixedAccompUrl.value = hasAcc ? `${audioUrl(id, 'accomp_fixed')}&v=${encodeURIComponent(accVer)}` : null
        stage.value = 'ready'
        progress.value = 100
        waitingGpu.value = false
        message.value = '修复完成。勾选顶栏 A/B 对照：改过的听修后、看绿线，没改的仍是原声'
      } catch (e) {
        if (stillThis(token, id)) {
          stage.value = 'ready'
          waitingGpu.value = false
          reportError(e)
          message.value = '修复未完成'
        }
        throw e
      }
      return
    }
    const set = new Set(ids)
    issues.value = issues.value.map((i) => (set.has(i.id) ? { ...i, fixed: true } : i))
    stage.value = 'ready'
    progress.value = 100
    message.value = '修复完成'
  }

  async function unfixIssues(ids: string[]) {
    if (!ids.length || !songId.value) return
    const token = loadGen
    const id = songId.value
    stage.value = 'fix'
    progress.value = 30
    lastError.value = null
    message.value = '撤销修复…'
    if (usingBackend.value) {
      try {
        const jobId = await startUnfix(id, ids)
        const completed = await pollJob(jobId, (job) => {
          if (!stillThis(token, id)) return
          stage.value = (job.stage === 'ready' ? 'ready' : job.stage) as PipelineStage
          progress.value = job.progress
          message.value = job.message
          waitingGpu.value = Boolean(job.waiting)
        })
        const completedRunId = completed.repair_run_id
        if (!completedRunId) throw new Error('撤销任务未返回结果版本，请重新打开歌曲')
        if (!stillThis(token, id)) return
        const [nextIssues, nextF0, nextMel, fixedSent] = await Promise.all([
          fetchIssues(id),
          fetchF0(id, 'fixed', completedRunId),
          fetchMel(id, 'fixed', completedRunId),
          fetchSegments(id, 'fixed', completedRunId),
        ])
        if (!stillThis(token, id) || !song.value) return
        attachIssues(nextIssues)
        applyFixedView(nextF0, nextMel, fixedSent)
        hasVocalEdits.value = nextIssues.some((i) => i.fixed) || editedRegions.value.length > 0
        const hasAcc = (song.value?.stems ?? []).some((s) => s.kind.toLowerCase() === 'accompaniment')
        const accVer = song.value?.accompVersion || 'orig'
        audioFixedUrl.value = audioUrl(id, 'vocals_fixed', completedRunId)
        audioFixedAccompUrl.value = hasAcc ? `${audioUrl(id, 'accomp_fixed')}&v=${encodeURIComponent(accVer)}` : null
        stage.value = 'ready'
        progress.value = 100
        waitingGpu.value = false
        message.value = issues.value.some((i) => i.fixed) ? '已撤销所选修正' : '已全部撤销，曲线回到原 F0'
      } catch (e) {
        if (stillThis(token, id)) {
          stage.value = 'ready'
          waitingGpu.value = false
          reportError(e)
          message.value = '撤销未完成'
        }
        throw e
      }
      return
    }
    const set = new Set(ids)
    issues.value = issues.value.map((i) => (set.has(i.id) ? { ...i, fixed: false } : i))
    if (song.value && !issues.value.some((i) => i.fixed)) {
      song.value.f0Fixed = { hopSec: song.value.f0Orig.hopSec, hz: song.value.f0Orig.hz }
    }
    stage.value = 'ready'
    progress.value = 100
    message.value = '已撤销'
  }

  function stemMidiKey(stemId: string, variant: 'orig' | 'fixed' = 'orig'): string {
    return `${variant}:${stemId}`
  }

  function getStemMidi(stemId: string, variant: 'orig' | 'fixed' = 'orig'): StemMidiData | null {
    return stemMidiMap.value[stemMidiKey(stemId, variant)] ?? null
  }

  async function ensureStemMidi(
    stemId: string,
    variant: 'orig' | 'fixed' = 'orig',
  ): Promise<StemMidiData | null> {
    const id = songId.value
    if (!id || !usingBackend.value) return null
    const key = stemMidiKey(stemId, variant)
    if (stemMidiMap.value[key]) return stemMidiMap.value[key]!
    if (stemMidiLoading.value[key]) return null
    const token = loadGen
    stemMidiLoading.value = { ...stemMidiLoading.value, [key]: true }
    stemMidiError.value = { ...stemMidiError.value, [key]: '' }
    try {
      const data = await fetchStemMidi(id, stemId, variant)
      if (!stillThis(token, id)) return null
      if (data) {
        stemMidiMap.value = { ...stemMidiMap.value, [key]: data }
      }
      return data
    } catch (e) {
      if (stillThis(token, id)) {
        stemMidiError.value = { ...stemMidiError.value, [key]: toAppError(e).message }
      }
      return null
    } finally {
      if (stillThis(token, id)) {
        stemMidiLoading.value = { ...stemMidiLoading.value, [key]: false }
      }
    }
  }

  function setStemMidiNotes(
    stemId: string,
    notes: MidiNote[],
    sort = true,
    variant: 'orig' | 'fixed' = 'orig',
  ) {
    const key = stemMidiKey(stemId, variant)
    const existing = stemMidiMap.value[key]
    if (!existing) return
    const nextNotes = sort
      ? [...notes].sort((a, b) => a.start - b.start || a.midi - b.midi)
      : [...notes]
    const mids = nextNotes.map((n) => n.midi)
    stemMidiMap.value = {
      ...stemMidiMap.value,
      [key]: {
        ...existing,
        notes: nextNotes,
        note_count: nextNotes.length,
        midi_range: mids.length ? [Math.min(...mids), Math.max(...mids)] : existing.midi_range,
      },
    }
  }

  function applyWordTimingPatches(variant: 'orig' | 'fixed', updates: WordTimingPatch[]) {
    const data = song.value
    if (!data || !updates.length) return
    const useFixed = variant === 'fixed' && Boolean(data.sentencesFixed?.length)
    const src = useFixed ? data.sentencesFixed! : data.sentences
    const next = src.map((s) => ({ ...s, words: s.words.map((w) => ({ ...w })) }))
    const byIdx = new Map<number, number>()
    for (let pos = 0; pos < next.length; pos++) {
      byIdx.set(next[pos]!.index, pos)
    }
    const touched = new Set<number>()
    for (const u of updates) {
      const pos = byIdx.get(u.sentence_index) ?? u.sentence_index
      const s = next[pos]
      if (!s) continue
      const w = s.words[u.word_index]
      if (!w) continue
      w.start = Number(u.start.toFixed(4))
      w.end = Number(u.end.toFixed(4))
      touched.add(pos)
    }
    for (const pos of touched) {
      const s = next[pos]!
      const valid = s.words.filter((w) => w.end > w.start)
      if (valid.length) {
        s.start = Number(Math.min(...valid.map((w) => w.start)).toFixed(4))
        s.end = Number(Math.max(...valid.map((w) => w.end)).toFixed(4))
      }
    }
    if (useFixed) {
      data.sentencesFixed = markRaw(next)
    } else {
      data.sentences = markRaw(next)
    }
  }

  async function saveWordTimings(variant: 'orig' | 'fixed', updates: WordTimingPatch[]) {
    const id = songId.value
    if (!id || !usingBackend.value || !updates.length) return
    const updated = await patchWordTimings(id, variant, updates)
    const data = song.value
    if (!data || songId.value !== id) return
    if (variant === 'fixed' && data.sentencesFixed?.length) {
      data.sentencesFixed = markRaw(updated)
    } else {
      data.sentences = markRaw(updated)
    }
  }

  return {
    song,
    issues,
    analyzed,
    stage,
    progress,
    message,
    lastError,
    waitingGpu,
    uploadSpeed,
    fileName,
    songId,
    audioOrigUrl,
    audioFixedUrl,
    audioFixedAccompUrl,
    usingBackend,
    stemMidiMap,
    stemMidiLoading,
    stemMidiError,
    editedRegions,
    hasVocalEdits,
    beatsRecomputedAfterAnalyze,
    rhythmStaleReason,
    rhythmStaleMessage,
    markBeatsRecomputed,
    clearBeatsRecomputed,
    setMeasuredBeats,
    getStemMidi,
    ensureStemMidi,
    setStemMidiNotes,
    applyWordTimingPatches,
    saveWordTimings,
    openCount,
    fixedCount,
    highCount,
    displaySentences,
    sentencesForVariant,
    displayGroupFor,
    sentenceStatus,
    loadFromFile,
    loadDemo,
    openExisting,
    unload,
    analyze,
    issuesByCategory,
    fixIssues,
    unfixIssues,
    reportError,
    dismissError,
  }
})
