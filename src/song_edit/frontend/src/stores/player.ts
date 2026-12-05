import { computed, ref, watch } from 'vue'
import { defineStore } from 'pinia'
import type { AudioStem, IssueCategory } from '@/api/types'
import type { TimelineSelection } from '@/utils/lyrics'
import { mapTimeViaWords } from '@/utils/timeMap'
import { useSongStore } from './song'

export type DetectMode = 'algorithm' | 'model'
export type ViewLayer = 'both' | 'f0' | 'mel'
export type AudioVariant = 'orig' | 'fixed'
export type PointerMode = 'select' | 'pan'
export type MixMonitorMode = 'both' | 'vocals' | 'accomp'

const MIDI_LO = 24
const MIDI_HI = 96
const MIDI_SPAN_MIN = 6
const MIDI_SPAN_MAX = 48

export const usePlayerStore = defineStore('player', () => {
  const currentTime = ref(0)
  const playing = ref(false)
  const pxPerSec = ref(90)
  const viewStart = ref(0)
  const viewWidthPx = ref(900)
  const midiMin = ref(54)
  const midiMax = ref(76)
  const variant = ref<AudioVariant>('orig')
  const selectedStemId = ref<string | null>(null)
  const stemError = ref('')
  const viewLayer = ref<ViewLayer>('both')
  const selectedSentence = ref(0)
  const selectedIssueId = ref<string | null>(null)
  const issueCategory = ref<IssueCategory | 'all'>('all')
  const issueType = ref<string | 'all'>('all')
  const detectMode = ref<DetectMode>('algorithm')
  const loopOn = ref(false)
  const loopStart = ref(0)
  const loopEnd = ref(0)
  const pointerMode = ref<PointerMode>('select')
  const timelineSelection = ref<TimelineSelection | null>(null)
  const playingSelection = ref(false)
  // DAW 实时双轨混听（编辑结果：干声 + 同步伴奏 Web Audio 零漂移混合）
  const vocalGainDb = ref(0)
  const accompGainDb = ref(0)
  const mixMonitorMode = ref<MixMonitorMode>('both')
  const mixLoading = ref(false)
  const mixError = ref('')
  const hasAccompTrack = ref(false)
  let stopAtTime: number | null = null
  let timer: number | null = null
  const origEl = new Audio()
  const stemEl = new Audio()
  const fixedVocEl = new Audio()
  const fixedAccEl = new Audio()
  stemEl.preload = 'metadata'
  origEl.preload = 'auto'
  fixedVocEl.preload = 'auto'
  fixedAccEl.preload = 'auto'
  fixedVocEl.crossOrigin = 'anonymous'
  fixedAccEl.crossOrigin = 'anonymous'

  let audioCtx: AudioContext | null = null
  let vocalGainNode: GainNode | null = null
  let accompGainNode: GainNode | null = null
  let mixGraphReady = false
  let fixedVocalsUrl: string | null = null
  let fixedAccompUrl: string | null = null
  let mixPlaySeq = 0
  let lastDriftFixAt = 0

  function ensureAudioCtx(): AudioContext {
    if (!audioCtx) {
      const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      audioCtx = new Ctx()
      vocalGainNode = audioCtx.createGain()
      accompGainNode = audioCtx.createGain()
      vocalGainNode.connect(audioCtx.destination)
      accompGainNode.connect(audioCtx.destination)
    }
    if (!mixGraphReady && vocalGainNode && accompGainNode) {
      audioCtx.createMediaElementSource(fixedVocEl).connect(vocalGainNode)
      audioCtx.createMediaElementSource(fixedAccEl).connect(accompGainNode)
      mixGraphReady = true
    }
    applyMixerGains()
    return audioCtx
  }

  function dbToLinear(db: number): number {
    return Math.pow(10, db / 20)
  }

  function applyMixerGains() {
    if (!audioCtx || !vocalGainNode || !accompGainNode) return
    const now = audioCtx.currentTime
    const vLin = mixMonitorMode.value === 'accomp' ? 0 : dbToLinear(vocalGainDb.value)
    const aLin = mixMonitorMode.value === 'vocals' || !hasAccompTrack.value ? 0 : dbToLinear(accompGainDb.value)
    vocalGainNode.gain.setTargetAtTime(vLin, now, 0.015)
    accompGainNode.gain.setTargetAtTime(aLin, now, 0.015)
  }

  watch([vocalGainDb, accompGainDb, mixMonitorMode, hasAccompTrack], () => {
    applyMixerGains()
  })

  function stopMixStreams() {
    mixPlaySeq++
    mixLoading.value = false
    fixedVocEl.pause()
    fixedAccEl.pause()
  }

  function isWebAudioFixed(): boolean {
    return variant.value === 'fixed' && !selectedStemId.value && Boolean(fixedVocalsUrl)
  }

  function safeSeekMedia(el: HTMLAudioElement, t: number) {
    if (el.readyState < 1) return
    const dur = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : t
    const clamped = Math.max(0, Math.min(dur, t))
    if (Math.abs(el.currentTime - clamped) > 0.005) {
      try {
        el.currentTime = clamped
      } catch { /* ignore */ }
    }
  }

  function waitMediaReadyAt(el: HTMLAudioElement, targetTime: number, seq: number): Promise<boolean> {
    return new Promise((resolve) => {
      if (seq !== mixPlaySeq) {
        resolve(false)
        return
      }
      const finish = (ok: boolean) => {
        el.removeEventListener('loadedmetadata', onMeta)
        el.removeEventListener('canplay', onReady)
        el.removeEventListener('seeked', onReady)
        el.removeEventListener('error', onErr)
        window.clearTimeout(timeoutId)
        resolve(ok)
      }
      const onErr = () => finish(false)
      const onReady = () => {
        if (seq !== mixPlaySeq) {
          finish(false)
          return
        }
        if (el.readyState >= 2) finish(true)
      }
      const onMeta = () => {
        if (seq !== mixPlaySeq) {
          finish(false)
          return
        }
        safeSeekMedia(el, targetTime)
        if (el.readyState >= 3) finish(true)
      }
      const timeoutId = window.setTimeout(() => finish(el.readyState >= 2), 6000)

      if (el.readyState >= 1) {
        safeSeekMedia(el, targetTime)
        if (el.readyState >= 3) {
          finish(true)
          return
        }
      }
      el.addEventListener('loadedmetadata', onMeta)
      el.addEventListener('canplay', onReady)
      el.addEventListener('seeked', onReady)
      el.addEventListener('error', onErr)
    })
  }

  async function startMixStreams(offsetSec: number) {
    const seq = ++mixPlaySeq
    if (!fixedVocalsUrl) return
    const ctx = ensureAudioCtx()
    if (ctx.state === 'suspended') {
      void ctx.resume()
    }
    applyMixerGains()
    mixError.value = ''

    const needAcc = Boolean(fixedAccompUrl)
    const alreadyReady =
      fixedVocEl.readyState >= 3 && (!needAcc || fixedAccEl.readyState >= 3)
    if (!alreadyReady) mixLoading.value = true

    const [vocOk, accOk] = await Promise.all([
      waitMediaReadyAt(fixedVocEl, offsetSec, seq),
      needAcc ? waitMediaReadyAt(fixedAccEl, offsetSec, seq) : Promise.resolve(true),
    ])
    if (seq !== mixPlaySeq || !playing.value || !isWebAudioFixed()) {
      if (seq === mixPlaySeq) mixLoading.value = false
      return
    }
    mixLoading.value = false
    if (!vocOk) {
      mixError.value = '修后人声加载失败，请重试。'
      pause()
      return
    }

    safeSeekMedia(fixedVocEl, offsetSec)
    if (needAcc && accOk) {
      safeSeekMedia(fixedAccEl, offsetSec)
    }
    hasAccompTrack.value = Boolean(needAcc && accOk)
    applyMixerGains()

    const plays: Promise<unknown>[] = [fixedVocEl.play()]
    if (needAcc && accOk) plays.push(fixedAccEl.play())
    try {
      await Promise.all(plays)
    } catch (error: unknown) {
      if (seq !== mixPlaySeq || !playing.value || !isWebAudioFixed()) return
      if (error instanceof DOMException && error.name === 'AbortError') return
      mixError.value = '双轨播放启动失败，请重试。'
      pause()
    }
  }

  const viewEnd = computed(() => viewStart.value + viewWidthPx.value / pxPerSec.value)

  function followLyric() {
    if (loopOn.value) return
    const data = useSongStore().song
    if (!data) return
    const t = currentTime.value
    const sents = useSongStore().sentencesForVariant(variant.value)
    const s = sents.find((x) => t >= x.start && t <= x.end)
    if (s) selectedSentence.value = s.index
  }

  function activeEl() {
    return selectedStemId.value ? stemEl : origEl
  }

  function resetStem() {
    selectedStemId.value = null
    stemError.value = ''
    if (!stemEl.hasAttribute('src')) return
    stemEl.pause()
    stemEl.removeAttribute('src')
    stemEl.load()
  }

  function selectMix(next: AudioVariant) {
    resetStem()
    variant.value = next
  }

  function selectStem(stem: AudioStem) {
    const changed = selectedStemId.value !== stem.id || stemEl.getAttribute('src') !== stem.audioUrl
    const retry = Boolean(stemError.value)
    if (!changed && !retry) return
    stemError.value = ''
    stemEl.src = stem.audioUrl
    const previous = selectedStemId.value
    selectedStemId.value = stem.id
    variant.value = 'orig'
    if (previous === stem.id && playing.value) syncPlayback()
  }

  function syncMediaTime() {
    origEl.currentTime = currentTime.value
    if (selectedStemId.value) stemEl.currentTime = currentTime.value
    if (fixedVocalsUrl) safeSeekMedia(fixedVocEl, currentTime.value)
    if (fixedAccompUrl) safeSeekMedia(fixedAccEl, currentTime.value)
  }

  function startSelectedMedia() {
    if (isWebAudioFixed()) {
      void startMixStreams(currentTime.value)
      return
    }
    const el = activeEl()
    const source = el.getAttribute('src')
    void el.play().catch((error: unknown) => {
      if (!playing.value || el !== activeEl() || el.getAttribute('src') !== source) return
      if (error instanceof DOMException && error.name === 'AbortError') return
      if (el === stemEl) stemError.value = '此音轨暂时无法播放，可重新选择后再试。'
      pause()
    })
  }

  function hasAudio() {
    if (isWebAudioFixed()) return Boolean(fixedVocalsUrl)
    return Boolean(activeEl().getAttribute('src'))
  }

  function syncPlayback() {
    origEl.pause()
    stemEl.pause()
    stopMixStreams()
    if (!playing.value || !hasAudio()) return
    if (!isWebAudioFixed()) {
      activeEl().currentTime = currentTime.value
    }
    startSelectedMedia()
    startTimer()
  }

  function clampView() {
    const song = useSongStore().song
    const dur = song?.duration ?? 0
    const span = viewWidthPx.value / pxPerSec.value
    viewStart.value = Math.max(0, Math.min(Math.max(0, dur - span), viewStart.value))
  }

  /** 播放头碰到视口右沿：下一窗头接到上一窗尾。循环句内不翻页。 */
  function pageViewIfNeeded() {
    if (loopOn.value) return
    const end = viewEnd.value
    if (currentTime.value < end) return
    viewStart.value = end
    clampView()
  }

  function seek(t: number) {
    const dur = useSongStore().song?.duration ?? 0
    currentTime.value = Math.max(0, Math.min(dur, t))
    syncMediaTime()
    followLyric()
  }

  function stopTimer() {
    if (timer != null) cancelAnimationFrame(timer)
    timer = null
  }

  function startTimer() {
    stopTimer()
    const tick = () => {
      if (!playing.value) return
      if (isWebAudioFixed()) {
        if (!fixedVocEl.paused && fixedVocEl.readyState > 0) {
          currentTime.value = fixedVocEl.currentTime
          // 播放期自动纠偏：若伴奏相对人声漂移 >35ms，立即对齐（节流防抖）
          if (hasAccompTrack.value && !fixedAccEl.paused && fixedAccEl.readyState >= 2) {
            const drift = Math.abs(fixedAccEl.currentTime - fixedVocEl.currentTime)
            const nowMs = performance.now()
            if (drift > 0.035 && nowMs - lastDriftFixAt > 250) {
              lastDriftFixAt = nowMs
              safeSeekMedia(fixedAccEl, fixedVocEl.currentTime)
            }
          }
        }
      } else if (hasAudio() && (activeEl() !== stemEl || stemEl.readyState > 0)) {
        currentTime.value = activeEl().currentTime
      }
      followLyric()
      const vocDur =
        isWebAudioFixed() && Number.isFinite(fixedVocEl.duration) && fixedVocEl.duration > 0
          ? fixedVocEl.duration
          : 0
      const dur = Math.max(useSongStore().song?.duration ?? 0, vocDur)
      if (wrapLoop()) {
        timer = requestAnimationFrame(tick)
        return
      }
      if (stopAtTime != null && currentTime.value >= stopAtTime - 0.012) {
        currentTime.value = stopAtTime
        stopAtTime = null
        pause()
        return
      }
      if (dur > 0 && currentTime.value >= dur - 0.012) {
        currentTime.value = dur
        pause()
        return
      }
      pageViewIfNeeded()
      timer = requestAnimationFrame(tick)
    }
    timer = requestAnimationFrame(tick)
  }

  function wrapLoop() {
    if (!loopOn.value) return false
    const a = loopStart.value
    const b = loopEnd.value
    if (b <= a + 0.05) return false
    if (currentTime.value >= b - 0.012 || currentTime.value < a - 0.04) {
      seek(a)
      if (a < viewStart.value || a > viewEnd.value - 0.4) {
        viewStart.value = Math.max(0, a - 0.15)
        clampView()
      }
      if (playing.value && hasAudio()) startSelectedMedia()
      return true
    }
    return false
  }

  function syncLoopRange() {
    const store = useSongStore()
    const sents = store.sentencesForVariant(variant.value)
    const g = store.displayGroupFor(selectedSentence.value)
    const idxs = g?.sourceIndices ?? [selectedSentence.value]
    const parts = sents.filter((x) => idxs.includes(x.index))
    if (!parts.length) return
    const start = Math.min(...parts.map((x) => x.start))
    const end = Math.max(...parts.map((x) => x.end))
    loopStart.value = Math.max(0, start)
    loopEnd.value = Math.max(start + 0.12, end)
  }

  function toggleLoop() {
    loopOn.value = !loopOn.value
    if (loopOn.value) {
      syncLoopRange()
      seek(loopStart.value)
    }
  }

  function play() {
    if (playing.value) return
    if (loopOn.value) syncLoopRange()
    playing.value = true
    if (hasAudio()) {
      if (!isWebAudioFixed()) {
        activeEl().currentTime = currentTime.value
      }
      startSelectedMedia()
    } else {
      stopTimer()
      let t0 = currentTime.value
      let origin = performance.now()
      const tick = (now: number) => {
        if (!playing.value) return
        const dur = useSongStore().song?.duration ?? 0
        currentTime.value = t0 + (now - origin) / 1000
        followLyric()
        if (wrapLoop()) {
          t0 = currentTime.value
          origin = performance.now()
          timer = requestAnimationFrame(tick)
          return
        }
        if (stopAtTime != null && currentTime.value >= stopAtTime - 0.012) {
          currentTime.value = stopAtTime
          stopAtTime = null
          pause()
          return
        }
        if (currentTime.value >= dur) {
          currentTime.value = dur
          pause()
          return
        }
        pageViewIfNeeded()
        timer = requestAnimationFrame(tick)
      }
      timer = requestAnimationFrame(tick)
      return
    }
    startTimer()
  }

  function pause() {
    playing.value = false
    playingSelection.value = false
    stopAtTime = null
    origEl.pause()
    stemEl.pause()
    stopMixStreams()
    stopTimer()
  }

  function toggle() {
    if (playing.value) pause()
    else play()
  }

  function zoomAt(factor: number, anchorTime: number) {
    const duration = useSongStore().song?.duration ?? 0
    const minScale = duration > 0 ? Math.min(28, viewWidthPx.value / duration) : 28
    const next = Math.max(minScale, Math.min(420, pxPerSec.value * factor))
    const rel = (anchorTime - viewStart.value) * pxPerSec.value
    pxPerSec.value = next
    viewStart.value = anchorTime - rel / next
    clampView()
  }

  function clampPitch() {
    let lo = midiMin.value
    let hi = midiMax.value
    let span = hi - lo
    span = Math.max(MIDI_SPAN_MIN, Math.min(MIDI_SPAN_MAX, span))
    if (lo < MIDI_LO) {
      lo = MIDI_LO
      hi = lo + span
    }
    if (hi > MIDI_HI) {
      hi = MIDI_HI
      lo = hi - span
    }
    if (lo < MIDI_LO) lo = MIDI_LO
    midiMin.value = lo
    midiMax.value = lo + span
  }

  function panPitch(dMidi: number) {
    midiMin.value += dMidi
    midiMax.value += dMidi
    clampPitch()
  }

  function zoomPitchAt(factor: number, anchorMidi: number) {
    const old = midiMax.value - midiMin.value
    const span = Math.max(MIDI_SPAN_MIN, Math.min(MIDI_SPAN_MAX, old / factor))
    const rel = (anchorMidi - midiMin.value) / Math.max(1e-6, old)
    midiMin.value = anchorMidi - rel * span
    midiMax.value = midiMin.value + span
    clampPitch()
  }

  function zoomBothAt(factor: number, anchorTime: number, anchorMidi?: number) {
    zoomAt(factor, anchorTime)
    zoomPitchAt(factor, anchorMidi ?? (midiMin.value + midiMax.value) / 2)
  }

  function pan(dt: number) {
    viewStart.value += dt
    clampView()
  }

  function selectTimeRange(a: number, b: number) {
    const duration = useSongStore().song?.duration ?? 0
    const start = Math.max(0, Math.min(duration, Math.min(a, b)))
    const end = Math.max(0, Math.min(duration, Math.max(a, b)))
    timelineSelection.value = end > start ? { start, end } : null
  }

  function clearTimeRange() {
    timelineSelection.value = null
    if (playingSelection.value) pause()
    else stopAtTime = null
  }

  function playTimeRange(start?: number, end?: number) {
    const sel = timelineSelection.value
    const a = start ?? sel?.start
    const b = end ?? sel?.end
    if (a == null || b == null || b <= a + 0.02) return
    pause()
    if (a < viewStart.value || a > viewEnd.value - 0.2) {
      viewStart.value = Math.max(0, a - 0.3)
      clampView()
    }
    seek(a)
    stopAtTime = b
    playingSelection.value = true
    play()
  }

  function jumpTo(start: number, end: number, sentenceIndex?: number) {
    const pad = 0.35
    const need = Math.max(0.01, end - start) + pad * 2
    const width = Math.max(1, viewWidthPx.value)
    let span = width / Math.max(1, pxPerSec.value)
    if (need > span) {
      pxPerSec.value = Math.max(28, Math.min(420, width / need))
      span = width / pxPerSec.value
    }
    viewStart.value = (start + end) / 2 - span / 2
    seek(start)
    if (sentenceIndex != null) selectedSentence.value = sentenceIndex
    clampView()
  }

  function resetForSong() {
    pause()
    currentTime.value = 0
    selectMix('orig')
    mixMonitorMode.value = 'both'
    vocalGainDb.value = 0
    accompGainDb.value = 0
    mixError.value = ''
    loopOn.value = false
    loopStart.value = 0
    loopEnd.value = 0
    selectedSentence.value = 0
    selectedIssueId.value = null
    issueCategory.value = 'all'
    issueType.value = 'all'
    pointerMode.value = 'select'
    clearTimeRange()
    viewStart.value = 0
  }

  function setMixGains(vDb: number, aDb: number) {
    vocalGainDb.value = Math.max(-18, Math.min(12, Number(vDb) || 0))
    accompGainDb.value = Math.max(-24, Math.min(12, Number(aDb) || 0))
  }

  function bindAudio(orig?: string | null, fixedVocals?: string | null, fixedAccomp?: string | null) {
    const nextOrig = orig || ''
    if (origEl.getAttribute('src') !== nextOrig) {
      origEl.src = nextOrig
      if (!nextOrig) origEl.load()
    }
    const nextV = fixedVocals || null
    const nextA = fixedAccomp || null
    const vChanged = nextV !== fixedVocalsUrl
    const aChanged = nextA !== fixedAccompUrl
    fixedVocalsUrl = nextV
    fixedAccompUrl = nextA
    hasAccompTrack.value = Boolean(nextA)
    if (vChanged || aChanged) {
      stopMixStreams()
      mixError.value = ''
      if (vChanged) {
        if (nextV) fixedVocEl.src = nextV
        else {
          fixedVocEl.removeAttribute('src')
          fixedVocEl.load()
        }
      }
      if (aChanged) {
        if (nextA) fixedAccEl.src = nextA
        else {
          fixedAccEl.removeAttribute('src')
          fixedAccEl.load()
        }
      }
    }
    if (variant.value === 'fixed' && !nextV) variant.value = 'orig'
    syncMediaTime()
    if (playing.value) syncPlayback()
  }

  /** 离开编辑器：停播并丢掉媒体缓冲，避免后台继续响。 */
  function releaseAudio() {
    pause()
    resetStem()
    bindAudio(null, null, null)
  }

  function fitToF0(hz: Float32Array) {
    let lo = 128
    let hi = 0
    for (let i = 0; i < hz.length; i++) {
      const v = hz[i]!
      if (v <= 0) continue
      const m = 69 + 12 * Math.log2(v / 440)
      if (m < lo) lo = m
      if (m > hi) hi = m
    }
    if (hi > lo) {
      midiMin.value = Math.max(36, Math.floor(lo) - 3)
      midiMax.value = Math.min(96, Math.ceil(hi) + 3)
    }
  }

  function fitToMidiRange(lo: number, hi: number) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return
    let a = Math.max(MIDI_LO, Math.floor(Math.min(lo, hi)) - 3)
    let b = Math.min(MIDI_HI, Math.ceil(Math.max(lo, hi)) + 3)
    if (b - a < 14) {
      const mid = (a + b) / 2
      a = Math.max(MIDI_LO, Math.floor(mid - 7))
      b = Math.min(MIDI_HI, Math.ceil(mid + 7))
    }
    midiMin.value = a
    midiMax.value = b
    clampPitch()
  }

  function remapTimeline(from: AudioVariant, to: AudioVariant) {
    if (from === to) return
    const data = useSongStore().song
    const orig = data?.sentences
    const fixed = data?.sentencesFixed
    if (orig?.length && fixed?.length) {
      const src = from === 'fixed' ? fixed : orig
      const dst = to === 'fixed' ? fixed : orig
      const selection = timelineSelection.value
      if (selection) {
        selectTimeRange(
          mapTimeViaWords(selection.start, src, dst),
          mapTimeViaWords(selection.end, src, dst),
        )
      }
      const mappedT = mapTimeViaWords(currentTime.value, src, dst)
      viewStart.value = mapTimeViaWords(viewStart.value, src, dst)
      if (loopOn.value) {
        loopStart.value = mapTimeViaWords(loopStart.value, src, dst)
        loopEnd.value = mapTimeViaWords(loopEnd.value, src, dst)
      }
      seek(mappedT)
    } else {
      syncMediaTime()
    }
    if (loopOn.value) syncLoopRange()
    clampView()
  }

  watch([variant, selectedStemId], ([next], [prev]) => {
    if (next !== prev) remapTimeline(prev, next)
    if (playing.value) syncPlayback()
  })

  function onEnded() {
    if (loopOn.value) {
      seek(loopStart.value)
      if (playing.value) startSelectedMedia()
      return
    }
    pause()
  }

  origEl.addEventListener('ended', onEnded)
  stemEl.addEventListener('ended', onEnded)
  fixedVocEl.addEventListener('ended', () => {
    if (isWebAudioFixed()) onEnded()
  })
  stemEl.addEventListener('error', () => {
    if (activeEl() !== stemEl) return
    stemError.value = '此音轨暂时无法播放，可重新选择后再试。'
    pause()
  })

  watch(selectedSentence, () => {
    if (loopOn.value) syncLoopRange()
  })

  return {
    currentTime,
    playing,
    pxPerSec,
    viewStart,
    viewWidthPx,
    midiMin,
    midiMax,
    variant,
    selectedStemId,
    stemError,
    selectMix,
    selectStem,
    viewLayer,
    selectedSentence,
    selectedIssueId,
    issueCategory,
    issueType,
    detectMode,
    loopOn,
    loopStart,
    loopEnd,
    pointerMode,
    viewEnd,
    timelineSelection,
    playingSelection,
    vocalGainDb,
    accompGainDb,
    mixMonitorMode,
    mixLoading,
    mixError,
    hasAccompTrack,
    setMixGains,
    selectTimeRange,
    clearTimeRange,
    playTimeRange,
    seek,
    play,
    pause,
    toggle,
    toggleLoop,
    zoomAt,
    zoomPitchAt,
    zoomBothAt,
    pan,
    panPitch,
    jumpTo,
    clampView,
    bindAudio,
    releaseAudio,
    resetForSong,
    fitToF0,
    fitToMidiRange,
  }
})
