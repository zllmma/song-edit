/**
 * 浏览器端零延迟原生 Web Audio API 实时预听合成器（无任何第三方依赖）。
 * 供钢琴卷帘编辑拖动音符与区间序列试听使用。
 */
import type { MidiNote } from '@/api/types'

let sharedCtx: AudioContext | null = null
let activeStoppers: Array<() => void> = []
let seqTimer: number | null = null

function getCtx(): AudioContext | null {
  if (typeof window === 'undefined') return null
  const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  if (!Ctor) return null
  if (!sharedCtx) sharedCtx = new Ctor()
  if (sharedCtx.state === 'suspended') {
    void sharedCtx.resume().catch(() => {})
  }
  return sharedCtx
}

function midiToHz(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12)
}

function scheduleNoteAt(
  ctx: AudioContext,
  note: { midi: number; velocity?: number },
  when: number,
  durSec: number,
  instrument: string,
  masterGain: number,
) {
  const vel = Math.max(0.05, Math.min(1, (note.velocity ?? 84) / 127))
  const amp = masterGain * vel
  const inst = instrument.toLowerCase()

  if (inst === 'drums') {
    const midi = Math.round(note.midi)
    const gain = ctx.createGain()
    gain.connect(ctx.destination)
    if (midi === 35 || midi === 36) {
      // Kick
      const osc = ctx.createOscillator()
      osc.type = 'sine'
      osc.frequency.setValueAtTime(145, when)
      osc.frequency.exponentialRampToValueAtTime(48, when + 0.12)
      gain.gain.setValueAtTime(amp * 0.9, when)
      gain.gain.exponentialRampToValueAtTime(0.001, when + 0.28)
      osc.connect(gain)
      osc.start(when)
      osc.stop(when + 0.3)
      activeStoppers.push(() => { try { osc.stop() } catch { /* ignore */ } })
      return
    }
    // Snare / Hi-hat noise burst
    const dur = midi === 42 || midi === 44 ? 0.08 : 0.22
    const buf = ctx.createBuffer(1, Math.max(1, Math.floor(ctx.sampleRate * dur)), ctx.sampleRate)
    const data = buf.getChannelData(0)
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1
    const src = ctx.createBufferSource()
    src.buffer = buf
    const filter = ctx.createBiquadFilter()
    filter.type = midi === 38 || midi === 40 ? 'bandpass' : 'highpass'
    filter.frequency.setValueAtTime(midi === 38 || midi === 40 ? 1800 : 6500, when)
    gain.gain.setValueAtTime(amp * 0.5, when)
    gain.gain.exponentialRampToValueAtTime(0.001, when + dur)
    src.connect(filter)
    filter.connect(gain)
    src.start(when)
    activeStoppers.push(() => { try { src.stop() } catch { /* ignore */ } })
    return
  }

  const hz = midiToHz(note.midi)
  const osc1 = ctx.createOscillator()
  const osc2 = ctx.createOscillator()
  const filter = ctx.createBiquadFilter()
  const gain = ctx.createGain()

  const playDur = Math.max(0.06, Math.min(3.0, durSec))
  let attack = 0.008
  let release = 0.16

  if (inst === 'strings') {
    osc1.type = 'sawtooth'
    osc2.type = 'sawtooth'
    osc2.detune.setValueAtTime(8, when)
    filter.type = 'lowpass'
    filter.frequency.setValueAtTime(Math.min(4500, hz * 5.5), when)
    attack = 0.11
    release = 0.24
  } else if (inst === 'bass') {
    osc1.type = 'triangle'
    osc2.type = 'sine'
    filter.type = 'lowpass'
    filter.frequency.setValueAtTime(Math.min(1800, hz * 4), when)
    attack = 0.006
    release = 0.1
  } else if (inst === 'guitar' || inst === 'eguitar_clean') {
    osc1.type = 'triangle'
    osc2.type = 'sawtooth'
    osc2.detune.setValueAtTime(inst === 'eguitar_clean' ? -6 : -4, when)
    filter.type = 'lowpass'
    filter.frequency.setValueAtTime(Math.min(5600, hz * 6.8), when)
    filter.frequency.exponentialRampToValueAtTime(Math.max(320, hz * 2.4), when + playDur)
    release = 0.18
  } else if (inst === 'eguitar_dist') {
    osc1.type = 'sawtooth'
    osc2.type = 'square'
    osc2.detune.setValueAtTime(7, when)
    filter.type = 'lowpass'
    filter.frequency.setValueAtTime(Math.min(4800, hz * 7.5), when)
    release = 0.15
  } else if (inst === 'epiano') {
    osc1.type = 'sine'
    osc2.type = 'triangle'
    osc2.frequency.setValueAtTime(hz * 2, when)
    filter.type = 'lowpass'
    filter.frequency.setValueAtTime(6000, when)
    release = 0.22
  } else {
    // piano
    osc1.type = 'triangle'
    osc2.type = 'sine'
    osc2.frequency.setValueAtTime(hz * 2, when)
    filter.type = 'lowpass'
    filter.frequency.setValueAtTime(Math.min(7200, hz * 8), when)
    filter.frequency.exponentialRampToValueAtTime(Math.max(400, hz * 2.5), when + playDur + 0.12)
    release = 0.2
  }

  osc1.frequency.setValueAtTime(hz, when)
  if (inst !== 'piano' && inst !== 'epiano') {
    osc2.frequency.setValueAtTime(hz, when)
  }

  gain.gain.setValueAtTime(0.0001, when)
  gain.gain.linearRampToValueAtTime(amp, when + Math.min(attack, playDur * 0.4))
  gain.gain.setValueAtTime(amp * 0.72, when + playDur)
  gain.gain.exponentialRampToValueAtTime(0.0001, when + playDur + release)

  osc1.connect(filter)
  osc2.connect(filter)
  filter.connect(gain)
  gain.connect(ctx.destination)

  osc1.start(when)
  osc2.start(when)
  const stopAt = when + playDur + release + 0.02
  osc1.stop(stopAt)
  osc2.stop(stopAt)
  activeStoppers.push(() => {
    try { osc1.stop() } catch { /* ignore */ }
    try { osc2.stop() } catch { /* ignore */ }
  })
}

export function triggerNote(
  midi: number,
  velocity = 88,
  durationSec = 0.22,
  instrument = 'piano',
) {
  const ctx = getCtx()
  if (!ctx) return
  scheduleNoteAt(ctx, { midi, velocity }, ctx.currentTime + 0.005, durationSec, instrument, 0.22)
}

export function stopMidiPreview() {
  if (seqTimer != null) {
    window.clearTimeout(seqTimer)
    seqTimer = null
  }
  const stops = activeStoppers
  activeStoppers = []
  for (const fn of stops) fn()
}

export function playMidiSequence(
  notes: MidiNote[],
  fromTime: number,
  toTime: number,
  instrument = 'piano',
  onEnd?: () => void,
) {
  stopMidiPreview()
  const ctx = getCtx()
  if (!ctx) {
    onEnd?.()
    return
  }
  const visible = notes.filter((n) => n.end > fromTime && n.start < toTime)
  if (!visible.length) {
    onEnd?.()
    return
  }
  const baseWhen = ctx.currentTime + 0.04
  let maxEndOffset = 0
  for (const n of visible) {
    const startOff = Math.max(0, n.start - fromTime)
    const dur = Math.max(0.06, Math.min(toTime - Math.max(fromTime, n.start), n.end - Math.max(fromTime, n.start)))
    maxEndOffset = Math.max(maxEndOffset, startOff + dur + 0.2)
    scheduleNoteAt(ctx, n, baseWhen + startOff, dur, instrument, 0.16)
  }
  seqTimer = window.setTimeout(() => {
    seqTimer = null
    activeStoppers = []
    onEnd?.()
  }, Math.max(120, Math.round(maxEndOffset * 1000)))
}
