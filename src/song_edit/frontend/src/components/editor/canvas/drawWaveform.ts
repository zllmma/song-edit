import { NOTE_NAMES, timeToX } from './geometry'

export function sampleWaveformAt(
  waveform: Float32Array,
  origWfDur: number,
  toOrig: (t: number) => number,
  t: number,
): number {
  if (!waveform.length) return 0
  const u = (toOrig(t) / origWfDur) * (waveform.length - 1)
  const i = Math.max(0, Math.min(waveform.length - 2, Math.floor(u)))
  const f = u - i
  return waveform[i]! * (1 - f) + waveform[i + 1]! * f
}

export function drawWaveformBackground(
  paint: CanvasRenderingContext2D,
  params: {
    w: number
    left: number
    f0Top: number
    f0H: number
    viewStart: number
    pxPerSec: number
    waveform: Float32Array
    origWfDur: number
    toOrig: (t: number) => number
    selectedSentenceRange: { start: number; end: number } | null
  },
): void {
  const {
    w,
    left,
    f0Top,
    f0H,
    viewStart,
    pxPerSec,
    waveform,
    origWfDur,
    toOrig,
    selectedSentenceRange,
  } = params
  if (!waveform.length) return

  const midY = f0Top + f0H * 0.5
  const amp = Math.max(8, f0H * 0.46)
  paint.save()
  paint.beginPath()
  paint.rect(left, f0Top, Math.max(0, w - left), f0H)
  paint.clip()
  if (selectedSentenceRange) {
    const sx0 = timeToX(selectedSentenceRange.start, viewStart, pxPerSec, left)
    const sx1 = timeToX(selectedSentenceRange.end, viewStart, pxPerSec, left)
    paint.fillStyle = 'rgba(102, 86, 189, 0.07)'
    paint.fillRect(sx0, f0Top, Math.max(2, sx1 - sx0), f0H)
  }
  paint.beginPath()
  const xL = left
  const xR = w
  const amps = new Float32Array(xR - xL + 1)
  for (let x = xL; x <= xR; x++) {
    const t = viewStart + (x - left) / pxPerSec
    amps[x - xL] = sampleWaveformAt(waveform, origWfDur, toOrig, t)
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

export function drawPitchGrid(
  paint: CanvasRenderingContext2D,
  params: {
    w: number
    left: number
    f0Top: number
    f0H: number
    f0Bottom: number
    midiMin: number
    midiMax: number
    split: boolean
    yMidi: (midi: number) => number
  },
): void {
  const { w, left, f0Top, f0H, f0Bottom, midiMin, midiMax, split, yMidi } = params
  const semiPx = Math.max(1, f0H - 16) / Math.max(1e-6, midiMax - midiMin)
  const showNaturals = semiPx >= 13
  const showSharps = semiPx >= 20
  const showCents = semiPx >= 34
  for (let m = Math.floor(midiMin); m <= midiMax; m++) {
    const y = yMidi(m)
    if (y < f0Top + 2 || y > f0Bottom - 2) continue
    const pc = ((m % 12) + 12) % 12
    const isC = pc === 0
    const isNatural =
      pc === 0 || pc === 2 || pc === 4 || pc === 5 || pc === 7 || pc === 9 || pc === 11
    paint.strokeStyle = isC
      ? 'rgba(58, 48, 104, 0.16)'
      : isNatural
        ? 'rgba(58, 48, 104, 0.07)'
        : 'rgba(58, 48, 104, 0.04)'
    paint.lineWidth = isC ? 1.2 : 1
    paint.beginPath()
    paint.moveTo(left, y)
    paint.lineTo(w, y)
    paint.stroke()
    if (showCents && m < midiMax) {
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
      paint.fillText(`${NOTE_NAMES[pc]}${Math.floor(m / 12) - 1}`, 8, y + 3)
    }
  }
  if (split) {
    paint.fillStyle = '#616783'
    paint.font = '11px sans-serif'
    paint.textAlign = 'left'
    paint.fillText('F0', 8, f0Top + 14)
  }
}

export function drawSplitAndTimeGrid(
  paint: CanvasRenderingContext2D,
  params: {
    w: number
    h: number
    left: number
    lyricH: number
    f0Top: number
    gap: number
    split: boolean
    t0: number
    t1: number
    viewStart: number
    pxPerSec: number
  },
): void {
  const { w, h, left, lyricH, f0Top, gap, split, t0, t1, viewStart, pxPerSec } = params
  if (split) {
    paint.strokeStyle = 'rgba(58, 48, 104, 0.2)'
    paint.lineWidth = 1
    paint.beginPath()
    paint.moveTo(0, f0Top - gap / 2)
    paint.lineTo(w, f0Top - gap / 2)
    paint.stroke()
  }

  for (let t = Math.floor(t0); t <= t1; t++) {
    const x = timeToX(t, viewStart, pxPerSec, left)
    paint.strokeStyle = t % 4 === 0 ? 'rgba(58, 48, 104, 0.12)' : 'rgba(58, 48, 104, 0.05)'
    paint.beginPath()
    paint.moveTo(x, 0)
    paint.lineTo(x, h - lyricH)
    paint.stroke()
  }
}

export function drawLoopRegion(
  paint: CanvasRenderingContext2D,
  params: {
    h: number
    left: number
    lyricH: number
    loopOn: boolean
    loopStart: number
    loopEnd: number
    viewStart: number
    pxPerSec: number
  },
): void {
  const { h, left, lyricH, loopOn, loopStart, loopEnd, viewStart, pxPerSec } = params
  if (!loopOn) return
  const lx0 = timeToX(loopStart, viewStart, pxPerSec, left)
  const lx1 = timeToX(loopEnd, viewStart, pxPerSec, left)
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
