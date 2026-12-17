import { hexAlpha, type AudioStem, type StemMidiData } from '@/api/types'
import { BLACK_KEY_PCS, DRUM_LANES, NOTE_NAMES, STEM_COLORS, timeToX } from './geometry'

export interface MidiPianoRollDrawParams {
  w: number
  contentH: number
  left: number
  t0: number
  t1: number
  viewStart: number
  pxPerSec: number
  midiMin: number
  midiMax: number
  stem: AudioStem | null
  stemLabel: string
  midiData: StemMidiData | null
  isLoading: boolean
  errMsg: string
  midiEditMode: boolean
  selectedMidiIdx: number | null
}

export function drawMidiPianoRoll(
  paint: CanvasRenderingContext2D,
  params: MidiPianoRollDrawParams,
): void {
  const {
    w,
    contentH,
    left,
    t0,
    t1,
    viewStart,
    pxPerSec,
    midiMin,
    midiMax,
    stem,
    stemLabel,
    midiData,
    isLoading,
    errMsg,
    midiEditMode,
    selectedMidiIdx,
  } = params
  if (!stem || contentH <= 0) return

  const xOf = (t: number) => timeToX(t, viewStart, pxPerSec, left)
  const now = -1
  const accent = STEM_COLORS[stem.kind.toLowerCase()] ?? '#514dc1'

  paint.fillStyle = '#fcfbff'
  paint.fillRect(0, 0, w, contentH)

  // 时间竖网格线
  for (let t = Math.floor(t0); t <= t1; t++) {
    const x = xOf(t)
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
    paint.fillText(`正在提取「${stemLabel}」MIDI 音符…`, left + (w - left) / 2, contentH / 2)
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

  const isDrum = Boolean(
    midiData?.is_drum ||
      stem.kind.toLowerCase() === 'drums' ||
      stem.kind.toLowerCase() === 'percussion',
  )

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
      const x1 = xOf(n.start)
      const x2 = xOf(n.end)
      const bw = Math.max(7, x2 - x1)
      const bh = Math.min(20, Math.max(10, laneH * 0.42))
      const velAlpha = 0.35 + (Math.max(0, Math.min(127, n.velocity)) / 127) * 0.6
      const active = now >= n.start && now <= n.end
      const isSelected = Boolean(midiEditMode && selectedMidiIdx === ni)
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
  const span = Math.max(1e-6, midiMax - midiMin)
  const pxPerSemi = Math.max(1, contentH - 16) / span
  const yOfMidi = (m: number) => contentH - 8 - ((m - midiMin) / span) * Math.max(1, contentH - 16)

  const loMidi = Math.floor(midiMin)
  const hiMidi = Math.ceil(midiMax)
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
      paint.fillText(`${NOTE_NAMES[pc]}${Math.floor(m / 12) - 1}`, 6, yMid)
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
    if (n.midi < midiMin - 1 || n.midi > midiMax + 1) continue
    const x1 = xOf(n.start)
    const x2 = xOf(n.end)
    const bw = Math.max(4, x2 - x1)
    const yMid = yOfMidi(n.midi)
    const velAlpha = 0.3 + (Math.max(0, Math.min(127, n.velocity)) / 127) * 0.62
    const active = now >= n.start && now <= n.end
    const isSelected = Boolean(midiEditMode && selectedMidiIdx === ni)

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
      paint.fillText(`${NOTE_NAMES[pc]}${Math.floor(n.midi / 12) - 1}`, x1 + 4, yMid + 0.5)
    }
  }
  paint.restore()

  if (!notes.length) {
    paint.fillStyle = '#5d6285'
    paint.font = '12px "PingFang SC","Microsoft YaHei",sans-serif'
    paint.textAlign = 'center'
    paint.textBaseline = 'middle'
    paint.fillText(
      `「${stemLabel}」未检出明显 MIDI 音符（可能该轨较安静）`,
      left + (w - left) / 2,
      contentH / 2,
    )
  }
  paint.textBaseline = 'alphabetic'
}

export interface ActiveMidiOverlayDrawParams {
  w: number
  contentH: number
  left: number
  t0: number
  t1: number
  viewStart: number
  pxPerSec: number
  currentTime: number
  midiMin: number
  midiMax: number
  stem: AudioStem | null
  midiData: StemMidiData | null
}

export function drawActiveMidiOverlay(
  paint: CanvasRenderingContext2D,
  params: ActiveMidiOverlayDrawParams,
): void {
  const { w, contentH, left, t0, t1, viewStart, pxPerSec, currentTime, midiMin, midiMax, stem, midiData } =
    params
  if (!stem || !midiData || !midiData.notes.length || contentH <= 0) return
  if (currentTime < t0 || currentTime > t1) return
  const xOf = (t: number) => timeToX(t, viewStart, pxPerSec, left)
  const isDrum = Boolean(
    midiData.is_drum ||
      stem.kind.toLowerCase() === 'drums' ||
      stem.kind.toLowerCase() === 'percussion',
  )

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
      if (n.start > currentTime) break
      if (n.end < currentTime) continue
      const lane = laneByMidi.get(n.midi) ?? laneByMidi.get(38)!
      const yMid = padY + lane.idx * laneH + laneH / 2
      const x1 = xOf(n.start)
      const x2 = xOf(n.end)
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
  const span = Math.max(1e-6, midiMax - midiMin)
  const pxPerSemi = Math.max(1, contentH - 16) / span
  const yOfMidi = (m: number) => contentH - 8 - ((m - midiMin) / span) * Math.max(1, contentH - 16)
  const barH = Math.max(5, Math.min(18, pxPerSemi * 0.84))
  for (const n of midiData.notes) {
    if (n.start > currentTime) break
    if (n.end < currentTime) continue
    if (n.midi < midiMin - 1 || n.midi > midiMax + 1) continue
    const x1 = xOf(n.start)
    const x2 = xOf(n.end)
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
