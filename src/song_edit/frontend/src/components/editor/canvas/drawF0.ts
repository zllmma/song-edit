import { hexAlpha, issueColor, type Issue, type NoteBlock, type Sentence } from '@/api/types'
import { mergeTimeRanges } from '@/utils/f0Compare'
import { buildNoteBlobs } from '@/utils/lyrics'
import { resolveRhythmDetails } from '@/utils/rhythmIssue'
import {
  ISSUE_DRAW_MIN_PX,
  ISSUE_LABEL_MIN_PX,
  NOTE_NAMES,
  WORD_DETAIL_MIN_PX,
  complementRanges,
  hzToMidi,
  issueLayer,
  sentenceWasStretched,
  timeToX,
  wordDurationDelta,
  wordStretchRanges,
  type TimedWordRef,
} from './geometry'
import { isRhythmCaption, isSentenceTempo } from './rhythmOverlay'

export interface VocalComparisonState {
  stretchSents: Set<number>
  editedF0Ranges: Array<[number, number]>
  comparing: boolean
  workHz: Float32Array
  workHop: number
  warpOn: boolean
}

export function computeVocalComparisonState(params: {
  variant: 'orig' | 'fixed'
  origHz: Float32Array
  origHop: number
  fixedHz: Float32Array
  fixedHop: number
  sentences: Sentence[]
  sentencesFixed?: Sentence[]
  issues: ReadonlyArray<Issue>
  editedRegions: ReadonlyArray<[number, number]>
  hasVocalEdits: boolean
  f0DiffRanges: ReadonlyArray<[number, number]>
  getIssueTimes: (iss: Issue) => { start: number; end: number }
}): VocalComparisonState {
  const {
    variant,
    origHz,
    origHop,
    fixedHz,
    fixedHop,
    sentences,
    sentencesFixed,
    issues,
    editedRegions,
    hasVocalEdits,
    f0DiffRanges,
    getIssueTimes,
  } = params

  const warpOn = variant === 'fixed' && Boolean(sentencesFixed?.length)
  const anyFixed = issues.some((i) => i.fixed)
  const stretchSents = new Set<number>()
  const stretchFixedRanges: Array<[number, number]> = []
  const sentenceTempoFixed = new Set(
    issues.filter((i) => i.fixed && isSentenceTempo(i)).map((i) => i.sentenceIndex),
  )

  if (variant === 'fixed' && sentencesFixed?.length) {
    const nSent = Math.min(sentences.length, sentencesFixed.length)
    for (let si = 0; si < nSent; si++) {
      const origS = sentences[si]!
      const fixedS = sentencesFixed[si]!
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
  if (variant === 'fixed') {
    for (const iss of issues) {
      if (!iss.fixed || isRhythmCaption(iss)) continue
      if (issueLayer(iss) !== 'f0') continue
      const mapped = getIssueTimes(iss)
      fixedIssueF0Ranges.push([mapped.start, mapped.end])
    }
  }

  const editedF0Ranges = mergeTimeRanges([
    ...editedRegions,
    ...stretchFixedRanges,
    ...fixedIssueF0Ranges,
    ...f0DiffRanges,
  ])
  const anyEdited = anyFixed || hasVocalEdits || editedF0Ranges.length > 0
  const comparing = anyEdited && variant === 'fixed'
  const workHz = comparing && fixedHz.length ? fixedHz : origHz
  const workHop = comparing && fixedHz.length ? fixedHop : origHop

  return {
    stretchSents,
    editedF0Ranges,
    comparing,
    workHz,
    workHop,
    warpOn,
  }
}

export function voicedMid(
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

export function strokeAlongF0(
  paint: CanvasRenderingContext2D,
  hz: Float32Array,
  hop: number,
  start: number,
  end: number,
  color: string,
  width: number,
  alpha: number,
  xOf: (t: number) => number,
  yMidi: (midi: number) => number,
  dash?: number[],
  srcOf?: (t: number) => number,
): void {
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
    const x = xOf(t)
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

function fillBetweenF0(
  paint: CanvasRenderingContext2D,
  a: Float32Array,
  aHop: number,
  b: Float32Array,
  bHop: number,
  start: number,
  end: number,
  fill: string,
  xOf: (t: number) => number,
  yMidi: (midi: number) => number,
  srcOf?: (t: number) => number,
): void {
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
    top.push({ x: xOf(t), y: yMidi(ma) })
    bot.push({ x: xOf(t), y: yMidi(mb) })
    lastIdx = i
  }
  flush()
}

function drawVArrow(
  paint: CanvasRenderingContext2D,
  x: number,
  y0: number,
  y1: number,
  color: string,
  label: string,
): void {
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

export interface F0SceneLayerParams {
  w: number
  left: number
  f0Top: number
  f0H: number
  f0Bottom: number
  t0: number
  t1: number
  viewStart: number
  pxPerSec: number
  pxPerSemi: number
  midiMin: number
  midiMax: number
  split: boolean
  origHz: Float32Array
  origHop: number
  fixedHz: Float32Array
  fixedHop: number
  workHz: Float32Array
  workHop: number
  comparing: boolean
  warpOn: boolean
  editedF0Ranges: ReadonlyArray<[number, number]>
  notes: ReadonlyArray<NoteBlock>
  timedWords: TimedWordRef[]
  toOrig: (t: number) => number
  toViewTime: (t: number) => number
  energyAt: (t: number) => number
  yMidi: (midi: number) => number
}

export function drawF0SceneLayer(
  paint: CanvasRenderingContext2D,
  params: F0SceneLayerParams,
): void {
  const {
    w,
    left,
    f0Top,
    f0H,
    f0Bottom,
    t0,
    t1,
    viewStart,
    pxPerSec,
    pxPerSemi,
    midiMin,
    midiMax,
    split,
    origHz,
    origHop,
    fixedHz,
    fixedHop,
    workHz,
    workHop,
    comparing,
    warpOn,
    editedF0Ranges,
    notes,
    timedWords,
    toOrig,
    toViewTime,
    energyAt,
    yMidi,
  } = params

  const xOf = (t: number) => timeToX(t, viewStart, pxPerSec, left)

  // 1) 能量气泡（noteBlobs）
  const rawBlobs = buildNoteBlobs(workHz, workHop, t0 - 0.08, t1 + 0.08, timedWords)
  const gapT = Math.max(0.028, 8 / pxPerSec)
  for (let i = 0; i < rawBlobs.length - 1; i++) {
    const a = rawBlobs[i]!
    const b = rawBlobs[i + 1]!
    if (b.start - a.end >= gapT) continue
    const mid = (a.end + b.start) / 2
    a.end = Math.min(a.end, mid - gapT / 2)
    b.start = Math.max(b.start, mid + gapT / 2)
  }
  const blobs = rawBlobs.filter((n) => n.end - n.start >= 0.04)

  const maxHalf = Math.max(8, (split ? 0.7 : 0.88) * pxPerSemi)
  const step = Math.min(origHop, 1 / Math.max(40, pxPerSec))
  const cap = 0.008
  paint.save()
  paint.beginPath()
  paint.rect(left, f0Top, w - left, f0H)
  paint.clip()
  for (const note of blobs) {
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
      xs.push(xOf(tt))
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

  // 2) 检测到的音符块
  if (notes.length && f0H > 0) {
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
      if (end <= start || note.midi < midiMin || note.midi > midiMax) continue
      const x = xOf(start)
      const y = yMidi(note.midi)
      const width = Math.max(1, xOf(end) - x)
      const height = Math.max(8, Math.min(16, pxPerSemi * 1.45))
      paint.beginPath()
      if (typeof paint.roundRect === 'function')
        paint.roundRect(x, y - height / 2, width, height, 3)
      else paint.rect(x, y - height / 2, width, height)
      paint.fillStyle = 'rgba(119, 95, 213, .24)'
      paint.fill()
      paint.strokeStyle = 'rgba(98, 81, 188, .70)'
      paint.lineWidth = 1
      paint.stroke()
      if (width >= 32) {
        const pitch = Math.round(note.midi)
        paint.fillStyle = '#343479'
        paint.fillText(
          NOTE_NAMES[((pitch % 12) + 12) % 12] + String(Math.floor(pitch / 12) - 1),
          x + 5,
          y,
        )
      }
    }
    paint.restore()
  }

  // 3) F0 曲线（改前改后对比模式 vs 单曲线模式）
  if (comparing) {
    const view0 = t0 - 0.05
    const view1 = t1 + 0.05

    // 3.1) 编辑片段高亮底带与顶部绿条提示
    paint.save()
    paint.beginPath()
    paint.rect(left, f0Top, Math.max(0, w - left), f0H)
    paint.clip()
    for (const [a, b] of editedF0Ranges) {
      const s = Math.max(a, view0)
      const e = Math.min(b, view1)
      if (e <= s) continue
      const x1 = xOf(s)
      const x2 = xOf(e)
      paint.fillStyle = 'rgba(21, 128, 61, 0.06)'
      paint.fillRect(x1, f0Top, Math.max(2, x2 - x1), f0H)
      paint.fillStyle = 'rgba(21, 128, 61, 0.55)'
      paint.fillRect(x1, f0Top, Math.max(2, x2 - x1), 3)
      paint.strokeStyle = 'rgba(21, 128, 61, 0.30)'
      paint.lineWidth = 1
      paint.setLineDash([3, 3])
      if (a >= view0 && a <= view1) {
        const xa = xOf(a)
        paint.beginPath()
        paint.moveTo(xa, f0Top)
        paint.lineTo(xa, f0Bottom)
        paint.stroke()
      }
      if (b >= view0 && b <= view1) {
        const xb = xOf(b)
        paint.beginPath()
        paint.moveTo(xb, f0Top)
        paint.lineTo(xb, f0Bottom)
        paint.stroke()
      }
      paint.setLineDash([])
    }
    paint.restore()

    // 3.2) 未修改区间画原曲线（橙实线）
    for (const [a, b] of complementRanges(view0, view1, [...editedF0Ranges])) {
      if (fixedHz.length) {
        strokeAlongF0(paint, fixedHz, fixedHop, a, b, '#a85b2a', 1.7, 0.92, xOf, yMidi)
      } else {
        strokeAlongF0(
          paint,
          origHz,
          origHop,
          a,
          b,
          '#a85b2a',
          1.7,
          0.92,
          xOf,
          yMidi,
          undefined,
          toOrig,
        )
      }
    }

    // 3.3) 编辑片段内同屏对比：差值带 + 改前橙虚线 + 改后绿实线
    for (const [a, b] of editedF0Ranges) {
      const s = Math.max(a, view0)
      const e = Math.min(b, view1)
      if (e <= s) continue
      if (fixedHz.length) {
        fillBetweenF0(
          paint,
          fixedHz,
          fixedHop,
          origHz,
          origHop,
          s,
          e,
          'rgba(21, 128, 61, 0.14)',
          xOf,
          yMidi,
          toOrig,
        )
      }
      strokeAlongF0(paint, origHz, origHop, s, e, '#d97706', 1.7, 0.82, xOf, yMidi, [5, 3], toOrig)
      if (fixedHz.length) {
        strokeAlongF0(paint, fixedHz, fixedHop, s, e, '#15803d', 2.3, 0.98, xOf, yMidi)
      }
    }

    // 3.4) 左上角对比图例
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
      paint,
      workHz,
      workHop,
      t0 - 0.05,
      t1 + 0.05,
      '#c42352',
      1.5,
      0.95,
      xOf,
      yMidi,
      undefined,
      warpOn && workHz === origHz ? toOrig : undefined,
    )
  }
}

export interface IssuesOverlayDrawParams {
  h: number
  left: number
  lyricH: number
  melTop: number
  melH: number
  f0Top: number
  t0: number
  t1: number
  viewStart: number
  pxPerSec: number
  pxPerSemi: number
  showF0: boolean
  showMel: boolean
  variant: 'orig' | 'fixed'
  comparing: boolean
  selectedIssueId: string | null
  issues: ReadonlyArray<Issue>
  workHz: Float32Array
  workHop: number
  fixedHz: Float32Array
  fixedHop: number
  isIssueVisible: (iss: Issue) => boolean
  getIssueTimes: (iss: Issue) => { start: number; end: number }
  mapOrigToView: (t: number) => number
  yMidi: (midi: number) => number
}

export function drawIssuesOverlay(
  paint: CanvasRenderingContext2D,
  params: IssuesOverlayDrawParams,
): void {
  const {
    h,
    left,
    lyricH,
    melTop,
    melH,
    f0Top,
    t0,
    t1,
    viewStart,
    pxPerSec,
    pxPerSemi,
    showF0,
    showMel,
    variant,
    comparing,
    selectedIssueId,
    issues,
    workHz,
    workHop,
    fixedHz,
    fixedHop,
    isIssueVisible,
    getIssueTimes,
    mapOrigToView,
    yMidi,
  } = params

  const xOf = (t: number) => timeToX(t, viewStart, pxPerSec, left)
  const showIssueLabels = pxPerSec >= ISSUE_LABEL_MIN_PX
  const showIssueBodies = pxPerSec >= ISSUE_DRAW_MIN_PX

  for (const iss of issues) {
    if (!isIssueVisible(iss)) continue
    const selected = selectedIssueId === iss.id
    if (!showIssueBodies && !selected) continue
    const { start: tStart, end: tEnd } = getIssueTimes(iss)
    if (tEnd < t0 || tStart > t1) continue
    const layer = issueLayer(iss)
    if (layer === 'f0' && !showF0) continue
    if (layer === 'mel' && !showMel) continue
    const x = xOf(tStart)
    const x2 = xOf(tEnd)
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
        strokeAlongF0(
          paint,
          workHz,
          workHop,
          tStart,
          tEnd,
          color,
          blobW + (selected ? 1.2 : 0.4),
          selected ? 0.38 : 0.22,
          xOf,
          yMidi,
        )
        strokeAlongF0(
          paint,
          workHz,
          workHop,
          tStart,
          tEnd,
          selected ? '#302956' : color,
          Math.max(1.6, blobW * 0.35),
          0.95,
          xOf,
          yMidi,
          techDash,
        )
      }
      const midX = xOf(span.t)
      const midY = yMidi(span.midi)
      if (iss.fixed && !comparing) {
        continue
      }
      if (iss.type === '半音纠错' || iss.type === '音高偏离') {
        const destMidi = iss.fixed
          ? hzToMidi(
              fixedHz[Math.max(0, Math.min(fixedHz.length - 1, Math.round(span.t / fixedHop)))]!,
            )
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
          drawVArrow(
            paint,
            midX + 10,
            midY,
            yMidi(destMidi),
            iss.fixed ? '#23785f' : color,
            `${iss.value >= 0 ? '+' : ''}${Math.round(iss.value)}¢`,
          )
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
        paint.fillText(label, xOf(tStart) + 4, Math.max(f0Top + 12, yMidi(span.hi) - 6))
      }
      continue
    }

    if (layer === 'time' || iss.category === 'rhythm') {
      if (isRhythmCaption(iss)) continue
      const rx = xOf(tStart)
      const rx2 = xOf(tEnd)
      const rw = Math.max(8, rx2 - rx)
      const y = h - lyricH
      const rDetails = resolveRhythmDetails(iss, { variant, mapOrigToView })
      paint.fillStyle = hexAlpha(color, iss.fixed ? 0.12 : rDetails.isEstimated ? 0.16 : 0.28)
      paint.fillRect(rx, y - 22, rw, 22)
      paint.strokeStyle = selected ? '#302956' : color
      if (rDetails.isEstimated && !selected) paint.setLineDash([3, 2])
      paint.strokeRect(rx, y - 22, rw, 22)
      paint.setLineDash([])
      const shift = -(iss.value || 0) / 1000
      const xFrom = xOf(tStart)
      const targetT = rDetails.targetStartView ?? tStart + shift
      const markTo = xOf(targetT)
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
}

export function drawStretchTrapezoids(
  paint: CanvasRenderingContext2D,
  params: {
    w: number
    h: number
    left: number
    lyricH: number
    t0: number
    t1: number
    viewStart: number
    pxPerSec: number
    comparing: boolean
    sentences: Sentence[]
    sentencesFixed?: Sentence[]
  },
): void {
  const { w, h, left, lyricH, t0, t1, viewStart, pxPerSec, comparing, sentences, sentencesFixed } =
    params
  if (pxPerSec < WORD_DETAIL_MIN_PX || !comparing || !sentencesFixed?.length) return

  const xOf = (t: number) => timeToX(t, viewStart, pxPerSec, left)
  const bandTop = h - lyricH - 20
  const bandBot = h - lyricH
  let labeled = false
  const nSent = Math.min(sentences.length, sentencesFixed.length)
  for (let si = 0; si < nSent; si++) {
    const fixedSent = sentencesFixed[si]
    if (fixedSent && (fixedSent.end < t0 - 0.5 || fixedSent.start > t1 + 0.5)) continue
    const ow = sentences[si]?.words ?? []
    const fw = fixedSent?.words ?? []
    const nWord = Math.min(ow.length, fw.length)
    for (let wi = 0; wi < nWord; wi++) {
      const a = ow[wi]!
      const b = fw[wi]!
      const dDur = wordDurationDelta(a, b)
      if (Math.abs(dDur) < 0.008) continue
      const ghostEnd = b.start + (a.end - a.start)
      const ox1 = xOf(b.start)
      const ox2 = xOf(ghostEnd)
      const nx1 = xOf(b.start)
      const nx2 = xOf(b.end)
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
