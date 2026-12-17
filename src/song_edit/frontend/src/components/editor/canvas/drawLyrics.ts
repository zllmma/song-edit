import { hexAlpha, type Sentence } from '@/api/types'
import type { TimelineSelection } from '@/utils/lyrics'
import { formatRhythmClock } from '@/utils/rhythmIssue'
import {
  ISSUE_LABEL_MIN_PX,
  SENTENCE_BAR_MIN_PX,
  WORD_DETAIL_MIN_PX,
  timeToX,
  wordDurationDelta,
} from './geometry'
import type { VisibleRhythmCaption } from './rhythmOverlay'

export interface ActiveWordEdgeVisual {
  time: number
  text: string
  start: number
  end: number
  dragging: boolean
  coupled: boolean
}

export interface BottomLyricsDrawParams {
  w: number
  h: number
  left: number
  lyricH: number
  t0: number
  t1: number
  viewStart: number
  pxPerSec: number
  currentTime: number
  isInstrumentalStem: boolean
  comparing: boolean
  stretchSents: ReadonlySet<number>
  origSentences: Sentence[]
  fixedSentences?: Sentence[]
  lyricSentences: Sentence[]
  activeSelection: TimelineSelection | null
  selectedSentenceGroupSet: ReadonlySet<number>
  visibleRhythmCaptions: ReadonlyArray<VisibleRhythmCaption>
  activeRhythmCaption: VisibleRhythmCaption | null
  selectedIssueId: string | null
  hoveredRhythmIssueId: string | null
  activeWordEdge: ActiveWordEdgeVisual | null
}

export function drawBottomLyricsAndPlayhead(
  paint: CanvasRenderingContext2D,
  params: BottomLyricsDrawParams,
): void {
  const {
    w,
    h,
    left,
    lyricH,
    t0,
    t1,
    viewStart,
    pxPerSec,
    currentTime,
    isInstrumentalStem,
    comparing,
    stretchSents,
    origSentences,
    fixedSentences,
    lyricSentences,
    activeSelection,
    selectedSentenceGroupSet,
    visibleRhythmCaptions,
    activeRhythmCaption,
    selectedIssueId,
    hoveredRhythmIssueId,
    activeWordEdge,
  } = params

  const xOf = (t: number) => timeToX(t, viewStart, pxPerSec, left)

  paint.fillStyle = '#fbfaff'
  paint.fillRect(0, h - lyricH, w, lyricH)
  paint.strokeStyle = 'rgba(58, 48, 104, 0.08)'
  paint.beginPath()
  paint.moveTo(0, h - lyricH)
  paint.lineTo(w, h - lyricH)
  paint.stroke()

  paint.textAlign = 'center'
  paint.textBaseline = 'middle'
  const showWordDetail = pxPerSec >= WORD_DETAIL_MIN_PX
  const showSentenceBars = !showWordDetail && pxPerSec >= SENTENCE_BAR_MIN_PX
  const lyricY = h - lyricH + 4
  const lyricBlockH = 28
  const gapPx = 3

  if (showWordDetail && !isInstrumentalStem && comparing && fixedSentences?.length) {
    const nSent = Math.min(origSentences.length, fixedSentences.length)
    for (let si = 0; si < nSent; si++) {
      const origS = origSentences[si]!
      if (!stretchSents.has(origS.index)) continue
      const ow = origS.words
      const fw = fixedSentences[si]!.words
      const nWord = Math.min(ow.length, fw.length)
      for (let wi = 0; wi < nWord; wi++) {
        const a = ow[wi]!
        const b = fw[wi]!
        if (Math.abs(wordDurationDelta(a, b)) < 0.008) continue
        const ghostEnd = b.start + (a.end - a.start)
        if (ghostEnd < t0 || b.start > t1) continue
        const x1 = xOf(b.start)
        const x2 = xOf(ghostEnd)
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

  if (showWordDetail) {
    for (const s of lyricSentences) {
      if (s.end < t0 || s.start > t1) continue
      const inSel = selectedSentenceGroupSet.has(s.index)
      for (const word of s.words) {
        if (word.end < t0 || word.start > t1) continue
        const x1 = xOf(word.start)
        const x2 = xOf(word.end)
        const bx = x1 + gapPx / 2
        const bw = Math.max(10, x2 - x1 - gapPx)
        const singing = currentTime >= word.start && currentTime < word.end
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
        paint.font =
          singing || inRange
            ? 'bold 13.5px "PingFang SC","Noto Sans CJK SC",sans-serif'
            : '13px "PingFang SC","Noto Sans CJK SC",sans-serif'
        paint.fillText(word.text, bx + bw / 2, lyricY + lyricBlockH / 2 + 0.5)
      }
    }
  } else if (showSentenceBars) {
    for (const s of lyricSentences) {
      if (s.end < t0 || s.start > t1 || s.end <= s.start) continue
      const x1 = xOf(s.start)
      const x2 = xOf(s.end)
      const bx = x1 + 1.5
      const bw = Math.max(4, x2 - x1 - 3)
      const singing = currentTime >= s.start && currentTime < s.end
      const inRange = Boolean(
        activeSelection &&
          s.end > activeSelection.start + 0.01 &&
          s.start < activeSelection.end - 0.01,
      )
      const inSel = selectedSentenceGroupSet.has(s.index)
      paint.beginPath()
      if (typeof paint.roundRect === 'function')
        paint.roundRect(bx, lyricY + 2, bw, lyricBlockH - 4, 5)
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
    paint.fillText(
      '视图较缩略，滚轮放大可查看逐字歌词与检测标注',
      left + (w - left) / 2,
      lyricY + lyricBlockH / 2,
    )
  }

  if (!isInstrumentalStem) {
    const captionY = h - 10
    for (const cap of visibleRhythmCaptions) {
      if (cap.end < t0 || cap.start > t1) continue
      const selected = selectedIssueId === cap.id
      const hovered = hoveredRhythmIssueId === cap.id
      if (pxPerSec < ISSUE_LABEL_MIN_PX && !selected && !hovered) continue
      const rx = xOf(cap.start)
      const rx2 = xOf(cap.end)
      const boxW = Math.max(20, rx2 - rx)
      if (rx + boxW < left || rx > w) continue
      const est = cap.details.isEstimated
      paint.save()
      paint.fillStyle = hexAlpha(
        cap.color,
        cap.fixed
          ? est
            ? 0.08
            : 0.12
          : hovered || selected
            ? est
              ? 0.24
              : 0.34
            : est
              ? 0.14
              : 0.26,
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
    if (
      activeRhythmCaption &&
      activeRhythmCaption.isWordRhythm &&
      activeRhythmCaption.details.targetStartView != null
    ) {
      const targetT = activeRhythmCaption.details.targetStartView
      const xFrom = xOf(activeRhythmCaption.start)
      const xTo = xOf(targetT)
      const est = activeRhythmCaption.details.isEstimated
      const guideColor = activeRhythmCaption.color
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
    if (activeWordEdge && activeWordEdge.time >= t0 && activeWordEdge.time <= t1) {
      const gx = xOf(activeWordEdge.time)
      if (gx >= left && gx <= w) {
        if (activeWordEdge.dragging) {
          paint.save()
          paint.strokeStyle = '#5144cc'
          paint.lineWidth = 1.5
          paint.setLineDash([4, 3])
          paint.beginPath()
          paint.moveTo(gx, 0)
          paint.lineTo(gx, h - lyricH)
          paint.stroke()
          paint.setLineDash([])
          const dur = Math.max(0, activeWordEdge.end - activeWordEdge.start)
          const modeHint = activeWordEdge.coupled ? ' · 联动（Shift 拖可分开）' : ' · 独立边界'
          const badge = `「${activeWordEdge.text}」 ${activeWordEdge.start.toFixed(2)}–${activeWordEdge.end.toFixed(2)}s (${dur.toFixed(2)}s)${modeHint}`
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

  const px = xOf(currentTime)
  paint.strokeStyle = '#a46419'
  paint.lineWidth = 1.5
  paint.beginPath()
  paint.moveTo(px, 0)
  paint.lineTo(px, h)
  paint.stroke()
}
