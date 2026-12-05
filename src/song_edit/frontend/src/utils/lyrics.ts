const hzToMidi = (hz: number) => (hz > 0 ? 69 + 12 * Math.log2(hz / 440) : NaN)

/** 按音高粘滞切音符：颤音不拆，词不准也不丢棍。midi 为这段中位数，贴在 F0 上。 */
export function stickyNotes(
  hz: Float32Array,
  hop: number,
  t0: number,
  t1: number,
): Array<{ start: number; end: number; midi: number }> {
  const out: Array<{ start: number; end: number; midi: number }> = []
  if (!hz.length || hop <= 0 || t1 <= t0) return out
  const hold = 0.85
  const minNew = Math.max(3, Math.round(0.14 / hop))
  const i0 = Math.max(0, Math.floor(t0 / hop))
  const i1 = Math.min(hz.length - 1, Math.ceil(t1 / hop))
  let i = i0
  while (i <= i1) {
    const m0 = hzToMidi(hz[i]!)
    if (!Number.isFinite(m0)) {
      i++
      continue
    }
    let cur = m0
    const vals = [m0]
    let j = i + 1
    while (j <= i1) {
      const mj = hzToMidi(hz[j]!)
      if (!Number.isFinite(mj)) break
      if (Math.abs(mj - cur) <= hold) {
        vals.push(mj)
        cur = vals.reduce((a, b) => a + b, 0) / vals.length
        j++
        continue
      }
      let back = false
      const j1 = Math.min(i1, j + minNew)
      for (let k = j; k <= j1; k++) {
        const mk = hzToMidi(hz[k]!)
        if (Number.isFinite(mk) && Math.abs(mk - cur) <= hold) {
          back = true
          break
        }
      }
      if (!back) break
      vals.push(mj)
      j++
    }
    if ((j - i) * hop >= 0.1) {
      const sorted = [...vals].sort((a, b) => a - b)
      out.push({
        start: i * hop,
        end: j * hop,
        midi: sorted[Math.floor(sorted.length / 2)]!,
      })
    }
    i = Math.max(j, i + 1)
  }
  return out
}

function medianInRange(hz: Float32Array, hop: number, start: number, end: number) {
  const i0 = Math.max(0, Math.floor(start / hop))
  const i1 = Math.min(hz.length - 1, Math.ceil(end / hop))
  const vals: number[] = []
  let first = -1
  let last = -1
  for (let i = i0; i <= i1; i++) {
    const m = hzToMidi(hz[i]!)
    if (!Number.isFinite(m)) continue
    if (first < 0) first = i
    last = i
    vals.push(m)
  }
  if (first < 0 || vals.length < 4 || (last - first) * hop < 0.05) return null
  vals.sort((a, b) => a - b)
  return {
    start: first * hop,
    end: (last + 1) * hop,
    midi: vals[Math.floor(vals.length / 2)]!,
  }
}

/** 有词则一字一棍（粘住颤音/滑音），没词的有声音高再按 F0 补棍。 */
export function buildNoteBlobs(
  hz: Float32Array,
  hop: number,
  t0: number,
  t1: number,
  words: Array<{ start: number; end: number }>,
): Array<{ start: number; end: number; midi: number }> {
  const parts = stickyNotes(hz, hop, t0, t1)
  if (!words.length) return parts
  const viewWords = words.filter((w) => w.end >= t0 - 0.05 && w.start <= t1 + 0.05)
  const owner = parts.map(() => -1)
  for (let i = 0; i < parts.length; i++) {
    const n = parts[i]!
    let best = -1
    let bestOv = 0.04
    for (let wi = 0; wi < viewWords.length; wi++) {
      const w = viewWords[wi]!
      const ov = Math.min(n.end, w.end) - Math.max(n.start, w.start)
      if (ov > bestOv) {
        bestOv = ov
        best = wi
      }
    }
    owner[i] = best
  }
  const out: Array<{ start: number; end: number; midi: number }> = []
  for (let wi = 0; wi < viewWords.length; wi++) {
    const grouped = parts.filter((_, i) => owner[i] === wi)
    if (grouped.length) {
      const start = Math.min(...grouped.map((n) => n.start))
      const end = Math.max(...grouped.map((n) => n.end))
      out.push(medianInRange(hz, hop, start, end) ?? {
        start,
        end,
        midi: grouped[Math.floor(grouped.length / 2)]!.midi,
      })
    } else {
      const blob = medianInRange(hz, hop, viewWords[wi]!.start, viewWords[wi]!.end)
      if (blob) out.push(blob)
    }
  }
  for (let i = 0; i < parts.length; i++) {
    if (owner[i] < 0 && parts[i]!.end - parts[i]!.start >= 0.12) out.push(parts[i]!)
  }
  out.sort((a, b) => a.start - b.start)
  return out
}

export interface DisplaySentence {
  index: number
  text: string
  start: number
  end: number
  words: Array<{ text: string; start: number; end: number }>
  sourceIndices: number[]
}

/** 侧栏展示用：STARS 字时不动，只把过碎的短句粘回邻句。 */
export function mergeSentencesForDisplay(
  sentences: Array<{
    index: number
    text: string
    start: number
    end: number
    words: Array<{ text: string; start: number; end: number }>
  }>,
): DisplaySentence[] {
  const src = [...sentences].sort((a, b) => a.start - b.start)
  if (!src.length) return []
  const groups: DisplaySentence[] = []
  const take = (s: (typeof src)[0]): DisplaySentence => ({
    index: 0,
    text: s.text,
    start: s.start,
    end: s.end,
    words: [...s.words],
    sourceIndices: [s.index],
  })
  groups.push(take(src[0]!))
  for (let i = 1; i < src.length; i++) {
    const cur = src[i]!
    const prev = groups[groups.length - 1]!
    const gap = cur.start - prev.end
    const a = prev.text.length
    const b = cur.text.length
    const glue =
      gap < 1.05 && (Math.min(a, b) <= 2 || (a <= 3 && b <= 3))
    if (glue) {
      prev.text += cur.text
      prev.end = cur.end
      prev.words.push(...cur.words)
      prev.sourceIndices.push(cur.index)
    } else {
      groups.push(take(cur))
    }
  }
  groups.forEach((g, i) => {
    g.index = i
  })
  return groups
}

export interface TimelineSelection {
  start: number
  end: number
}

export function overlapsSelection(interval: TimelineSelection, selection: TimelineSelection) {
  return interval.end > interval.start && interval.start < selection.end && interval.end > selection.start
}
