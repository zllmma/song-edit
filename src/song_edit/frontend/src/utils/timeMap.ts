export type WordSpan = { start: number; end: number }
export type SentWords = { words: WordSpan[] }
type WordPair = { a: WordSpan; b: WordSpan }

const pairCache = new WeakMap<SentWords[], WeakMap<SentWords[], WordPair[]>>()

function wordPairs(src: SentWords[], dst: SentWords[]) {
  let inner = pairCache.get(src)
  const hit = inner?.get(dst)
  if (hit) return hit
  const out: WordPair[] = []
  const n = Math.min(src.length, dst.length)
  for (let si = 0; si < n; si++) {
    const ow = src[si]?.words ?? []
    const fw = dst[si]?.words ?? []
    const wn = Math.min(ow.length, fw.length)
    for (let i = 0; i < wn; i++) out.push({ a: ow[i]!, b: fw[i]! })
  }
  out.sort((p, q) => p.a.start - q.a.start || p.a.end - q.a.end)
  if (!inner) {
    inner = new WeakMap<SentWords[], WordPair[]>()
    pairCache.set(src, inner)
  }
  inner.set(dst, out)
  return out
}

/** 最右一个 a.start <= t 的字；-1 表示落在第一字之前。 */
function pairIndexAt(t: number, pairs: WordPair[]) {
  let lo = 0
  let hi = pairs.length - 1
  let ans = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (pairs[mid]!.a.start <= t) {
      ans = mid
      lo = mid + 1
    } else hi = mid - 1
  }
  return ans
}

function mapAt(t: number, pairs: WordPair[]) {
  const i = pairIndexAt(t, pairs)
  if (i < 0) {
    const { a, b } = pairs[0]!
    return t + (b.start - a.start)
  }
  const { a, b } = pairs[i]!
  if (t <= a.end) {
    const dur = a.end - a.start
    if (dur <= 1e-9) return b.start
    return b.start + ((t - a.start) / dur) * (b.end - b.start)
  }
  const next = pairs[i + 1]
  if (!next) return t + (b.end - a.end)
  const gap = next.a.start - a.end
  if (gap <= 1e-9) return next.b.start
  return b.end + ((t - a.end) / gap) * (next.b.start - b.end)
}

/** 按 (src, dst) 引用缓存字对表；每次查询 O(log N) 独立二分，零重复排序分配。 */
export function makeTimeMapper(src?: SentWords[], dst?: SentWords[]) {
  const pairs = src?.length && dst?.length ? wordPairs(src, dst) : []
  return (t: number) => (pairs.length ? mapAt(t, pairs) : t)
}

/** 按字对齐的分段线性映射（含字间空隙）。对调 src/dst 即逆映射。 */
export function mapTimeViaWords(t: number, src: SentWords[], dst: SentWords[]) {
  if (!src?.length || !dst?.length) return t
  const pairs = wordPairs(src, dst)
  return pairs.length ? mapAt(t, pairs) : t
}

export function mapRangeViaWords(
  t0: number,
  t1: number,
  orig: SentWords[],
  fixed: SentWords[],
) {
  if (!orig?.length || !fixed?.length) return null
  const pairs = wordPairs(orig, fixed)
  if (!pairs.length) return null
  const mid = (t0 + t1) / 2
  const idx = pairIndexAt(mid, pairs)
  if (idx >= 0) {
    const { a, b } = pairs[idx]!
    if (mid >= a.start && mid <= a.end) return { start: b.start, end: b.end }
  }
  return null
}

/** 字级节奏用整字框；句级快慢和音高/技巧按起止分别插值。 */
export function mapIssueTimes(
  iss: { start: number; end: number; category?: string; layer?: string; type?: string },
  variant: 'orig' | 'fixed',
  orig?: SentWords[],
  fixed?: SentWords[],
): { start: number; end: number } {
  if (variant !== 'fixed' || !orig?.length || !fixed?.length) {
    return { start: iss.start, end: iss.end }
  }
  const sentenceTempo = iss.type === '节奏偏快' || iss.type === '节奏偏慢'
  const wordRhythm = !sentenceTempo && (iss.layer === 'time' || iss.category === 'rhythm')
  if (wordRhythm) {
    const mapped = mapRangeViaWords(iss.start, iss.end, orig, fixed)
    if (mapped) return mapped
  }
  let start = mapTimeViaWords(iss.start, orig, fixed)
  let end = mapTimeViaWords(iss.end, orig, fixed)
  if (end < start) {
    const tmp = start
    start = end
    end = tmp
  }
  return { start, end }
}
