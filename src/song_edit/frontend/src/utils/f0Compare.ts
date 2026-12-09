export function mergeTimeRanges(
  ranges: ReadonlyArray<readonly [number, number]>,
  mergeGapSec = 0.04,
): Array<[number, number]> {
  const valid: Array<[number, number]> = []
  for (const r of ranges) {
    if (!r || r.length < 2) continue
    const a = Number(r[0])
    const b = Number(r[1])
    if (Number.isFinite(a) && Number.isFinite(b) && b > a + 1e-4) {
      valid.push([a, b])
    }
  }
  if (!valid.length) return []
  valid.sort((x, y) => x[0] - y[0] || x[1] - y[1])
  const out: Array<[number, number]> = [[valid[0]![0], valid[0]![1]]]
  for (let i = 1; i < valid.length; i++) {
    const [a, b] = valid[i]!
    const prev = out[out.length - 1]!
    if (a <= prev[1] + mergeGapSec) {
      if (b > prev[1]) prev[1] = b
    } else {
      out.push([a, b])
    }
  }
  return out
}

const hzToMidiSafe = (hz: number): number => (hz > 0 ? 69 + 12 * Math.log2(hz / 440) : NaN)

/**
 * 对比原始 F0 与修复后 F0，自动识别音高变化 >= 0.08 半音或有声/无声变化的时间区间。
 * 作为运行历史 `regions` 之外的兜底来源，覆盖所有形态的人声编辑对比。
 */
export function detectF0DiffRanges(
  origHz: Float32Array,
  origHop: number,
  fixedHz: Float32Array,
  fixedHop: number,
  toOrig?: (t: number) => number,
): Array<[number, number]> {
  if (!origHz.length || !fixedHz.length || origHz === fixedHz) return []
  if (origHop <= 0 || fixedHop <= 0) return []
  const srcOf = toOrig ?? ((t: number) => t)
  const raw: Array<[number, number]> = []
  let activeStart = -1
  let lastDiffTime = -1
  const gapTol = 0.16
  const padSec = 0.02
  const maxDur = fixedHz.length * fixedHop

  for (let k = 0; k < fixedHz.length; k++) {
    const t = k * fixedHop
    const oi = Math.round(srcOf(t) / origHop)
    const om = oi >= 0 && oi < origHz.length ? hzToMidiSafe(origHz[oi]!) : NaN
    const fm = hzToMidiSafe(fixedHz[k]!)
    const oVoiced = Number.isFinite(om)
    const fVoiced = Number.isFinite(fm)
    const isDiff = oVoiced !== fVoiced || (oVoiced && fVoiced && Math.abs(fm - om) >= 0.08)

    if (isDiff) {
      if (activeStart < 0) activeStart = t
      lastDiffTime = t
    } else if (activeStart >= 0 && t - lastDiffTime > gapTol) {
      if (lastDiffTime + fixedHop - activeStart >= 0.025) {
        raw.push([Math.max(0, activeStart - padSec), Math.min(maxDur, lastDiffTime + fixedHop + padSec)])
      }
      activeStart = -1
    }
  }
  if (activeStart >= 0 && lastDiffTime + fixedHop - activeStart >= 0.025) {
    raw.push([Math.max(0, activeStart - padSec), Math.min(maxDur, lastDiffTime + fixedHop + padSec)])
  }
  return mergeTimeRanges(raw, 0.08)
}
