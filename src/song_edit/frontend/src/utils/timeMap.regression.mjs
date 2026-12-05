#!/usr/bin/env node
/** 回归：makeTimeMapper 必须保持无状态独立二分。不要改 timeMap.ts 来迁就本文件。 */
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const src = readFileSync(join(here, 'timeMap.ts'), 'utf8')
const mapper = src.split('export function makeTimeMapper')[1]?.split('export function')[0] || ''
if (!src.includes('function pairIndexAt')) {
  throw new Error('timeMap.ts 必须用 pairIndexAt 二分，不要退回游标')
}
if (/\bcursor\s*=/.test(mapper) || /\blet cursor\b/.test(mapper)) {
  throw new Error('makeTimeMapper 不能再引入共享 cursor')
}

function wordPairs(srcSents, dstSents) {
  const out = []
  const n = Math.min(srcSents.length, dstSents.length)
  for (let si = 0; si < n; si++) {
    const ow = srcSents[si]?.words ?? []
    const fw = dstSents[si]?.words ?? []
    const wn = Math.min(ow.length, fw.length)
    for (let i = 0; i < wn; i++) out.push({ a: ow[i], b: fw[i] })
  }
  out.sort((p, q) => p.a.start - q.a.start || p.a.end - q.a.end)
  return out
}

function pairIndexAt(t, pairs) {
  let lo = 0
  let hi = pairs.length - 1
  let ans = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (pairs[mid].a.start <= t) {
      ans = mid
      lo = mid + 1
    } else hi = mid - 1
  }
  return ans
}

function mapAt(t, pairs) {
  const i = pairIndexAt(t, pairs)
  if (i < 0) {
    const { a, b } = pairs[0]
    return t + (b.start - a.start)
  }
  const { a, b } = pairs[i]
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

function makeTimeMapper(srcSents, dstSents) {
  const pairs = srcSents?.length && dstSents?.length ? wordPairs(srcSents, dstSents) : []
  return (t) => (pairs.length ? mapAt(t, pairs) : t)
}

const orig = [{ words: [{ start: 0, end: 1 }, { start: 1.2, end: 2 }] }]
const fixed = [{ words: [{ start: 0, end: 2 }, { start: 2.4, end: 3.2 }] }]
const toOrig = makeTimeMapper(fixed, orig)
const times = [2.8, 0.1, 1.5, 3.0, 0.5]
const once = times.map(toOrig)
const again = [...times].reverse().map(toOrig).reverse()
for (let i = 0; i < times.length; i++) {
  if (Math.abs(once[i] - again[i]) > 1e-9) {
    throw new Error(`乱序查询不一致 t=${times[i]} ${once[i]} vs ${again[i]}`)
  }
}
if (Math.abs(toOrig(0) - 0) > 1e-9) throw new Error('t=0 应对回原曲 0')
console.log('timeMap regression ok')
