import type { Issue, MelSpec } from '@/api/types'

const MAGMA_R = new Uint8Array(256)
const MAGMA_G = new Uint8Array(256)
const MAGMA_B = new Uint8Array(256)

;(() => {
  const stops = [
    [0, 0, 0, 4],
    [0.2, 40, 11, 84],
    [0.4, 128, 22, 108],
    [0.6, 204, 64, 57],
    [0.8, 248, 156, 12],
    [1, 252, 253, 191],
  ] as const
  for (let idx = 0; idx < 256; idx++) {
    const x = idx / 255
    let i = 0
    while (i < stops.length - 2 && x > stops[i + 1]![0]) i++
    const a = stops[i]!
    const b = stops[i + 1]!
    const u = (x - a[0]) / Math.max(1e-6, b[0] - a[0])
    MAGMA_R[idx] = Math.round(a[1] + (b[1] - a[1]) * u)
    MAGMA_G[idx] = Math.round(a[2] + (b[2] - a[2]) * u)
    MAGMA_B[idx] = Math.round(a[3] + (b[3] - a[3]) * u)
  }
})()

export interface MelScratchCache {
  canvas: HTMLCanvasElement | null
  imgData: ImageData | null
}

export interface MelDrawParams {
  w: number
  left: number
  melTop: number
  melH: number
  t0: number
  pxPerSec: number
  variant: 'orig' | 'fixed'
  mel: MelSpec | null
  melFixed: MelSpec | null
  issues: ReadonlyArray<Issue>
  editedRegions: ReadonlyArray<[number, number]>
  hasVocalEdits: boolean
  toOrig: (t: number) => number
  getIssueTimes: (iss: Issue) => { start: number; end: number }
}

export function drawMelSpectrogram(
  paint: CanvasRenderingContext2D,
  cache: MelScratchCache,
  params: MelDrawParams,
): void {
  const {
    w,
    left,
    melTop,
    melH,
    t0,
    pxPerSec,
    variant,
    mel,
    melFixed,
    issues,
    editedRegions,
    hasVocalEdits,
    toOrig,
    getIssueTimes,
  } = params
  if (!mel || melH <= 0) return

  const hop = mel.hopSec
  const nMels = mel.nMels
  const plotW = Math.max(1, Math.floor(w - left))
  const melComparing =
    variant === 'fixed' &&
    (issues.some((i) => i.fixed) ||
      Boolean(melFixed?.regions?.length) ||
      editedRegions.length > 0 ||
      hasVocalEdits)
  const audioRanges: ReadonlyArray<[number, number]> = melComparing
    ? melFixed?.regions?.length
      ? melFixed.regions
      : editedRegions.length
        ? editedRegions
        : issues
            .filter((i) => i.fixed && (i.category === 'timbre' || i.category === 'rhythm'))
            .map((i) => {
              const r = getIssueTimes(i)
              return [r.start, r.end] as [number, number]
            })
    : []

  if (!cache.canvas) cache.canvas = document.createElement('canvas')
  if (cache.canvas.width !== plotW || cache.canvas.height !== nMels) {
    cache.canvas.width = plotW
    cache.canvas.height = nMels
    cache.imgData = null
  }
  const mctx = cache.canvas.getContext('2d')
  if (mctx) {
    if (!cache.imgData || cache.imgData.width !== plotW || cache.imgData.height !== nMels) {
      cache.imgData = mctx.createImageData(plotW, nMels)
    }
    const px = cache.imgData.data
    px.fill(0)
    const colsOrig = mel.cols
    const u8Orig = mel.u8
    const colsFix = melFixed?.cols ?? 0
    const u8Fix = melFixed?.u8
    const invPxPerSec = 1 / Math.max(1e-6, pxPerSec)
    const patchedFlags = new Uint8Array(plotW)

    for (let x = 0; x < plotW; x++) {
      const t = t0 + x * invPxPerSec
      if (t < 0) continue
      const iOrig = Math.floor(toOrig(t) / hop)
      if (iOrig < 0 || iOrig >= colsOrig) continue
      let useFix = false
      let iFix = 0
      if (u8Fix && audioRanges.length) {
        for (let r = 0; r < audioRanges.length; r++) {
          const rng = audioRanges[r]!
          if (t >= rng[0] && t <= rng[1]) {
            iFix = Math.floor(t / hop)
            if (iFix >= 0 && iFix < colsFix) useFix = true
            break
          }
        }
      }
      if (useFix) patchedFlags[x] = 1
      const thresh = useFix ? 5 : 20
      for (let b = 0; b < nMels; b++) {
        const v = useFix ? u8Fix![b * colsFix + iFix]! : u8Orig[b * colsOrig + iOrig]!
        if (v < thresh) continue
        const row = nMels - 1 - b
        const off = (row * plotW + x) * 4
        px[off] = MAGMA_R[v]!
        px[off + 1] = MAGMA_G[v]!
        px[off + 2] = MAGMA_B[v]!
        px[off + 3] = 255
      }
    }
    mctx.putImageData(cache.imgData, 0, 0)
    paint.imageSmoothingEnabled = false
    paint.drawImage(cache.canvas, left, melTop, plotW, melH)
    paint.imageSmoothingEnabled = true

    if (audioRanges.length) {
      paint.fillStyle = 'rgba(52,211,153,0.22)'
      let runStart = -1
      for (let x = 0; x <= plotW; x++) {
        const on = x < plotW && patchedFlags[x] === 1
        if (on && runStart < 0) runStart = x
        else if (!on && runStart >= 0) {
          paint.fillRect(left + runStart, melTop, x - runStart, 3)
          runStart = -1
        }
      }
    }
  }
  paint.fillStyle = '#9aa1b5'
  paint.font = '11px sans-serif'
  paint.textAlign = 'left'
  paint.fillText(
    melComparing && audioRanges.length ? 'Mel  绿条=已重算修过的列' : 'Mel',
    8,
    melTop + 14,
  )
}
