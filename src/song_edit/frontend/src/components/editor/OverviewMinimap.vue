<script setup lang="ts">
import { onMounted, onUnmounted, ref, watch } from 'vue'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'

const song = useSongStore()
const player = usePlayerStore()
const canvas = ref<HTMLCanvasElement | null>(null)
let dragging = false
let wfCanvas: HTMLCanvasElement | null = null
let wfKey = ''
let drawRaf = 0

function waveformKey(len: number, w: number, h: number, dpr: number) {
  return `${len}:${w}:${h}:${dpr}`
}

function paintWaveform(data: { waveform: Float32Array }, w: number, h: number, dpr: number) {
  const key = waveformKey(data.waveform.length, w, h, dpr)
  if (wfCanvas && wfKey === key) return wfCanvas
  const off = wfCanvas ?? document.createElement('canvas')
  off.width = Math.max(1, Math.floor(w * dpr))
  off.height = Math.max(1, Math.floor(h * dpr))
  const ctx = off.getContext('2d')
  if (!ctx) return off
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, w, h)
  ctx.fillStyle = '#f6f3ff'
  ctx.fillRect(0, 0, w, h)
  const wf = data.waveform
  if (wf.length) {
    const step = Math.max(1, Math.floor(wf.length / Math.max(1, w * 2)))
    ctx.beginPath()
    for (let i = 0; i < wf.length; i += step) {
      const x = (i / wf.length) * w
      const amp = wf[i]! * (h / 2 - 2)
      if (i === 0) ctx.moveTo(x, h / 2 - amp)
      else ctx.lineTo(x, h / 2 - amp)
    }
    for (let i = wf.length - 1; i >= 0; i -= step) {
      const x = (i / wf.length) * w
      const amp = wf[i]! * (h / 2 - 2)
      ctx.lineTo(x, h / 2 + amp)
    }
    ctx.closePath()
    ctx.fillStyle = 'rgba(94, 78, 195, 0.49)'
    ctx.fill()
  }
  wfCanvas = off
  wfKey = key
  return off
}

function draw() {
  const el = canvas.value
  const data = song.song
  if (!el || !data) return
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const w = el.clientWidth
  const h = el.clientHeight
  if (w <= 0 || h <= 0) return
  const bw = Math.floor(w * dpr)
  const bh = Math.floor(h * dpr)
  if (el.width !== bw || el.height !== bh) {
    el.width = bw
    el.height = bh
  }
  const ctx = el.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.drawImage(paintWaveform(data, w, h, dpr), 0, 0, w, h)

  const dur = data.duration
  const x0 = (player.viewStart / dur) * w
  const x1 = (player.viewEnd / dur) * w
  ctx.fillStyle = 'rgba(101, 81, 216, 0.08)'
  ctx.fillRect(x0, 1, Math.max(8, x1 - x0), h - 2)
  ctx.strokeStyle = 'rgba(86, 69, 202, 0.82)'
  ctx.strokeRect(x0, 1, Math.max(8, x1 - x0), h - 2)

  const px = (player.currentTime / dur) * w
  ctx.strokeStyle = '#ad6617'
  ctx.beginPath()
  ctx.moveTo(px, 0)
  ctx.lineTo(px, h)
  ctx.stroke()
}

function scheduleDraw() {
  if (drawRaf) return
  drawRaf = requestAnimationFrame(() => {
    drawRaf = 0
    draw()
  })
}

function timeFromX(clientX: number) {
  const el = canvas.value!
  const rect = el.getBoundingClientRect()
  const dur = song.song?.duration ?? 1
  return ((clientX - rect.left) / rect.width) * dur
}

function onDown(e: MouseEvent) {
  dragging = true
  const t = timeFromX(e.clientX)
  const span = player.viewEnd - player.viewStart
  player.viewStart = t - span / 2
  player.clampView()
  player.seek(t)
}

function onMove(e: MouseEvent) {
  if (!dragging) return
  onDown(e)
}

function onUp() {
  dragging = false
}

onMounted(() => {
  draw()
  window.addEventListener('mouseup', onUp)
})
onUnmounted(() => {
  if (drawRaf) cancelAnimationFrame(drawRaf)
  window.removeEventListener('mouseup', onUp)
})
watch(
  () => [
    player.viewStart,
    player.viewEnd,
    player.currentTime,
    song.song?.waveform,
    song.song?.duration,
  ],
  scheduleDraw,
)
</script>

<template>
  <canvas ref="canvas" class="mini" @mousedown="onDown" @mousemove="onMove" />
</template>

<style scoped>
.mini {
  width: 100%;
  height: 56px;
  display: block;
  cursor: ew-resize;
  border-bottom: 1px solid var(--line);
}
</style>
