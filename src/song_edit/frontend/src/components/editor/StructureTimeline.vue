<script setup lang="ts">
import { computed, ref } from 'vue'
import { labels, type StructureEditor } from '@/composables/structureEditor'
import { usePlayerStore } from '@/stores/player'
import { useSongStore } from '@/stores/song'

const props = defineProps<{ editor: StructureEditor }>()
const emit = defineEmits<{ edit: []; detect: [] }>()
const { rows, active, dirty, disabled, end, move, toView, toOriginal } = props.editor
const player = usePlayerStore()
const song = useSongStore()
const strip = ref<HTMLElement | null>(null)
const x = (t: number) => (t - player.viewStart) * player.pxPerSec
const clock = (t: number) => {
  const sec = Math.round(t)
  return Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0')
}
const sections = computed(() => {
  const counts: Record<string, number> = {}
  const totals: Record<string, number> = {}
  for (const row of rows.value) totals[row.label] = (totals[row.label] ?? 0) + 1
  return rows.value.map((row, i) => {
    const name = labels[row.label] ?? row.label
    counts[name] = (counts[name] ?? 0) + 1
    const start = i === 0 ? 0 : toView.value(row.start)
    const stop = toView.value(end(i, 'start'))
    const left = Math.max(0, x(start))
    const right = Math.min(player.viewWidthPx, x(stop))
    return {
      i,
      start,
      stop,
      name: totals[row.label] > 1 ? name + ' ' + counts[name] : name,
      label: row.label,
      low: row.confidence === '低',
      left,
      width: right - left,
      edge: x(start),
      range: clock(start) + ' – ' + clock(stop),
    }
  })
})
const visible = computed(() => sections.value.filter((s) => s.width > 0))
const playhead = computed(() => x(player.currentTime))
function select(a: number, b: number, seek: boolean) {
  const first = sections.value[Math.min(a, b)],
    last = sections.value[Math.max(a, b)]
  if (!first || !last) return
  active.value = b
  player.selectedIssueId = null
  player.selectTimeRange(first.start, last.stop)
  if (seek) {
    player.seek(first.start)
    if (first.start < player.viewStart) player.pan(first.start - player.viewStart)
  }
}
function selected(start: number, stop: number) {
  const range = player.timelineSelection
  return range && start < range.end - 0.001 && stop > range.start + 0.001
}

type Drag = {
  id: number
  x: number
  index: number
  mode: 'edge' | 'range' | 'pan'
  initial: number
  moved: boolean
}
let drag: Drag | null = null
let anchor: number | null = null
function down(e: PointerEvent, i: number, edge = false) {
  if (!e.isPrimary || (e.button !== 0 && e.button !== 1) || !strip.value) return
  const pan = e.button === 1 || player.pointerMode === 'pan'
  const mode = pan ? 'pan' : edge ? 'edge' : 'range'
  if (mode === 'edge' && disabled.value) return
  e.preventDefault()
  strip.value.setPointerCapture(e.pointerId)
  strip.value.focus({ preventScroll: true })
  if (mode === 'range' && (!e.shiftKey || anchor === null || !rows.value[anchor])) anchor = i
  drag = {
    id: e.pointerId,
    x: e.clientX,
    index: i,
    mode,
    initial: mode === 'pan' ? player.viewStart : sections.value[i].start,
    moved: false,
  }
}
function update(e: PointerEvent) {
  if (!drag || e.pointerId !== drag.id || !strip.value) return
  const dx = e.clientX - drag.x
  if (!drag.moved && Math.abs(dx) < 4) return
  drag.moved = true
  const delta = dx / player.pxPerSec
  if (drag.mode === 'pan') player.pan(drag.initial - delta - player.viewStart)
  else if (drag.mode === 'edge') {
    active.value = drag.index
    move('start', toOriginal.value(drag.initial + delta))
  } else {
    const t =
      player.viewStart + (e.clientX - strip.value.getBoundingClientRect().left) / player.pxPerSec
    const i = sections.value.findIndex((s) => s.stop > t)
    select(anchor ?? drag.index, i < 0 ? sections.value.length - 1 : i, false)
  }
}
function finish(e: PointerEvent) {
  if (!drag || drag.id !== e.pointerId) return
  const { index, mode, moved } = drag
  drag = null
  if (mode === 'edge' && moved) emit('edit')
  if (mode === 'range' && !moved) select(anchor ?? index, index, true)
}
function wheel(e: WheelEvent) {
  if (!strip.value || drag) return
  if (Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.shiftKey) {
    player.pan((e.deltaX || e.deltaY) / player.pxPerSec)
    return
  }
  const t =
    player.viewStart + (e.clientX - strip.value.getBoundingClientRect().left) / player.pxPerSec
  const scale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? player.viewWidthPx : 1
  player.zoomAt(Math.exp(-Math.max(-180, Math.min(180, e.deltaY * scale)) * 0.0016), t)
}
const overview = computed(
  () => player.viewEnd - player.viewStart >= (song.song?.duration ?? 0) - 0.01,
)
function toggleZoom() {
  if (overview.value) {
    const t = player.currentTime
    player.zoomAt(90 / player.pxPerSec, t)
  } else player.zoomAt(0, 0)
}
</script>

<template>
  <div class="structure-timeline" aria-label="歌曲结构时间轴">
    <button
      type="button"
      class="gutter"
      :disabled="!rows.length"
      :title="overview ? '放大到播放位置' : '查看全曲结构'"
      @click="toggleZoom"
    >
      结构{{ dirty ? '*' : '' }}
    </button>
    <button
      v-if="!rows.length"
      type="button"
      class="empty"
      :disabled="disabled"
      @click="emit('detect')"
    >
      ＋ 识别歌曲结构
    </button>
    <div
      v-else
      ref="strip"
      class="strip"
      tabindex="-1"
      @wheel.prevent="wheel"
      @pointermove="update"
      @pointerup="finish"
      @lostpointercapture="drag = null"
      @dblclick="emit('edit')"
      @keydown.esc="player.clearTimeRange()"
    >
      <button
        v-for="s in visible"
        :key="s.i"
        type="button"
        class="section"
        :class="[
          s.label,
          {
            hit: selected(s.start, s.stop),
            low: s.low,
            playing: player.currentTime >= s.start && player.currentTime < s.stop,
          },
        ]"
        :style="{ left: s.left + 'px', width: s.width + 'px' }"
        :aria-label="s.name + ' ' + s.range"
        :title="
          s.name + ' · ' + s.range + (s.low ? ' · 待确认' : '') + ' · 单击选段，拖动连选，双击编辑'
        "
        @pointerdown="down($event, s.i)"
        @click="!$event.detail && select(s.i, s.i, true)"
      >
        <span v-if="s.width > 26">{{ s.width > 61 ? s.name : labels[s.label] }}</span>
        <small v-if="s.width > 170">{{ s.range }}</small>
      </button>
      <template v-for="s in visible" :key="'edge' + s.i">
        <i
          v-if="s.i && s.edge >= 0 && !disabled"
          class="edge"
          :style="{ left: s.edge + 'px' }"
          title="拖动调整结构边界，伴奏切点保持不变"
          @pointerdown="down($event, s.i, true)"
        />
      </template>
      <i class="playhead" :style="{ left: playhead + 'px' }" />
    </div>
  </div>
</template>

<style scoped>
.structure-timeline {
  display: grid;
  grid-template-columns: var(--timeline-gutter) minmax(0, 1fr);
  height: 30px;
  flex: none;
  border-top: 1px solid var(--line);
  background: #f8f8fe;
  user-select: none;
}
button {
  cursor: pointer;
  color: inherit;
  border: none;
  background: transparent;
  padding: 0;
}
.gutter {
  border-right: 1px solid var(--line);
  font-size: 10px;
  color: #5144a4;
}
.gutter:hover,
.empty:hover {
  background: #edeaff;
}
.empty {
  font-size: 11px;
  text-align: left;
  padding-left: 10px;
  color: #5144a4;
}
.strip {
  position: relative;
  overflow: hidden;
  touch-action: none;
  outline: none;
}
.section {
  position: absolute;
  inset-block: 3px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  white-space: nowrap;
  overflow: hidden;
  border-radius: 5px;
  background: #e1e5ec;
  color: #263d55;
  font-size: 11px;
  font-weight: 600;
  border-inline: 1px solid white;
}
.section small {
  font-size: 10px;
  font-weight: 400;
  opacity: 0.78;
  font-variant-numeric: tabular-nums;
}
.verse {
  background: #c9ebe9;
}
.chorus {
  background: #dcd4fc;
}
.inst,
.solo {
  background: #cfeac7;
}
.intro,
.outro {
  background: #fae3c1;
}
.bridge,
.prechorus {
  background: #fad9d8;
}
.low {
  background-image: radial-gradient(circle at 7px 6px, #d56416 3px, transparent 3.5px);
}
.section.playing {
  box-shadow: inset 0 -2px #94723699;
}
.section.hit,
.section:focus-visible,
.section:hover {
  outline: 2px solid #6556ce;
  outline-offset: -2px;
}
.edge,
.playhead {
  position: absolute;
  inset-block: 2px;
  transform: translateX(-50%);
  width: 9px;
  cursor: ew-resize;
}
.edge:after {
  content: '';
  position: absolute;
  inset: 6px 3px;
  border-inline: 1px solid #6c6886;
}
.edge:hover {
  background: #6654d42b;
}
.playhead {
  width: 1px;
  background: #a46419;
  pointer-events: none;
  inset-block: 0;
}
</style>
