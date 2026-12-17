<script setup lang="ts">
import { computed, ref } from 'vue'
import type { StructureSegment, StructureTrack } from '@/api/client'
import { usePlayerStore } from '@/stores/player'
import { labels, lanes, type Lane, type StructureEditor } from '@/composables/structureEditor'

const props = defineProps<{ track: StructureTrack | null; editor: StructureEditor }>()
const emit = defineEmits<{
  detect: [audioOnly: boolean]
  save: [revision: string, rows: StructureSegment[]]
  apply: []
}>()
const player = usePlayerStore()
const {
  rows,
  active,
  selected,
  duration,
  dirty,
  revision,
  stale,
  reset,
  toView,
  cursor,
  end,
  move,
  markManual,
  disabled,
} = props.editor
const audioOnly = ref(false)

// 兼容已有工程中保存的实验代号。只在两种分析有分歧时列出各自的结果。
function describeCut(row: StructureSegment) {
  if (row.source === '手动') return '手动调整'
  if (row.source === '人声空档') return '根据人声停顿判断'
  if (row.labels) {
    const [audio, phrase] = row.labels
    if (audio !== phrase) return `音频判断为${labels[audio]}，乐句判断为${labels[phrase]}，请试听确认`
    if (row.confidence === '低') return '段落边界待试听确认'
    if (row.source.includes('重复乐句')) return '根据重复乐句判断'
    return '音频与乐句判断一致'
  }
  return '根据音频判断，请试听确认'
}
const time = (t: number) => t.toFixed(3)
const percent = (t: number) => (100 * t) / duration.value + '%'
const span = (i: number, k: Lane) => time(rows.value[i][k]) + ' – ' + time(end(i, k)) + ' s'

function detect() {
  if (props.track && !window.confirm('重新识别将替换当前结构和伴奏切点，继续吗？')) return
  active.value = 0
  emit('detect', audioOnly.value)
}
const drafts = ref<Partial<Record<Lane, string>>>({})
function changeTime(k: Lane, event: Event) {
  const input = event.target as HTMLInputElement
  if (drafts.value[k] === undefined) return
  delete drafts.value[k]
  move(k, input.valueAsNumber)
  input.value = time(selected.value[k])
}
const dragging = ref<{ lane: Lane; x: number; initial: number } | null>(null)
function begin(event: PointerEvent, i: number, k: Lane) {
  if (disabled.value || event.button !== 0) return
  active.value = i
  const handle = event.currentTarget as HTMLElement
  handle.setPointerCapture(event.pointerId)
  dragging.value = { lane: k, x: event.clientX, initial: rows.value[i][k] }
}
function drag(event: PointerEvent) {
  const d = dragging.value
  if (!d) return
  const width = (event.currentTarget as HTMLElement).parentElement!.clientWidth
  move(d.lane, d.initial + ((event.clientX - d.x) * duration.value) / width)
}
const splitAt = computed(() => {
  if (!selected.value) return null
  const lo = Math.max(selected.value.start, selected.value.editStart) + 0.55
  const hi = Math.min(end(active.value, 'start'), end(active.value, 'editStart')) - 0.55
  if (hi < lo) return null
  return cursor.value >= lo && cursor.value <= hi ? cursor.value : (lo + hi) / 2
})
function split() {
  if (splitAt.value === null) return
  const t = +time(splitAt.value)
  rows.value.splice(active.value + 1, 0, {
    ...selected.value,
    start: t,
    editStart: t,
    alignment: '手动',
    cue: null,
  })
  active.value++
  markManual()
}
function merge() {
  rows.value.splice(active.value + 1, 1)
  markManual()
}
function preview(k: Lane) {
  const t = toView.value(selected.value[k])
  player.playTimeRange(Math.max(0, t - 2), t + 3)
}
function apply() {
  const a = toView.value(selected.value.editStart)
  const b = toView.value(end(active.value, 'editStart'))
  player.pause()
  player.selectTimeRange(a, b)
  player.jumpTo(a, b)
  emit('apply')
}
</script>

<template>
  <div class="structure">
    <div class="line">
      <strong>歌曲结构</strong>
      <span v-if="track"
        >{{ track.mode === 'fusion' ? '音频与乐句' : '仅音频' }} · {{ rows.length }} 段</span
      >
      <span v-if="track" class="hint">原曲时间 · 橙点待确认 · 拖动分界线</span>
      <span v-else class="hint">从全曲识别段落，保留当前选区</span>
      <label class="mode" title="无可靠人声或歌词时可跳过乐句分析"
        ><input type="checkbox" v-model="audioOnly" :disabled="disabled || dirty" />仅音频</label
      >
      <button :disabled="disabled || dirty" @click="detect">
        {{ track ? '重新识别' : '识别结构' }}
      </button>
      <template v-if="dirty">
        <button :disabled="disabled" @click="reset">{{ stale ? '加载新版' : '撤销修改' }}</button>
        <button class="primary" :disabled="disabled || stale" @click="emit('save', revision, rows)">
          保存结构
        </button>
      </template>
    </div>
    <template v-if="selected">
      <div class="lane" v-for="(name, k) in lanes" :key="k">
        <span>{{ name }}</span>
        <div class="strip">
          <button
            v-for="(row, i) in rows"
            :key="i"
            :class="[row.label, { selected: active === i, low: row.confidence === '低' }]"
            :title="labels[row.label] + ' ' + span(i, k) + ' · ' + describeCut(row)"
            :aria-label="name + ' ' + (i + 1) + ' ' + labels[row.label]"
            :style="{ left: percent(row[k]), width: percent(end(i, k) - row[k]) }"
            @click="active = i"
          >
            {{ labels[row.label] }}
          </button>
          <i
            v-for="i in rows.length - 1"
            :key="'h' + i"
            class="handle"
            :style="{ left: percent(rows[i][k]) }"
            @pointerdown="begin($event, i, k)"
            @pointermove="drag"
            @lostpointercapture="dragging = null"
          />
          <i class="cursor" :style="{ left: percent(cursor) }" />
        </div>
      </div>
      <div class="line">
        <select
          v-model="selected.label"
          aria-label="段落类型"
          :disabled="disabled"
          @change="markManual"
        >
          <option v-for="(name, id) in labels" :key="id" :value="id">{{ name }}</option>
        </select>
        <label v-for="(name, k) in lanes" :key="k">
          <button :aria-label="'试听' + name + '边界'" :disabled="disabled" @click="preview(k)">
            ▶ {{ name }}
          </button>
          <input
            type="number"
            :aria-label="name + '起点'"
            :value="drafts[k] ?? time(selected[k])"
            @input="drafts[k] = ($event.target as HTMLInputElement).value"
            @blur="changeTime(k, $event)"
            @keydown.enter="($event.target as HTMLInputElement).blur()"
            step="0.001"
            :disabled="!active || disabled"
            @change="changeTime(k, $event)"
          />
        </label>
        <button
          :disabled="disabled || splitAt === null"
          :title="'在播放头或段中点 ' + (splitAt?.toFixed(2) ?? '—') + ' 秒拆分'"
          @click="split"
        >
          拆分
        </button>
        <button :disabled="disabled || active >= rows.length - 1" @click="merge">合并后段</button>
        <button
          class="primary"
          :disabled="disabled || end(active, 'editStart') - selected.editStart <= 0.5"
          @click="apply"
        >
          用于伴奏
        </button>
      </div>
      <div class="detail">
        <b v-if="stale">轨道已更新，请加载新版。</b>
        伴奏 {{ span(active, 'editStart') }} · {{ selected.alignment === '模型' ? '音频切点' : selected.alignment }}
        <span v-if="selected.cue != null && selected.cue !== selected.editStart">
          · 建议切点 {{ time(selected.cue) }} s</span
        >
        · {{ describeCut(selected) }} {{ dirty ? ' · 未保存' : '' }}
      </div>
    </template>
  </div>
</template>

<style scoped>
.structure {
  font-size: 11px;
  color: #433979;
  display: grid;
  gap: 4px;
  min-width: 0;
}
.line,
label {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}
.mode {
  margin-left: auto;
}
.hint,
.detail {
  color: #6a6581;
  font-size: 10px;
}
.detail {
  font-variant-numeric: tabular-nums;
}
.detail b {
  color: #af471b;
}
button,
select,
input[type='number'] {
  font: inherit;
  color: inherit;
  background: white;
  border: 1px solid #d7d3eb;
  border-radius: 5px;
  padding: 3px 6px;
}
button:not(:disabled),
select {
  cursor: pointer;
}
button:disabled {
  opacity: 0.5;
}
button.primary {
  background: #5246c6;
  border-color: #5246c6;
  color: white;
}
input[type='number'] {
  width: 72px;
  font-variant-numeric: tabular-nums;
}
.lane {
  display: grid;
  grid-template-columns: 32px minmax(0, 1fr);
  align-items: center;
}
.strip {
  position: relative;
  height: 23px;
  overflow: hidden;
}
.strip button {
  position: absolute;
  height: 100%;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  border-color: #fff;
  color: #243e54;
  background: #e1e5ec;
  padding: 0 3px;
}
.strip .verse {
  background: #c9ebe9;
}
.strip .chorus {
  background: #dcd4fc;
}
.strip .inst,
.strip .solo {
  background: #cfeac7;
}
.strip .intro,
.strip .outro {
  background: #fae3c1;
}
.strip .bridge,
.strip .prechorus {
  background: #fad9d8;
}
.strip .low {
  background-image: radial-gradient(circle at 7px 6px, #d56416 3px, transparent 3.5px);
}
.strip button.selected,
.strip button:hover {
  outline: 2px solid #5144ba;
  outline-offset: -2px;
}
.handle,
.cursor {
  position: absolute;
  inset-block: 0;
  width: 10px;
  transform: translateX(-50%);
  cursor: ew-resize;
  touch-action: none;
}
.handle:hover {
  background: #5348b344;
}
.cursor {
  width: 2px;
  background: #ce4a35;
  pointer-events: none;
}
</style>
