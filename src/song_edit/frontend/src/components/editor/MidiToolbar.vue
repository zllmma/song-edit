<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { MidiBlendMode, MidiInstrument, MidiPattern, RenderMidiRequest } from '@/api/client'

const props = defineProps<{
  stemId: string
  stemLabel: string
  stemKind: string
  noteCount: number
  editMode: boolean
  dirty: boolean
  canUndo: boolean
  previewPlaying: boolean
  previewLoading?: boolean
  busy: boolean
  disabled?: boolean
  selection: { start: number; end: number } | null
  hasProfileChords?: boolean
}>()

const emit = defineEmits<{
  'update:editMode': [v: boolean]
  'update:instrument': [v: MidiInstrument]
  undo: []
  reset: []
  preview: [payload: { instrument: MidiInstrument; reverb: number }]
  'stop-preview': []
  render: [payload: RenderMidiRequest]
  'generate-pattern': [payload: RenderMidiRequest]
  stop: []
}>()

const instrumentOptions: Array<{ id: MidiInstrument; label: string }> = [
  { id: 'piano', label: '原声钢琴' },
  { id: 'epiano', label: '电钢琴' },
  { id: 'strings', label: '弦乐铺底' },
  { id: 'bass', label: '电贝斯' },
  { id: 'guitar', label: '木吉他' },
  { id: 'eguitar_clean', label: '清音电吉他' },
  { id: 'eguitar_dist', label: '失真电吉他' },
  { id: 'drums', label: '鼓组' },
]

const patternOptions: Array<{ id: MidiPattern; label: string; inst: MidiInstrument }> = [
  { id: 'strings_pad', label: '弦乐长音铺底', inst: 'strings' },
  { id: 'piano_chords', label: '钢琴柱式和弦', inst: 'piano' },
  { id: 'piano_arp', label: '钢琴分解琶音', inst: 'piano' },
  { id: 'bass_root', label: '贝斯根音律动', inst: 'bass' },
  { id: 'guitar_strum', label: '木吉他扫弦', inst: 'guitar' },
  { id: 'eguitar_arp', label: '清音电吉他分解', inst: 'eguitar_clean' },
  { id: 'eguitar_power', label: '失真电吉他强力和弦', inst: 'eguitar_dist' },
  { id: 'drums_pop', label: '流行鼓组', inst: 'drums' },
]

const blendOptions: Array<{ id: MidiBlendMode; label: string }> = [
  { id: 'layer', label: '叠加新轨' },
  { id: 'replace_region', label: '局部替换' },
  { id: 'replace_stem', label: '整轨替换' },
]

function inferInstrument(kind: string): MidiInstrument {
  const k = kind.toLowerCase()
  if (k === 'drums' || k === 'percussion') return 'drums'
  if (k === 'bass') return 'bass'
  if (k === 'guitar') return 'guitar'
  if (k === 'strings') return 'strings'
  if (k === 'keys') return 'epiano'
  return 'piano'
}

const instrument = ref<MidiInstrument>(inferInstrument(props.stemKind))
const blendMode = ref<MidiBlendMode>('layer')
const gainDb = ref(-2.0)
const reverb = ref(0.22)
const pattern = ref<MidiPattern>('strings_pad')

watch(
  () => [props.stemId, props.stemKind] as const,
  ([_id, kind]) => {
    const inst = inferInstrument(kind)
    instrument.value = inst
    emit('update:instrument', inst)
    blendMode.value = kind.toLowerCase() === 'other' || kind.toLowerCase() === 'accompaniment' ? 'layer' : 'replace_stem'
  },
  { immediate: true },
)

watch(instrument, (inst) => {
  emit('update:instrument', inst)
})

const canUseReplaceRegion = computed(() => Boolean(props.selection && props.selection.end > props.selection.start + 0.05))
watch(canUseReplaceRegion, (ok) => {
  if (!ok && blendMode.value === 'replace_region') blendMode.value = 'layer'
})

function onClickRender() {
  emit('render', {
    instrument: instrument.value,
    stem_id: props.stemId,
    blend_mode: blendMode.value,
    gain_db: gainDb.value,
    reverb: reverb.value,
    start: props.selection?.start,
    end: props.selection?.end,
  })
}

function onClickPattern() {
  const patMeta = patternOptions.find((p) => p.id === pattern.value)
  emit('generate-pattern', {
    instrument: patMeta?.inst ?? instrument.value,
    pattern: pattern.value,
    blend_mode: 'layer',
    gain_db: gainDb.value,
    reverb: reverb.value,
    start: props.selection?.start,
    end: props.selection?.end,
  })
}
</script>

<template>
  <div class="midi-bar" role="region" aria-label="伴奏 MIDI 编辑工具栏">
    <div class="midi-row">
      <div class="mode-switch" role="group" aria-label="卷帘模式">
        <button
          type="button"
          :class="{ active: !editMode }"
          :disabled="busy"
          @click="emit('update:editMode', false)"
        >浏览选区</button>
        <button
          type="button"
          :class="{ active: editMode }"
          :disabled="busy"
          @click="emit('update:editMode', true)"
        >✎ 编辑音符</button>
      </div>

      <label class="field">
        <span>音色</span>
        <select v-model="instrument" :disabled="busy || disabled">
          <option v-for="opt in instrumentOptions" :key="opt.id" :value="opt.id">{{ opt.label }}</option>
        </select>
      </label>

      <label class="field">
        <span>融合</span>
        <select v-model="blendMode" :disabled="busy || disabled">
          <option
            v-for="opt in blendOptions"
            :key="opt.id"
            :value="opt.id"
            :disabled="opt.id === 'replace_region' && !canUseReplaceRegion"
          >{{ opt.label }}</option>
        </select>
      </label>

      <label class="slider-field">
        <span>音量 {{ gainDb > 0 ? `+${gainDb.toFixed(1)}` : gainDb.toFixed(1) }}dB</span>
        <input v-model.number="gainDb" type="range" min="-18" max="9" step="0.5" :disabled="busy || disabled" />
      </label>

      <label class="slider-field">
        <span>混响 {{ Math.round(reverb * 100) }}%</span>
        <input v-model.number="reverb" type="range" min="0" max="0.8" step="0.05" :disabled="busy || disabled" />
      </label>

      <div class="spacer"></div>

      <button
        type="button"
        class="ghost-btn"
        :disabled="!noteCount && !previewPlaying && !previewLoading"
        @click="(previewPlaying || previewLoading) ? emit('stop-preview') : emit('preview', { instrument, reverb })"
      >{{ previewLoading ? '■ 合成预听中…' : (previewPlaying ? '■ 停止试听' : '▶ 预听 MIDI') }}</button>

      <button v-if="canUndo" type="button" class="ghost-btn" :disabled="busy" @click="emit('undo')">↺ 撤销音符</button>
      <button v-if="dirty" type="button" class="ghost-btn" :disabled="busy" @click="emit('reset')">重置草稿</button>

      <button v-if="busy" type="button" class="stop-btn" @click="emit('stop')">■ 停止渲染</button>
      <button
        v-else
        type="button"
        class="primary-btn"
        :disabled="disabled || !noteCount"
        @click="onClickRender"
      >渲染应用 ({{ noteCount }})</button>
    </div>

    <div class="midi-row secondary">
      <span class="hint">
        <template v-if="editMode">拖动移音高/时间 · 拖右缘改长短 · 双击空白加音 · 右键/Delete 删音</template>
        <template v-else>切换到「✎ 编辑音符」可直接精修「{{ stemLabel }}」音符</template>
      </span>
      <div class="pattern-box">
        <span class="pat-title">和弦自动加轨：</span>
        <select v-model="pattern" :disabled="busy || disabled">
          <option v-for="p in patternOptions" :key="p.id" :value="p.id">{{ p.label }}</option>
        </select>
        <button type="button" class="pat-btn" :disabled="busy || disabled" @click="onClickPattern">
          {{ selection ? '选区加一轨' : '全曲加一轨' }}
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.midi-bar {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 6px 12px;
  border-bottom: 1px solid var(--line);
  background: linear-gradient(180deg, #faf8ff, #f3efff);
  font-size: 11px;
  color: var(--text);
}
.midi-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 10px;
}
.midi-row.secondary {
  justify-content: space-between;
  color: var(--text-dim);
}
.mode-switch {
  display: inline-flex;
  border: 1px solid #cfc4f3;
  border-radius: 6px;
  overflow: hidden;
  background: #fff;
}
.mode-switch button {
  padding: 3px 9px;
  min-height: 24px;
  border: 0;
  border-radius: 0;
  background: transparent;
  color: #504691;
  font-size: 11px;
  font-weight: 620;
}
.mode-switch button + button {
  border-left: 1px solid #e1d9fa;
}
.mode-switch button.active {
  background: #5144cc;
  color: #fff;
}
.field, .slider-field {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: #4f467c;
  white-space: nowrap;
}
.field select, .pattern-box select {
  height: 24px;
  padding: 0 6px;
  border: 1px solid #cfc4f3;
  border-radius: 5px;
  background: #fff;
  color: var(--text);
  font-size: 11px;
}
.slider-field input[type='range'] {
  width: 68px;
  accent-color: #5144cc;
}
.spacer {
  flex: 1;
}
.ghost-btn, .pat-btn {
  padding: 3px 9px;
  min-height: 24px;
  border: 1px solid #d1c6f5;
  border-radius: 6px;
  background: #fff;
  color: #4737ad;
  font-size: 11px;
  font-weight: 600;
}
.ghost-btn:hover:not(:disabled), .pat-btn:hover:not(:disabled) {
  background: #eee9ff;
}
.primary-btn {
  padding: 3px 11px;
  min-height: 24px;
  border: 0;
  border-radius: 6px;
  background: #5144cc;
  color: #fff;
  font-size: 11px;
  font-weight: 650;
}
.primary-btn:hover:not(:disabled) {
  background: #4332b8;
}
.stop-btn {
  padding: 3px 11px;
  min-height: 24px;
  border: 0;
  border-radius: 6px;
  background: #e11d48;
  color: #fff;
  font-size: 11px;
  font-weight: 650;
}
button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.hint {
  font-size: 11px;
  color: #635c89;
}
.pattern-box {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.pat-title {
  color: #4e467c;
  font-weight: 600;
}
</style>
