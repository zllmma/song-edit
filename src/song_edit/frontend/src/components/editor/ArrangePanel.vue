<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import StructureLane from './StructureLane.vue'
import type { StructureEditor } from '@/composables/structureEditor'
import type {
  StructureSegment,
  ArrangeGenerateRequest,
  ArrangeRestyleRequest,
  ArrangeState,
  ChordSegment,
} from '@/api/client'

const props = defineProps<{
  state: ArrangeState | null
  editor: StructureEditor
  loading: boolean
  busy: boolean
  disabled?: boolean
  selection: { start: number; end: number } | null
  duration: number
  rhythmStale?: boolean
  rhythmStaleMessage?: string
}>()

const emit = defineEmits<{
  'detect-beats': []
  'detect-structure': [audioOnly: boolean]
  'save-structure': [revision: string, rows: StructureSegment[]]
  'reanalyze-issues': []
  harmonize: [payload: { chord_style: string; chords_per_bar: number }]
  'save-chords': [segments: ChordSegment[]]
  generate: [payload: ArrangeGenerateRequest]
  restyle: [payload: ArrangeRestyleRequest]
  seek: [time: number]
  stop: []
  close: []
}>()

type EngineTab = 'sag' | 'sa3'
const activeTab = ref<EngineTab>('sag')
const { showStructure, dirty: structureDirty } = props.editor
const guide = ref(false)
watch(
  () => props.state?.structure?.revision,
  () => {
    const track = props.state?.structure
    guide.value = Boolean(track && (track.mode === 'fusion' || track.manual))
  },
  { immediate: true },
)

// Chord lane editing state
const localSegments = ref<ChordSegment[]>([])
const chordsDirty = ref(false)
const editingIdx = ref<number | null>(null)
const editingInput = ref('')
const chordStyle = ref('POP_STANDARD')

// MIDI-SAG generation controls
const sagPreset = ref('pop_ballad')
const sagCustomPrompt = ref('')
const sagUsePrefix = ref(true)
const sagSnapBars = ref(true)
const sagSeed = ref(42)

// Stable Audio 3 restyle controls
const sa3Model = ref<'medium' | 'small-music'>('medium')
const sa3Preset = ref('cinematic_strings')
const sa3CustomPrompt = ref('')
const sa3Noise = ref(0.45)
const sa3SnapBars = ref(true)
const sa3Seed = ref(42)

function choosePreset(id: string) {
  if (activeTab.value === 'sag') {
    sagPreset.value = id
    sagCustomPrompt.value = ''
  } else {
    sa3Preset.value = id
    sa3CustomPrompt.value = ''
  }
}

function useEditRange() {
  // The selected range already contains the reviewed cuts.
  showStructure.value = false
  sagSnapBars.value = false
  sa3SnapBars.value = false
}

const QUICK_CHORDS = [
  'C',
  'Cm',
  'C#',
  'C#m',
  'D',
  'Dm',
  'D#m',
  'Eb',
  'E',
  'Em',
  'F',
  'Fm',
  'F#',
  'F#m',
  'G',
  'Gm',
  'G#',
  'G#m',
  'Ab',
  'A',
  'Am',
  'A#m',
  'Bb',
  'Bm',
  'C#maj7',
  'D#m7',
  'G#7',
  'A#m7',
  'F#maj7',
  'N',
]

watch(
  () => props.state?.chords?.segments,
  (segs) => {
    if (!segs || chordsDirty.value) return
    localSegments.value = segs.map((s) => ({ ...s }))
    chordsDirty.value = false
    editingIdx.value = null
  },
  { immediate: true, deep: true },
)

const stylePresets = computed(() => props.state?.stylePresets ?? [])
const chordStylePresets = computed(() => props.state?.chordStylePresets ?? [])
const hasAccomp = computed(() => Boolean(props.state?.hasAccompaniment))
const beatSummary = computed(() => {
  const bg = props.state?.beatGrid
  if (!bg) return '尚未检测拍点'
  return `${bg.bpm.toFixed(1)} BPM · ${bg.downbeats?.length ?? 0} 小节强拍`
})

const scopeLabel = computed(() => {
  if (!props.selection) return `整曲（0.0 – ${props.duration.toFixed(1)}s，长曲自动分段）`
  const len = props.selection.end - props.selection.start
  return `当前选区 ${props.selection.start.toFixed(1)} – ${props.selection.end.toFixed(1)}s（${len.toFixed(1)}s）`
})

const sa3Risky = computed(() => sa3Noise.value > 0.55)

function formatSec(sec: number): string {
  const m = Math.floor(sec / 60)
  const s = (sec % 60).toFixed(1).padStart(4, '0')
  return `${m}:${s}`
}

function isInSelection(seg: ChordSegment): boolean {
  if (!props.selection) return false
  return seg.end > props.selection.start + 0.05 && seg.start < props.selection.end - 0.05
}

function openChordEditor(idx: number) {
  const seg = localSegments.value[idx]
  if (!seg) return
  editingIdx.value = idx
  editingInput.value = seg.display || seg.chord
}

function commitChordEdit(val?: string) {
  if (editingIdx.value === null) return
  const next = (val ?? editingInput.value).trim()
  if (next && localSegments.value[editingIdx.value]) {
    const seg = localSegments.value[editingIdx.value]
    if (seg.chord !== next && seg.display !== next) {
      seg.chord = next
      seg.display = next
      chordsDirty.value = true
    }
  }
  editingIdx.value = null
}

function saveChordsNow() {
  if (editingIdx.value !== null) commitChordEdit()
  emit(
    'save-chords',
    localSegments.value.map((s) => ({ ...s })),
  )
  chordsDirty.value = false
}

function onGenerateSag() {
  if (chordsDirty.value) saveChordsNow()
  const prompt = sagCustomPrompt.value.trim() || sagPreset.value
  emit('generate', {
    prompt,
    start: props.selection ? props.selection.start : null,
    end: props.selection ? props.selection.end : null,
    use_prefix_context: sagUsePrefix.value,
    structure_revision:
      guide.value && !structureDirty.value ? props.state?.structure?.revision : undefined,
    snap_to_bars: sagSnapBars.value,
    steps: 50,
    seed: Number(sagSeed.value) || 42,
  })
}

function onRestyleSa3() {
  const prompt = sa3CustomPrompt.value.trim() || sa3Preset.value
  emit('restyle', {
    prompt,
    model: sa3Model.value,
    noise_level: Number(sa3Noise.value),
    start: props.selection ? props.selection.start : null,
    end: props.selection ? props.selection.end : null,
    snap_to_bars: sa3SnapBars.value,
    seed: Number(sa3Seed.value) || 42,
  })
}
</script>

<template>
  <section class="arrange-panel" aria-label="端到端伴奏编辑面板">
    <!-- 顶部状态条：拍点 + 和弦自动重配 + 关闭 -->
    <div class="arr-header">
      <div class="arr-title-group">
        <button class="arr-tab" :class="{ active: showStructure }" @click="showStructure = true">
          结构与切点{{ structureDirty ? ' *' : '' }}
        </button>
        <button class="arr-tab" :class="{ active: !showStructure }" @click="showStructure = false">
          和弦与生成
        </button>
        <span class="arr-meta">{{ beatSummary }}</span>
        <button
          type="button"
          class="arr-mini-btn"
          :disabled="disabled || busy || structureDirty"
          title="重新识别拍点和小节强拍"
          @click="emit('detect-beats')"
        >
          ↻ 重算拍点
        </button>
      </div>
      <div class="arr-harm-group">
        <button v-if="busy && showStructure" class="arr-stop" @click="emit('stop')">停止</button>
        <template v-if="!showStructure">
          <select
            v-model="chordStyle"
            class="arr-select"
            :disabled="disabled || busy"
            aria-label="和声风格"
          >
            <option v-for="cs in chordStylePresets" :key="cs.id" :value="cs.id">
              {{ cs.label }}
            </option>
          </select>
          <button
            type="button"
            class="arr-mini-btn"
            :disabled="disabled || busy"
            title="根据人声旋律重新编配全曲和弦"
            @click="emit('harmonize', { chord_style: chordStyle, chords_per_bar: 1 })"
          >
            ✦ 自动配和弦
          </button>
          <button
            v-if="chordsDirty"
            type="button"
            class="arr-save-btn"
            :disabled="disabled || busy"
            @click="saveChordsNow"
          >
            保存和弦
          </button>
        </template>
        <button type="button" class="arr-close" title="收起伴奏面板" @click="emit('close')">
          ×
        </button>
      </div>
    </div>

    <!-- 重算拍点后节奏标注过期提示（需用户手动触发重新检测） -->
    <div v-if="rhythmStale" class="arr-stale-bar" role="status">
      <span class="arr-stale-text">
        ⚠ {{ rhythmStaleMessage || '拍点已更新，现有节奏/抢拖拍提示可能已过期（未自动重跑）。' }}
      </span>
      <button
        type="button"
        class="arr-reanalyze-btn"
        :disabled="disabled || busy"
        title="按最新拍点网格重新检测音高、节奏与抢拖拍标注"
        @click="emit('reanalyze-issues')"
      >
        ↻ 重新检测
      </button>
    </div>

    <StructureLane
      v-show="showStructure"
      :editor="editor"
      :track="state?.structure ?? null"
      @detect="(audioOnly) => emit('detect-structure', audioOnly)"
      @save="(revision, rows) => emit('save-structure', revision, rows)"
      @apply="useEditRange"
    />

    <template v-if="!showStructure">
      <!-- 可编辑和弦轨（Chord Lane） -->
      <div class="chord-lane-wrap">
        <div class="chord-lane-label">
          <span>和弦轨</span>
          <small v-if="state?.chords?.key"
            >({{ state.chords.key }} {{ state.chords.mode === 'minor' ? '小调' : '大调' }}) ·
            点击小节可改和弦</small
          >
        </div>
        <div v-if="loading && !localSegments.length" class="chord-empty">加载拍点与和弦轨…</div>
        <div v-else-if="!localSegments.length" class="chord-empty">
          暂无和弦数据，请点击「重算拍点」或「自动配和弦」
        </div>
        <div v-else class="chord-strip" role="list" aria-label="逐小节和弦列表">
          <div
            v-for="(seg, idx) in localSegments"
            :key="`${idx}_${seg.start}`"
            class="chord-chip"
            :class="{ selected: isInSelection(seg), editing: editingIdx === idx }"
            role="listitem"
          >
            <div class="chord-chip-top">
              <span class="chord-bar">#{{ seg.bar }}</span>
              <button
                type="button"
                class="chord-jump"
                :title="`跳至 ${formatSec(seg.start)}`"
                @click.stop="emit('seek', seg.start)"
              >
                {{ formatSec(seg.start) }}
              </button>
            </div>
            <input
              v-if="editingIdx === idx"
              v-model="editingInput"
              class="chord-input"
              autofocus
              @keydown.enter.prevent="commitChordEdit()"
              @keydown.esc.prevent="editingIdx = null"
              @blur="commitChordEdit()"
            />
            <button
              v-else
              type="button"
              class="chord-name"
              title="点击修改该小节和弦"
              @click="openChordEditor(idx)"
            >
              {{ seg.display || seg.chord }}
            </button>
          </div>
        </div>
        <div v-if="editingIdx !== null" class="quick-chords">
          <span>常用和弦：</span>
          <button
            v-for="qc in QUICK_CHORDS"
            :key="qc"
            type="button"
            class="qc-btn"
            @mousedown.prevent="commitChordEdit(qc)"
          >
            {{ qc }}
          </button>
        </div>
      </div>

      <!-- 引擎切换 Tabs -->
      <div class="arr-tabs">
        <button
          type="button"
          class="arr-tab"
          :class="{ active: activeTab === 'sag' }"
          @click="activeTab = 'sag'"
        >
          智能重编 / 改和弦
        </button>
        <button
          type="button"
          class="arr-tab"
          :class="{ active: activeTab === 'sa3' }"
          title="润色已有伴奏，清唱会先自动配器"
          @click="activeTab = 'sa3'"
        >
          伴奏风格润色
        </button>
        <span class="arr-scope">{{ scopeLabel }}</span>
      </div>

      <!-- Tab 1: MIDI-SAG 智能重编 -->
      <div v-if="activeTab === 'sag'" class="arr-body">
        <div class="preset-row">
          <button
            v-for="p in stylePresets"
            :key="p.id"
            type="button"
            class="preset-chip"
            :class="{ active: !sagCustomPrompt.trim() && sagPreset === p.id }"
            :title="p.desc"
            @click="choosePreset(p.id)"
          >
            <strong>{{ p.label }}</strong>
            <span>{{ p.desc }}</span>
          </button>
        </div>
        <div class="arr-controls">
          <input
            v-model="sagCustomPrompt"
            class="arr-prompt"
            placeholder="可选：自定义伴奏风格描述（英文效果更佳，留空则使用上方选中预设）"
            :disabled="disabled || busy"
          />
          <label class="arr-check">
            <input v-model="sagSnapBars" type="checkbox" :disabled="!selection" />
            吸附强拍小节
          </label>
          <label
            v-if="state?.structure"
            class="arr-check"
            title="根据已保存的段落标签编曲，长曲续写时优先使用伴奏切点"
          >
            <input
              type="checkbox"
              :checked="guide && !structureDirty"
              :disabled="structureDirty"
              @change="guide = !guide"
            />
            {{ structureDirty ? '请先保存结构' : '按结构编曲' }}
          </label>
          <label class="arr-check" :class="{ muted: !selection || !hasAccomp }">
            <input v-model="sagUsePrefix" type="checkbox" :disabled="!selection || !hasAccomp" />
            衔接前文原伴奏
          </label>
          <label class="arr-seed">
            种子
            <input
              v-model.number="sagSeed"
              type="number"
              min="0"
              max="999999"
              :disabled="disabled || busy"
            />
          </label>
          <div class="arr-actions">
            <button v-if="busy" type="button" class="arr-stop" @click="emit('stop')">停止</button>
            <button
              v-else
              type="button"
              class="arr-apply"
              :disabled="disabled"
              @click="onGenerateSag"
            >
              ✦ 生成伴奏
            </button>
          </div>
        </div>
      </div>

      <!-- Tab 2: Stable Audio 3 音色风格润色 -->
      <div v-else class="arr-body">
        <div class="arr-route">
          {{ hasAccomp ? '直接润色已有伴奏。选区内缺少伴奏时，会先自动配器。' : '检测到清唱或伴奏过弱，将先配伴奏，再润色。' }}
        </div>
        <div class="preset-row">
          <button
            v-for="p in stylePresets"
            :key="p.id"
            type="button"
            class="preset-chip"
            :class="{ active: !sa3CustomPrompt.trim() && sa3Preset === p.id }"
            :title="p.desc"
            @click="choosePreset(p.id)"
          >
            <strong>{{ p.label }}</strong>
            <span>{{ p.desc }}</span>
          </button>
        </div>
        <div class="arr-controls">
          <input
            v-model="sa3CustomPrompt"
            class="arr-prompt"
            placeholder="可选：自定义润色提示词（留空则使用上方预设）"
            :disabled="disabled || busy"
          />
          <select
            v-model="sa3Model"
            class="arr-select"
            :disabled="disabled || busy"
            aria-label="润色质量"
          >
            <option value="medium">高音质</option>
            <option value="small-music">快速</option>
          </select>
          <label class="arr-slider">
            改写强度 <strong>{{ sa3Noise.toFixed(2) }}</strong>
            <input
              v-model.number="sa3Noise"
              type="range"
              min="0.20"
              max="0.80"
              step="0.05"
              :disabled="disabled || busy"
            />
            <span v-if="sa3Risky" class="arr-warn">⚠ 高于 0.55 可能拍点偏移</span>
            <span v-else class="arr-safe">✓ 锁拍安全区</span>
          </label>
          <label class="arr-check">
            <input v-model="sa3SnapBars" type="checkbox" :disabled="!selection" />
            吸附强拍
          </label>
          <label class="arr-seed">
            种子
            <input
              v-model.number="sa3Seed"
              type="number"
              min="0"
              max="999999"
              :disabled="disabled || busy"
            />
          </label>
          <div class="arr-actions">
            <button v-if="busy" type="button" class="arr-stop" @click="emit('stop')">停止</button>
            <button
              v-else
              type="button"
              class="arr-apply"
              :disabled="disabled || !state"
              @click="onRestyleSa3"
            >
              ✦ {{ hasAccomp ? '风格润色' : '配伴奏并润色' }}
            </button>
          </div>
        </div>
      </div>
    </template>
  </section>
</template>

<style scoped>
.arrange-panel {
  max-height: 59%;
  overflow-y: auto;
  flex: none;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1px solid #d7cff5;
  background: #faf9ff;
  margin-bottom: 8px;
}
.arrange-panel > * {
  flex-shrink: 0;
}
.arr-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.arr-title-group,
.arr-harm-group {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.arr-badge {
  font-size: 12px;
  font-weight: 700;
  color: #3b2d8a;
}
.arr-meta {
  font-size: 11px;
  color: #5b528c;
  padding: 2px 7px;
  border-radius: 6px;
  background: #efeafd;
  font-variant-numeric: tabular-nums;
}
.arr-mini-btn {
  padding: 3px 8px;
  min-height: 24px;
  border-radius: 6px;
  border: 1px solid #d7cff5;
  background: #fff;
  color: #453c73;
  font-size: 11px;
  cursor: pointer;
}
.arr-mini-btn:hover:not(:disabled) {
  border-color: #5144cc;
  color: #5144cc;
}
.arr-mini-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.arr-save-btn {
  padding: 3px 9px;
  min-height: 24px;
  border: 0;
  border-radius: 6px;
  background: #10b981;
  color: #fff;
  font-size: 11px;
  font-weight: 650;
  cursor: pointer;
}
.arr-select {
  height: 26px;
  border-radius: 6px;
  border: 1px solid #d7cff5;
  background: #fff;
  color: #3d346b;
  font-size: 11px;
  padding: 0 6px;
}
.arr-close {
  border: 0;
  background: transparent;
  color: #6b6399;
  font-size: 17px;
  line-height: 1;
  padding: 0 4px;
  cursor: pointer;
}
.arr-stale-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 9px;
  border-radius: 7px;
  border: 1px dashed #d99b26;
  background: #fffbeb;
  color: #8a4b08;
  font-size: 11px;
  line-height: 1.4;
}
.arr-stale-text {
  flex: 1 1 220px;
}
.arr-reanalyze-btn {
  padding: 3px 9px;
  min-height: 24px;
  border-radius: 6px;
  border: 1px solid #d99b26;
  background: #ffffff;
  color: #92400e;
  font-size: 11px;
  font-weight: 650;
  cursor: pointer;
  white-space: nowrap;
}
.arr-reanalyze-btn:hover:not(:disabled) {
  background: #b45309;
  border-color: #b45309;
  color: #ffffff;
}
.arr-reanalyze-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.chord-lane-wrap {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.chord-lane-label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  font-weight: 650;
  color: #453c73;
}
.chord-lane-label small {
  font-weight: 400;
  color: #776fa3;
}
.chord-empty {
  font-size: 11px;
  color: #7d75a8;
  padding: 6px 8px;
  background: #fff;
  border: 1px dashed #d7cff5;
  border-radius: 7px;
}
.chord-strip {
  display: flex;
  gap: 5px;
  overflow-x: auto;
  padding-bottom: 4px;
}
.chord-chip {
  flex: 0 0 auto;
  min-width: 68px;
  padding: 4px 6px;
  border-radius: 7px;
  border: 1px solid #ddd6f7;
  background: #fff;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.chord-chip.selected {
  border-color: #5144cc;
  background: #f0edff;
  box-shadow: 0 0 0 1px rgba(81, 68, 204, 0.2);
}
.chord-chip.editing {
  border-color: #0ea5e9;
  background: #f0f9ff;
}
.chord-chip-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 4px;
  font-size: 10px;
  color: #847cae;
}
.chord-jump {
  border: 0;
  background: transparent;
  color: #6e63a8;
  font-size: 10px;
  padding: 0;
  cursor: pointer;
  font-variant-numeric: tabular-nums;
}
.chord-jump:hover {
  color: #5144cc;
  text-decoration: underline;
}
.chord-name {
  border: 0;
  background: transparent;
  text-align: left;
  padding: 1px 0;
  font-size: 12px;
  font-weight: 700;
  color: #2f2563;
  cursor: pointer;
}
.chord-name:hover {
  color: #5144cc;
}
.chord-input {
  width: 62px;
  font-size: 12px;
  font-weight: 700;
  padding: 1px 4px;
  border: 1px solid #5144cc;
  border-radius: 4px;
  outline: none;
}
.quick-chords {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  font-size: 10.5px;
  color: #6b6399;
}
.qc-btn {
  padding: 1px 6px;
  border-radius: 5px;
  border: 1px solid #d7cff5;
  background: #fff;
  color: #3b2d8a;
  font-size: 10.5px;
  cursor: pointer;
}
.qc-btn:hover {
  background: #5144cc;
  color: #fff;
}
.arr-tabs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  border-top: 1px solid #e7e1fb;
  padding-top: 7px;
}
.arr-tab {
  padding: 4px 10px;
  border-radius: 7px;
  border: 1px solid #d7cff5;
  background: #fff;
  color: #4a407a;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
}
.arr-tab.active {
  background: #5144cc;
  border-color: #5144cc;
  color: #fff;
}
.arr-tab:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.arr-scope {
  margin-left: auto;
  font-size: 11px;
  color: #5b528c;
  font-variant-numeric: tabular-nums;
}
.arr-route {
  font-size: 12px;
  color: #5144a4;
}
.arr-body {
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.preset-row {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 5px;
}
@media (max-width: 1180px) {
  .preset-row {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
.preset-chip {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 1px;
  padding: 5px 8px;
  border-radius: 7px;
  border: 1px solid #dfd8f7;
  background: #fff;
  color: #3f366d;
  text-align: left;
  cursor: pointer;
}
.preset-chip strong {
  font-size: 11.5px;
}
.preset-chip span {
  font-size: 10px;
  color: #776fa3;
}
.preset-chip.active {
  border-color: #5144cc;
  background: #f0edff;
}
.arr-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 10px;
}
.arr-prompt {
  flex: 1 1 240px;
  min-width: 180px;
  height: 28px;
  padding: 0 9px;
  border-radius: 7px;
  border: 1px solid #d7cff5;
  background: #fff;
  color: #2f2563;
  font-size: 11.5px;
}
.arr-check {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  color: #4f487a;
  cursor: pointer;
  white-space: nowrap;
}
.arr-check.muted {
  opacity: 0.5;
  cursor: not-allowed;
}
.arr-check input {
  accent-color: #5144cc;
}
.arr-seed {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  color: #4f487a;
}
.arr-seed input {
  width: 62px;
  height: 26px;
  padding: 0 5px;
  border-radius: 6px;
  border: 1px solid #d7cff5;
  font-size: 11px;
}
.arr-slider {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: #4f487a;
  white-space: nowrap;
}
.arr-slider input[type='range'] {
  width: 86px;
  accent-color: #5144cc;
}
.arr-safe {
  color: #0f766e;
  font-size: 10.5px;
  font-weight: 600;
}
.arr-warn {
  color: #b45309;
  font-size: 10.5px;
  font-weight: 600;
}
.arr-actions {
  margin-left: auto;
  display: inline-flex;
  gap: 6px;
}
.arr-apply {
  padding: 5px 13px;
  min-height: 28px;
  border: 0;
  border-radius: 8px;
  background: #5144cc;
  color: #fff;
  font-size: 11.5px;
  font-weight: 650;
  cursor: pointer;
}
.arr-apply:hover:not(:disabled) {
  background: #4331b9;
}
.arr-apply:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.arr-stop {
  padding: 5px 12px;
  min-height: 28px;
  border: 0;
  border-radius: 8px;
  background: #e11d48;
  color: #fff;
  font-size: 11.5px;
  font-weight: 650;
  cursor: pointer;
}
</style>
