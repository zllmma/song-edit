<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type {
  MelodyBackend,
  MelodyMode,
  MelodyRequest,
  StretchRequest,
  TechniqueKind,
  TechniqueRequest,
} from '@/api/client'

export interface SelectionWord {
  text: string
  start: number
  end: number
}

const props = defineProps<{
  start: number
  end: number
  busy: boolean
  disabled?: boolean
  words?: SelectionWord[]
  bpm?: number
  hasAccompaniment?: boolean
}>()

const emit = defineEmits<{
  apply: [payload: TechniqueRequest]
  stretch: [payload: StretchRequest]
  melody: [payload: MelodyRequest]
  stop: []
  close: []
}>()

type PanelTab = TechniqueKind | 'stretch' | 'melody'

interface ModeOption {
  value: string
  label: string
}

interface TechniqueSpec {
  id: TechniqueKind
  label: string
  hint: string
  modes: ModeOption[]
  defaultStrength: number
}

const SPECS: TechniqueSpec[] = [
  {
    id: 'vibrato',
    label: '颤音',
    hint: '在长音有声段自然渐入颤音，或抚平过抖的颤音',
    modes: [
      { value: 'add', label: '添加颤音' },
      { value: 'reduce', label: '减弱抚平' },
    ],
    defaultStrength: 0.65,
  },
  {
    id: 'glissando',
    label: '滑音',
    hint: '字头/尾音添加上滑、下滑或柔化音符过渡',
    modes: [
      { value: 'up', label: '上滑起音' },
      { value: 'down', label: '下滑收尾' },
      { value: 'smooth', label: '柔化过渡' },
    ],
    defaultStrength: 0.65,
  },
  {
    id: 'pitch_stabilize',
    label: '音准稳定',
    hint: '将选区内漂移的音高平滑贴近最近半音中心',
    modes: [{ value: 'stabilize', label: '平滑校准' }],
    defaultStrength: 0.6,
  },
  {
    id: 'onset',
    label: '起音动态',
    hint: '柔和渐入字头或增强发声瞬态冲击感',
    modes: [
      { value: 'soft', label: '柔和渐入' },
      { value: 'punch', label: '强化起音' },
    ],
    defaultStrength: 0.6,
  },
  {
    id: 'breath',
    label: '气口',
    hint: '压低过重换气声或适度增强呼吸空气感',
    modes: [
      { value: 'reduce', label: '压低气口' },
      { value: 'boost', label: '增强气声' },
    ],
    defaultStrength: 0.6,
  },
  {
    id: 'sibilance',
    label: '齿音柔化',
    hint: '定向柔化选区内刺耳的高频嘶声齿音',
    modes: [{ value: 'deess', label: '高频柔化' }],
    defaultStrength: 0.7,
  },
]

const BEAT_PRESETS = [-1, -0.5, 0.5, 1, 2]
const TRANSPOSE_PRESETS = [-3, -2, -1, 1, 2, 3]

const selectedTab = ref<PanelTab>('vibrato')
const selectedMode = ref<string>('add')
const strength = ref<number>(0.65)
const rateHz = ref<number>(5.4)
const semitones = ref<number>(1.8)

// WSOLA 节拍伸缩状态
const selectedWordIdx = ref<number>(-1) // -1 表示整段选区
const deltaBeats = ref<number>(1.0)
const syncAccomp = ref<boolean>(true)
const protectConsonant = ref<boolean>(true)

// 改旋律状态（移调默认 NSF-HiFiGAN，轮廓反转/倒序默认 SoulX 重唱）
const melodyMode = ref<Exclude<MelodyMode, 'notes'>>('transpose')
const melodyTranspose = ref<number>(2)
const melodyBackend = ref<MelodyBackend>('hifigan')

watch(melodyMode, (mode) => {
  melodyBackend.value = mode === 'invert' || mode === 'retrograde' ? 'soulx' : 'hifigan'
})

const currentSpec = computed(
  () => SPECS.find((s) => s.id === selectedTab.value) ?? SPECS[0],
)

watch(selectedTab, (tab) => {
  if (tab === 'stretch' || tab === 'melody') return
  const spec = SPECS.find((s) => s.id === tab) ?? SPECS[0]
  selectedMode.value = spec.modes[0].value
  strength.value = spec.defaultStrength
})

watch(
  () => [props.start, props.end, props.words?.length ?? 0],
  () => {
    const ws = props.words ?? []
    selectedWordIdx.value = ws.length === 1 ? 0 : -1
  },
  { immediate: true },
)

const effectiveBpm = computed(() => {
  const b = Number(props.bpm)
  return Number.isFinite(b) && b >= 30 && b <= 300 ? b : 120
})

const stretchTarget = computed(() => {
  const ws = props.words ?? []
  if (selectedWordIdx.value >= 0 && selectedWordIdx.value < ws.length) {
    const w = ws[selectedWordIdx.value]
    return { start: w.start, end: w.end, wordText: w.text }
  }
  return { start: props.start, end: props.end, wordText: undefined as string | undefined }
})

const stretchDeltaSec = computed(() => deltaBeats.value * (60 / effectiveBpm.value))
const stretchOrigDur = computed(() => Math.max(0, stretchTarget.value.end - stretchTarget.value.start))
const stretchNewDur = computed(() => stretchOrigDur.value + stretchDeltaSec.value)
const stretchError = computed(() => {
  if (selectedTab.value !== 'stretch') return ''
  const orig = stretchOrigDur.value
  if (orig < 0.05) return '选区过短（至少 0.05s）'
  if (Math.abs(stretchDeltaSec.value) < 0.02) return '请选择非 0 拍数'
  const minD = Math.max(0.05, orig * 0.25)
  const maxD = orig * 5.0
  if (stretchNewDur.value < minD) return `缩短过多（最短 ${minD.toFixed(2)}s）`
  if (stretchNewDur.value > maxD) return `拉长过多（最长 ${maxD.toFixed(2)}s）`
  return ''
})

const melodyError = computed(() => {
  if (selectedTab.value !== 'melody') return ''
  const span = Math.max(0, props.end - props.start)
  if (span < 0.08) return '选区过短（至少 0.08s）'
  if (melodyMode.value === 'transpose' && melodyTranspose.value === 0) return '请选择非 0 移调半音数'
  if (melodyBackend.value === 'soulx' && (span < 2.0 || span > 60.0)) {
    return `SoulX 引擎支持 2–60s 选区（当前 ${span.toFixed(1)}s）`
  }
  return ''
})

const melodyHint = computed(() => {
  if (melodyBackend.value === 'soulx') {
    return 'SoulX-SVS 重唱引擎（适合大幅改旋律，支持 2–60s）'
  }
  return Math.abs(melodyTranspose.value) > 4 && melodyMode.value === 'transpose'
    ? 'NSF-HiFiGAN 快速合成（>±4 半音可按需切 SoulX 重唱）'
    : 'NSF-HiFiGAN 快速合成（不限时长，44.1kHz 保原唱）'
})

const activeError = computed(() => stretchError.value || melodyError.value)

const showRate = computed(() => selectedTab.value === 'vibrato' && selectedMode.value === 'add')
const showSemitones = computed(
  () => selectedTab.value === 'glissando' && (selectedMode.value === 'up' || selectedMode.value === 'down'),
)

function submit() {
  if (props.busy || props.disabled) return
  if (selectedTab.value === 'stretch') {
    if (stretchError.value) return
    emit('stretch', {
      start: stretchTarget.value.start,
      end: stretchTarget.value.end,
      delta_beats: Number(deltaBeats.value.toFixed(2)),
      delta_sec: Number(stretchDeltaSec.value.toFixed(4)),
      bpm: effectiveBpm.value,
      sync_accompaniment: Boolean(props.hasAccompaniment && syncAccomp.value),
      protect_consonant: protectConsonant.value,
      word_text: stretchTarget.value.wordText,
    })
    return
  }
  if (selectedTab.value === 'melody') {
    if (melodyError.value) return
    emit('melody', {
      start: props.start,
      end: props.end,
      mode: melodyMode.value,
      transpose: melodyMode.value === 'transpose' ? melodyTranspose.value : undefined,
      backend: melodyBackend.value,
    })
    return
  }
  emit('apply', {
    start: props.start,
    end: props.end,
    technique: selectedTab.value,
    mode: selectedMode.value,
    strength: Number(strength.value.toFixed(2)),
    rate_hz: Number(rateHz.value.toFixed(1)),
    semitones: Number(semitones.value.toFixed(1)),
  })
}
</script>

<template>
  <div class="tech-bar" role="region" aria-label="选区歌唱技巧处理">
    <div class="tech-row">
      <div class="tech-pills" role="tablist" aria-label="技巧类型">
        <button
          v-for="spec in SPECS"
          :key="spec.id"
          type="button"
          class="pill"
          :class="{ active: selectedTab === spec.id }"
          :title="spec.hint"
          :disabled="busy"
          @click="selectedTab = spec.id"
        >
          {{ spec.label }}
        </button>
        <button
          type="button"
          class="pill stretch-pill"
          :class="{ active: selectedTab === 'stretch' }"
          title="使用 WSOLA 对选中单字或片段多唱/少唱几拍，并同步伸缩伴奏"
          :disabled="busy"
          @click="selectedTab = 'stretch'"
        >
          节拍伸缩
        </button>
        <button
          type="button"
          class="pill stretch-pill"
          :class="{ active: selectedTab === 'melody' }"
          title="改旋律（默认快速 NSF-HiFiGAN，可选 SoulX 重唱）"
          :disabled="busy"
          @click="selectedTab = 'melody'"
        >
          改旋律
        </button>
      </div>

      <template v-if="selectedTab !== 'stretch' && selectedTab !== 'melody'">
        <div v-if="currentSpec.modes.length > 1" class="mode-group">
          <button
            v-for="m in currentSpec.modes"
            :key="m.value"
            type="button"
            class="mode-btn"
            :class="{ active: selectedMode === m.value }"
            :disabled="busy"
            @click="selectedMode = m.value"
          >
            {{ m.label }}
          </button>
        </div>

        <div class="sliders">
          <label class="slider">
            <span>强度 {{ Math.round(strength * 100) }}%</span>
            <input v-model.number="strength" type="range" min="0.1" max="1" step="0.05" :disabled="busy" />
          </label>
          <label v-if="showRate" class="slider">
            <span>频率 {{ rateHz.toFixed(1) }}Hz</span>
            <input v-model.number="rateHz" type="range" min="3.5" max="7.5" step="0.1" :disabled="busy" />
          </label>
          <label v-if="showSemitones" class="slider">
            <span>幅度 {{ semitones.toFixed(1) }}半音</span>
            <input v-model.number="semitones" type="range" min="0.5" max="4.0" step="0.1" :disabled="busy" />
          </label>
        </div>
      </template>

      <div class="actions">
        <button v-if="busy" type="button" class="stop" @click="emit('stop')">■ 停止</button>
        <button
          v-else
          type="button"
          class="apply"
          :disabled="disabled || Boolean(activeError)"
          :title="activeError || '应用到当前选区'"
          @click="submit"
        >
          {{ selectedTab === 'stretch' ? '应用伸缩' : selectedTab === 'melody' ? '应用改旋律' : '应用到选区' }}
        </button>
        <button type="button" class="close" aria-label="关闭技巧面板" title="关闭" @click="emit('close')">×</button>
      </div>
    </div>

    <div v-if="selectedTab === 'melody'" class="stretch-row">
      <div class="mode-group" aria-label="改旋律方式">
        <button type="button" class="mode-btn" :class="{ active: melodyMode === 'transpose' }" :disabled="busy" @click="melodyMode = 'transpose'">整体移调</button>
        <button type="button" class="mode-btn" :class="{ active: melodyMode === 'invert' }" :disabled="busy" @click="melodyMode = 'invert'">轮廓反转</button>
        <button type="button" class="mode-btn" :class="{ active: melodyMode === 'retrograde' }" :disabled="busy" @click="melodyMode = 'retrograde'">音高倒序</button>
      </div>

      <template v-if="melodyMode === 'transpose'">
        <div class="preset-group" aria-label="移调快捷值">
          <button
            v-for="st in TRANSPOSE_PRESETS"
            :key="st"
            type="button"
            class="preset-btn"
            :class="{ active: melodyTranspose === st }"
            :disabled="busy"
            @click="melodyTranspose = st"
          >
            {{ st > 0 ? `+${st}` : st }}
          </button>
        </div>
        <label class="slider">
          <span>移调 {{ melodyTranspose > 0 ? `+${melodyTranspose}` : melodyTranspose }} 半音</span>
          <input v-model.number="melodyTranspose" type="range" min="-12" max="12" step="1" :disabled="busy" />
        </label>
      </template>

      <div class="mode-group" aria-label="合成引擎">
        <button type="button" class="mode-btn" :class="{ active: melodyBackend === 'hifigan' }" :disabled="busy" @click="melodyBackend = 'hifigan'">NSF-HiFiGAN</button>
        <button type="button" class="mode-btn" :class="{ active: melodyBackend === 'soulx' }" :disabled="busy" @click="melodyBackend = 'soulx'">SoulX 重唱</button>
      </div>
      <span v-if="melodyError" class="stretch-err">{{ melodyError }}</span>
      <span v-else class="sub-label">{{ melodyHint }}</span>
    </div>

    <div v-if="selectedTab === 'stretch'" class="stretch-row">
      <div class="word-picker" aria-label="选择要伸缩的字">
        <span class="sub-label">目标</span>
        <button
          type="button"
          class="word-chip"
          :class="{ active: selectedWordIdx === -1 }"
          :disabled="busy"
          @click="selectedWordIdx = -1"
        >
          整段 ({{ (end - start).toFixed(2) }}s)
        </button>
        <button
          v-for="(w, idx) in (words ?? []).slice(0, 18)"
          :key="`${w.start}-${idx}`"
          type="button"
          class="word-chip"
          :class="{ active: selectedWordIdx === idx }"
          :title="`${w.text} (${w.start.toFixed(2)}–${w.end.toFixed(2)}s)`"
          :disabled="busy"
          @click="selectedWordIdx = idx"
        >
          {{ w.text }}
        </button>
      </div>

      <div class="beat-controls">
        <div class="preset-group">
          <button
            v-for="b in BEAT_PRESETS"
            :key="b"
            type="button"
            class="preset-btn"
            :class="{ active: Math.abs(deltaBeats - b) < 1e-3 }"
            :disabled="busy"
            @click="deltaBeats = b"
          >
            {{ b > 0 ? `+${b}` : b }}拍
          </button>
        </div>
        <label class="slider">
          <span>
            {{ deltaBeats >= 0 ? '+' : '' }}{{ deltaBeats.toFixed(2) }}拍
            ({{ stretchDeltaSec >= 0 ? '+' : '' }}{{ stretchDeltaSec.toFixed(2) }}s → {{ Math.max(0, stretchNewDur).toFixed(2) }}s)
          </span>
          <input v-model.number="deltaBeats" type="range" min="-2" max="4" step="0.25" :disabled="busy" />
        </label>
        <label class="check-opt" :class="{ muted: !hasAccompaniment }">
          <input v-model="syncAccomp" type="checkbox" :disabled="busy || !hasAccompaniment" />
          <span>{{ hasAccompaniment ? '伴奏同步伸缩' : '无伴奏轨' }}</span>
        </label>
        <label class="check-opt">
          <input v-model="protectConsonant" type="checkbox" :disabled="busy" />
          <span>保护字头</span>
        </label>
        <span v-if="stretchError" class="stretch-err">{{ stretchError }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.tech-bar {
  flex: none;
  padding: 7px 13px;
  background: linear-gradient(180deg, #f8f6ff, #f3efff);
  border-bottom: 1px solid #dfd7f9;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.tech-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}
.stretch-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 14px;
  padding-top: 6px;
  border-top: 1px dashed #dcd4f7;
}
.tech-pills {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px;
}
.pill {
  padding: 3px 9px;
  min-height: 26px;
  border-radius: 7px;
  border: 1px solid #d5ccf5;
  background: #fff;
  color: #4a4375;
  font-size: 11px;
  font-weight: 620;
}
.pill.active {
  background: #5144cc;
  border-color: #5144cc;
  color: #fff;
}
.pill.stretch-pill {
  border-color: #b7a9f0;
  color: #3e2fb3;
}
.pill.stretch-pill.active {
  background: #5144cc;
  border-color: #5144cc;
  color: #fff;
}
.mode-group, .preset-group {
  display: inline-flex;
  border: 1px solid #d5ccf5;
  border-radius: 7px;
  overflow: hidden;
  background: #fff;
}
.mode-btn, .preset-btn {
  padding: 3px 8px;
  min-height: 25px;
  border: 0;
  border-right: 1px solid #e6e0fa;
  border-radius: 0;
  background: transparent;
  color: #534c80;
  font-size: 11px;
}
.mode-btn:last-child, .preset-btn:last-child {
  border-right: 0;
}
.mode-btn.active, .preset-btn.active {
  background: #e9e3ff;
  color: #3b2da6;
  font-weight: 680;
}
.word-picker {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
}
.sub-label {
  font-size: 11px;
  color: #6b6399;
  margin-right: 2px;
}
.word-chip {
  padding: 2px 7px;
  min-height: 24px;
  border-radius: 6px;
  border: 1px solid #d7cff5;
  background: #fff;
  color: #453c73;
  font-size: 11px;
}
.word-chip.active {
  background: #5144cc;
  border-color: #5144cc;
  color: #fff;
  font-weight: 650;
}
.beat-controls {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}
.sliders {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}
.slider {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: #4f487a;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.slider input[type='range'] {
  width: 78px;
  accent-color: #5144cc;
}
.check-opt {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  color: #4f487a;
  white-space: nowrap;
  cursor: pointer;
}
.check-opt.muted {
  opacity: 0.55;
  cursor: not-allowed;
}
.check-opt input {
  accent-color: #5144cc;
}
.stretch-err {
  font-size: 11px;
  color: #d92d4b;
  font-weight: 600;
}
.actions {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-left: auto;
}
.apply {
  padding: 4px 11px;
  min-height: 28px;
  border: 0;
  border-radius: 8px;
  background: #5144cc;
  color: #fff;
  font-size: 11px;
  font-weight: 660;
}
.apply:hover:not(:disabled) {
  background: #4331b9;
}
.apply:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.stop {
  padding: 4px 11px;
  min-height: 28px;
  border: 0;
  border-radius: 8px;
  background: #e11d48;
  color: #fff1f2;
  font-size: 11px;
  font-weight: 660;
}
.stop:hover {
  background: #f43f5e;
}
.close {
  padding: 0 6px;
  min-height: 26px;
  border: 0;
  background: transparent;
  color: #6b6399;
  font-size: 16px;
  line-height: 1;
}
.close:hover {
  color: #2c2459;
}
</style>
