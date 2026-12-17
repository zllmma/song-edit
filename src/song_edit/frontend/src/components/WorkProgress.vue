<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { computed, onMounted, onUnmounted, ref } from 'vue'

const props = defineProps<{
  progress: number
  message: string
  speed?: string
  waiting?: boolean
  compact?: boolean
}>()

const elapsed = ref(0)
let timer: number | null = null

onMounted(() => {
  const t0 = Date.now()
  timer = window.setInterval(() => {
    elapsed.value = Math.floor((Date.now() - t0) / 1000)
  }, 500)
})
onUnmounted(() => {
  if (timer != null) window.clearInterval(timer)
})

const pct = computed(() => Math.max(0, Math.min(100, Math.round(props.progress || 0))))
const timeLabel = computed(() => {
  const s = elapsed.value
  if (s < 60) return `${s}s`
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
})
const hint = computed(() => {
  const bits = [`${pct.value}%`, `已用 ${timeLabel.value}`]
  if (props.speed) bits.push(props.speed)
  return bits.join(' · ')
})
</script>

<template>
  <div class="wp" :class="{ compact, wait: waiting }">
    <div class="bar" role="progressbar" :aria-valuenow="pct" aria-valuemin="0" aria-valuemax="100">
      <i :style="{ width: waiting ? '40%' : pct + '%' }" />
    </div>
    <strong>{{ displayText(message) || (waiting ? '排队等待…' : '处理中…') }}</strong>
    <span>{{ hint }}</span>
  </div>
</template>

<style scoped>
.wp {
  width: 100%;
  max-width: 420px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  z-index: 1;
}
.wp.compact {
  max-width: none;
  align-items: stretch;
  gap: 4px;
}
.compact strong {
  font-size: 12px;
  text-align: left;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
span {
  color: var(--text-dim);
  font-size: 12px;
}

.bar {
  width: 100%;
  height: 6px;
  overflow: hidden;
  border-radius: 999px;
  background: var(--surface-tint);
}
.bar i {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--accent-gradient);
}
@media (prefers-reduced-motion: no-preference) {
  .wait .bar i { animation: slide 1.6s ease-in-out infinite; }
}
@keyframes slide {
  0% {
    transform: translateX(-80%);
  }
  100% {
    transform: translateX(280%);
  }
}
</style>
