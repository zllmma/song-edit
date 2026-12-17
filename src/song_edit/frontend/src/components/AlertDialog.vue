<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { computed } from 'vue'
import { useSongStore } from '@/stores/song'
import type { AppErrorKind } from '@/api/client'

const TITLES: Record<AppErrorKind, string> = {
  gpu_busy: '显卡占用',
  upload: '正在上传',
  network: '网络异常',
  task: '任务失败',
}

const song = useSongStore()
const err = computed(() => song.lastError)
const title = computed(() => (err.value ? TITLES[err.value.kind] : ''))

function dismiss() {
  song.dismissError()
}
</script>

<template>
  <Teleport to="body">
    <div v-if="err" class="mask" role="dialog" aria-modal="true" @click.self="dismiss">
      <div class="box">
        <h3>{{ title }}</h3>
        <p>{{ displayText(err.message) }}</p>
        <dl v-if="err.kind === 'gpu_busy' && (err.gpuIndex != null || err.freeMib != null || err.holder)" class="facts">
          <div v-if="err.gpuIndex != null"><dt>显卡</dt><dd>GPU{{ err.gpuIndex }}</dd></div>
          <div v-if="err.freeMib != null"><dt>剩余显存</dt><dd>{{ err.freeMib }} MiB</dd></div>
          <div v-if="err.holder"><dt>占用进程</dt><dd>{{ displayText(err.holder) }}</dd></div>
        </dl>
        <button class="primary" type="button" @click="dismiss">知道了</button>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.mask {
  position: fixed;
  inset: 0;
  z-index: 80;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background: rgba(25, 25, 62, 0.48);
}
.box {
  width: min(440px, 100%);
  padding: 20px 20px 16px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--bg-2);
  box-shadow: 0 22px 68px rgba(36, 27, 85, 0.24);
}
h3 {
  margin: 0 0 10px;
  font-size: 16px;
  color: var(--warn);
}
p {
  margin: 0 0 16px;
  color: var(--text);
  font-size: 14px;
  line-height: 1.55;
  white-space: pre-wrap;
}
.facts {
  margin: -8px 0 16px;
  display: grid;
  gap: 6px;
  font-size: 13px;
}
.facts div {
  display: grid;
  grid-template-columns: 72px 1fr;
  gap: 8px;
}
.facts dt {
  color: var(--text-dim);
}
.facts dd {
  margin: 0;
  color: var(--text);
  word-break: break-all;
}
button {
  display: block;
  margin-left: auto;
}
</style>
