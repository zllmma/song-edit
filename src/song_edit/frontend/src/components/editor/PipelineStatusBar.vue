<script setup lang="ts">
import { computed } from 'vue'
import { useSongStore } from '@/stores/song'
import WorkProgress from '@/components/WorkProgress.vue'

const song = useSongStore()
const working = computed(() => ['align', 'detect', 'analyze', 'fix'].includes(song.stage))
</script>

<template>
  <footer class="status" aria-label="歌曲状态">
    <WorkProgress
      v-if="working"
      class="live"
      compact
      :progress="song.progress"
      :message="song.message || '处理中…'"
      :speed="song.uploadSpeed"
      :waiting="song.waitingGpu"
    />
    <template v-else>
      <span><i aria-hidden="true"></i>{{ song.song ? '谱面已加载' : '等待歌曲' }}</span>
      <span v-if="song.usingBackend">{{ song.analyzed ? '检测标注 ' + song.issues.length + ' 处' : '暂无检测标注' }}</span>
      <span v-else>本地示例</span>
    </template>
  </footer>
</template>

<style scoped>
.status {
  min-height: 29px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 5px 14px;
  border-top: 1px solid var(--line);
  background: var(--bg-2);
  color: var(--text-dim);
  font-size: 11px;
}
.status span:first-child { display: flex; align-items: center; gap: 6px; }
.status i { width: 5px; height: 5px; background: var(--accent); border-radius: 50%; }
.live { flex: 1; min-width: 0; max-width: 520px; }
</style>