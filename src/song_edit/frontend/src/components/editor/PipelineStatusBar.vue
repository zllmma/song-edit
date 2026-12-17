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
      <span v-if="song.usingBackend" class="issue-summary">
        {{ song.analyzed ? '检测标注 ' + song.issues.length + ' 处' : '暂无检测标注' }}
        <em v-if="song.rhythmStaleReason" class="stale-pill" :title="song.rhythmStaleMessage">
          {{ song.rhythmStaleReason === 'beats_recomputed' ? '拍点已更新，建议重新检测' : '旧版 IOI，建议重新检测' }}
        </em>
      </span>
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
.issue-summary { display: inline-flex; align-items: center; gap: 6px; }
.stale-pill { font-style: normal; padding: 1px 6px; border-radius: 999px; border: 1px dashed #d99b26; background: #fffbeb; color: #92400e; font-size: 10px; font-weight: 600; }
.live { flex: 1; min-width: 0; max-width: 520px; }
</style>