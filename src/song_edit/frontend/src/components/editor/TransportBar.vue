<script setup lang="ts">
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import { exportUrl } from '@/api/client'

const router = useRouter()
const song = useSongStore()
const player = usePlayerStore()

const timeLabel = computed(() => fmt(player.currentTime) + ' / ' + fmt(song.song?.duration ?? 0))
const currentExportHref = computed(() => {
  if (!song.songId || !song.usingBackend) return ''
  return exportUrl(song.songId, {
    vocalGain: player.vocalGainDb,
    accompGain: player.accompGainDb,
  })
})

function fmt(t: number) {
  const m = Math.floor(t / 60)
  const s = t % 60
  return `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`
}

function goBack() {
  player.pause()
  void router.push('/')
}

function togglePlaySelection() {
  if (player.playingSelection) player.pause()
  else player.playTimeRange()
}

</script>

<template>
  <div class="bar">
    <button class="ghost" @click="goBack">← 返回</button>
    <div class="identity"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span class="wordmark">song-edit-demo</span><strong class="name">{{ song.song?.name }}</strong></div>
    <span class="meter">{{ song.song?.bpm ? `${song.song.bpm} BPM` : '120 BPM' }} · {{ song.song?.timeSignature || '4/4' }}</span>

    <div class="transport">
      <button @click="player.seek(Math.max(0, player.currentTime - 2))">«</button>
      <button class="play" @click="player.toggle()">{{ player.playing ? '暂停' : '播放' }}</button>
      <button @click="player.pause(); player.seek(0)">■</button>
      <button
        class="loop"
        :class="{ active: player.playingSelection }"
        :disabled="!player.timelineSelection"
        :title="player.timelineSelection ? '播放当前选区并在终点自动停止' : '请先在谱面或歌词中拖出选区'"
        @click="togglePlaySelection"
      >
        {{ player.playingSelection ? '停止选区' : '播放选区' }}
      </button>
      <span class="time">{{ timeLabel }}</span>
    </div>

    <a
      v-if="currentExportHref"
      class="export-btn"
      :href="currentExportHref"
      title="按当前人声与伴奏音量一次性混音导出 WAV"
      download
    >↓ 导出</a>

  </div>
</template>

<style scoped>
.bar { min-height: 58px; display: flex; flex: none; flex-wrap: wrap; align-items: center; column-gap: 15px; row-gap: 4px; padding: 6px 14px; background: #fff; border-bottom: 1px solid var(--line); }
.identity { display: flex; align-items: center; gap: 10px; min-width: 0; }
.wordmark { font-size: 13px; font-weight: 770; white-space: nowrap; }
.name { border-left: 1px solid var(--line); padding-left: 10px; }
.name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 14px; font-weight: 650; }
.meter { color: var(--text-dim); font-size: 11px; white-space: nowrap; }
.transport { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
.transport button, .ghost { padding: 5px 9px; min-height: 30px; border-radius: 8px; font-size: 12px; }
.play { min-width: 56px; font-weight: 720; background: var(--text); color: #fff; border-color: transparent; }
.play:hover { background: #2c2b53; color: #fff; border-color: transparent; }
.loop.active { border-color: var(--accent); color: var(--accent); }
.time { font-variant-numeric: tabular-nums; color: var(--accent); margin-left: 6px; padding: 4px 7px; border-radius: 6px; background: var(--surface-tint); font-size: 12px; white-space: nowrap; }
.ghost { background: transparent; }
.export-btn { margin-left: auto; padding: 5px 12px; min-height: 30px; display: inline-flex; align-items: center; border-radius: 8px; background: #5144cc; color: #fff; text-decoration: none; font-size: 12px; font-weight: 660; white-space: nowrap; }
.export-btn:hover { background: #4331b9; color: #fff; }
@media (max-width: 680px) { .transport { flex-basis: 100%; } .export-btn { margin-left: 0; } }
</style>