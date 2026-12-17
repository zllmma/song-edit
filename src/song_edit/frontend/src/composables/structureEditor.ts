import { computed, ref, watch, type ComputedRef } from 'vue'
import type { StructureSegment, StructureTrack } from '@/api/client'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import { makeTimeMapper } from '@/utils/timeMap'

export const labels: Record<string, string> = {
  intro: '前奏',
  verse: '主歌',
  prechorus: '预副歌',
  chorus: '副歌',
  bridge: '桥段',
  inst: '间奏',
  solo: '独奏',
  break: '停顿',
  outro: '尾奏',
  silence: '静音',
  unknown: '未定',
}
export const lanes = { start: '结构', editStart: '伴奏' } as const
export type Lane = keyof typeof lanes

// Both the ASR-adjacent track and arrangement overview edit the same original-time draft.
export function useStructureEditor(
  track: ComputedRef<StructureTrack | null>,
  disabled: ComputedRef<boolean>,
) {
  const song = useSongStore()
  const player = usePlayerStore()
  const showStructure = ref(true)
  const rows = ref<StructureSegment[]>([])
  const active = ref(0)
  const selected = computed(() => rows.value[active.value])
  const duration = computed(() => track.value?.duration ?? 0)
  const dirty = ref(false)
  const revision = ref('')
  const stale = computed(() => dirty.value && revision.value !== track.value?.revision)
  function reset() {
    rows.value = (track.value?.segments ?? []).map((r) => ({ ...r }))
    revision.value = track.value?.revision ?? ''
    active.value = Math.min(active.value, Math.max(0, rows.value.length - 1))
    dirty.value = false
  }
  watch(
    () => track.value?.revision,
    () => {
      // Keep a draft if the grid was recalculated elsewhere.
      const same =
        track.value?.segments.length === rows.value.length &&
        rows.value.every((r, i) => {
          const saved = track.value?.segments[i]
          return (
            saved?.start === r.start && saved?.editStart === r.editStart && saved.label === r.label
          )
        })
      if (!dirty.value || same) reset()
    },
    { immediate: true },
  )

  const toView = computed(() =>
    player.variant === 'fixed'
      ? makeTimeMapper(song.song?.sentences, song.song?.sentencesFixed)
      : (t: number) => t,
  )
  const toOriginal = computed(() =>
    player.variant === 'fixed'
      ? makeTimeMapper(song.song?.sentencesFixed, song.song?.sentences)
      : (t: number) => t,
  )
  const cursor = computed(() => toOriginal.value(player.currentTime))
  const end = (i: number, k: Lane) => rows.value[i + 1]?.[k] ?? duration.value
  const time = (t: number) => t.toFixed(3)
  function markManual() {
    dirty.value = true
    Object.assign(selected.value, {
      confidence: '手动',
      source: '手动',
      reason: '用户编辑',
      labels: undefined,
    })
  }
  function move(k: Lane, t: number) {
    if (!active.value || !Number.isFinite(t) || disabled.value) return
    const lo = rows.value[active.value - 1][k] + 0.05
    const hi = end(active.value, k) - 0.05
    if (lo > hi) return
    selected.value[k] = +time(Math.min(hi, Math.max(lo, t)))
    dirty.value = true
    if (k === 'start') markManual()
    else selected.value.alignment = '手动'
  }

  watch(
    () => song.songId,
    () => {
      active.value = 0
      showStructure.value = true
      reset()
    },
  )
  return {
    rows,
    active,
    selected,
    duration,
    dirty,
    revision,
    stale,
    reset,
    toView,
    toOriginal,
    cursor,
    end,
    move,
    markManual,
    showStructure,
    disabled,
  }
}
export type StructureEditor = ReturnType<typeof useStructureEditor>
