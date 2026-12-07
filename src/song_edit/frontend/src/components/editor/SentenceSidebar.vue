<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import {
  mergeSentencesForDisplay,
  overlapsSelection,
  type DisplaySentence,
} from '@/utils/lyrics'

type WordToken = {
  text: string
  wi: number | null
  start?: number
  end?: number
}

type FlatWord = {
  wi: number
  start: number
  end: number
  sentenceIndex: number
  sentenceStart: number
  sentenceEnd: number
}

const song = useSongStore()
const player = usePlayerStore()

const rows = computed(() => mergeSentencesForDisplay(song.sentencesForVariant(player.variant)))
const side = ref<HTMLDivElement | null>(null)
const dragState = ref<{ anchor: number; cur: number; moved: boolean } | null>(null)
let anchorWi: number | null = null
let lastWordTap: { at: number; sentenceIndex: number } | null = null
let suppressRowClickUntil = 0

const indexedRows = computed(() => {
  const flatWords: FlatWord[] = []
  const byRow = new Map<number, WordToken[]>()
  for (const row of rows.value) {
    const tokens: WordToken[] = []
    let cursor = 0
    for (const word of row.words) {
      if (!word.text || word.end <= word.start) continue
      const at = row.text.indexOf(word.text, cursor)
      if (at < 0) continue
      if (at > cursor) tokens.push({ text: row.text.slice(cursor, at), wi: null })
      const wi = flatWords.length
      flatWords.push({
        wi,
        start: word.start,
        end: word.end,
        sentenceIndex: row.sourceIndices[0] ?? row.index,
        sentenceStart: row.start,
        sentenceEnd: row.end,
      })
      tokens.push({ text: word.text, wi, start: word.start, end: word.end })
      cursor = at + word.text.length
    }
    if (cursor < row.text.length) {
      tokens.push({ text: row.text.slice(cursor), wi: null })
    }
    byRow.set(row.index, tokens)
  }
  return { flatWords, byRow }
})

const hitRows = computed(() => {
  const selection = player.timelineSelection
  const set = new Set<number>()
  if (!selection) return set
  for (const row of rows.value) {
    const timedWords = row.words.filter((w) => w.end > w.start)
    const hit = timedWords.length
      ? timedWords.some((w) => overlapsSelection(w, selection))
      : overlapsSelection(row, selection)
    if (hit) set.add(row.index)
  }
  return set
})

function isWordHighlighted(tok: WordToken) {
  if (tok.wi == null) return false
  const drag = dragState.value
  if (drag) {
    const lo = Math.min(drag.anchor, drag.cur)
    const hi = Math.max(drag.anchor, drag.cur)
    return tok.wi >= lo && tok.wi <= hi
  }
  const sel = player.timelineSelection
  if (!sel || tok.start == null || tok.end == null) return false
  return overlapsSelection({ start: tok.start, end: tok.end }, sel)
}

function applyWordSpan(aIdx: number, bIdx: number, jumpIfOffscreen = false) {
  const flat = indexedRows.value.flatWords
  const lo = flat[Math.min(aIdx, bIdx)]
  const hi = flat[Math.max(aIdx, bIdx)]
  if (!lo || !hi) return
  player.selectedIssueId = null
  player.selectedSentence = lo.sentenceIndex
  player.selectTimeRange(lo.start, hi.end)
  if (jumpIfOffscreen && (hi.end < player.viewStart || lo.start > player.viewEnd)) {
    player.jumpTo(lo.start, hi.end, lo.sentenceIndex)
  }
}

function onWindowMove(ev: PointerEvent) {
  const drag = dragState.value
  if (!drag) return
  const target = document.elementFromPoint(ev.clientX, ev.clientY)
  const wEl = target?.closest?.('.w[data-wi]') as HTMLElement | null
  if (!wEl) return
  const wi = Number(wEl.dataset.wi)
  if (!Number.isFinite(wi) || wi === drag.cur) return
  drag.cur = wi
  drag.moved = true
  applyWordSpan(drag.anchor, drag.cur, false)
}

function detachDragListeners() {
  window.removeEventListener('pointermove', onWindowMove)
  window.removeEventListener('pointerup', onWindowUp)
  window.removeEventListener('pointercancel', onWindowUp)
}

function onWindowUp() {
  const drag = dragState.value
  detachDragListeners()
  if (!drag) return
  dragState.value = null
  // 同一句内从字 A 拖到字 B 时，浏览器会把 click 派发到共同祖先 .txt 并冒泡到 .row，
  // 屏蔽本次手势触发的 row @click，避免 selectSentence 误清空刚拖出的选区。
  suppressRowClickUntil = Date.now() + 300
  anchorWi = drag.anchor
  const flat = indexedRows.value.flatWords
  const first = flat[drag.anchor]
  if (!first) return
  if (drag.moved) {
    applyWordSpan(drag.anchor, drag.cur, true)
    return
  }
  const nowMs = Date.now()
  const isDbl = Boolean(
    lastWordTap &&
      nowMs - lastWordTap.at < 360 &&
      lastWordTap.sentenceIndex === first.sentenceIndex,
  )
  if (isDbl) {
    lastWordTap = null
    player.selectedIssueId = null
    player.selectTimeRange(first.sentenceStart, first.sentenceEnd)
    player.jumpTo(first.sentenceStart, first.sentenceEnd, first.sentenceIndex)
  } else {
    lastWordTap = { at: nowMs, sentenceIndex: first.sentenceIndex }
    applyWordSpan(drag.anchor, drag.anchor, true)
    player.seek(first.start)
  }
}

function onWordDown(wi: number, ev: PointerEvent) {
  if (ev.button !== 0) return
  ev.preventDefault()
  ev.stopPropagation()
  suppressRowClickUntil = Date.now() + 600
  if (ev.shiftKey && anchorWi != null) {
    applyWordSpan(anchorWi, wi, true)
    return
  }
  dragState.value = { anchor: wi, cur: wi, moved: false }
  window.addEventListener('pointermove', onWindowMove)
  window.addEventListener('pointerup', onWindowUp)
  window.addEventListener('pointercancel', onWindowUp)
}

onUnmounted(detachDragListeners)

watch(() => hitRows.value.values().next().value, (first) => {
  if (first == null || !side.value || dragState.value) return
  const row = side.value.querySelector<HTMLElement>('[data-lyric-index="' + first + '"]')
  if (!row) return
  const listBox = side.value.getBoundingClientRect()
  const rowBox = row.getBoundingClientRect()
  if (rowBox.top < listBox.top || rowBox.bottom > listBox.bottom) {
    side.value.scrollTop += rowBox.top - listBox.top - 6
  }
}, { flush: 'post' })

function statusClass(sourceIndices: number[]) {
  const ranks = { ok: 0, mid: 1, high: 2 }
  let best: 'ok' | 'mid' | 'high' = 'ok'
  for (const i of sourceIndices) {
    const st = song.sentenceStatus(i)
    if (ranks[st] > ranks[best]) best = st
  }
  return best
}

function selectSentence(g: DisplaySentence) {
  if (Date.now() < suppressRowClickUntil) return
  player.selectedIssueId = null
  player.selectedSentence = g.sourceIndices[0] ?? 0
  if (g.end > g.start) {
    player.selectTimeRange(g.start, g.end)
  } else {
    player.clearTimeRange()
  }
  player.jumpTo(g.start, g.end, g.sourceIndices[0])
}

function selectSentenceRange(g: DisplaySentence) {
  player.selectedIssueId = null
  player.selectTimeRange(g.start, g.end)
  player.jumpTo(g.start, g.end, g.sourceIndices[0])
}

function isActive(sourceIndices: number[]) {
  return sourceIndices.includes(player.selectedSentence)
}
</script>

<template>
  <div ref="side" class="side" :class="{ dragging: Boolean(dragState) }">
    <p v-if="!rows.length" class="empty">暂无歌词。</p>
    <p v-else-if="player.timelineSelection && !hitRows.size" class="empty">选区内没有对齐歌词。</p>
    <div
      v-for="s in rows"
      :key="s.sourceIndices.join('-')"
      role="button"
      tabindex="0"
      class="row"
      :data-lyric-index="s.index"
      :class="{ active: !player.timelineSelection && isActive(s.sourceIndices), 'range-hit': hitRows.has(s.index) }"
      title="单击行选整句 · 拖选歌词字块 · Shift 连选"
      @click="selectSentence(s)"
      @dblclick.stop="selectSentenceRange(s)"
      @keydown.enter="selectSentence(s)"
    >
      <span class="dot" :class="statusClass(s.sourceIndices)" />
      <span class="idx">{{ String(s.index + 1).padStart(2, '0') }}</span>
      <span class="txt">
        <template v-for="(tok, i) in indexedRows.byRow.get(s.index) ?? []" :key="i">
          <span
            v-if="tok.wi != null"
            class="w"
            :class="{ hit: isWordHighlighted(tok) }"
            :data-wi="tok.wi"
            @pointerdown="onWordDown(tok.wi, $event)"
            @click.stop
          >{{ tok.text }}</span>
          <template v-else>{{ tok.text }}</template>
        </template>
      </span>
      <span v-if="player.loopOn && isActive(s.sourceIndices)" class="loop-tag">循环</span>
    </div>
  </div>
</template>

<style scoped>
.side { flex: 1; min-height: 0; overflow: auto; padding: 5px 6px; user-select: none; }
.side.dragging { cursor: text; }
.empty { margin: 7px; color: var(--text-dim); font-size: 12px; }
.row {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 7px;
  text-align: left;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 6px 6px;
  margin-bottom: 1px;
  cursor: pointer;
}
.row:hover {
  background: #f6f3ff;
}
.row.active {
  border-color: var(--accent);
  background: #efebff;
}
.row.range-hit {
  align-items: baseline;
  border-color: #cbbff4;
  background: #f3edff;
}
.row.range-hit .txt { white-space: normal; overflow-wrap: anywhere; }
.w {
  display: inline;
  cursor: text;
  border-radius: 2px;
  padding: 0 1px;
}
.w:hover {
  background: #ece5fc;
}
.w.hit {
  color: #332288;
  background: #e0d2fc;
}
.dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--ok);
  flex: none;
}
.dot.high {
  background: var(--danger);
}
.dot.mid {
  background: var(--warn);
}
.idx {
  color: var(--text-dim);
  font-variant-numeric: tabular-nums;
  font-size: 12px;
}
.txt {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  flex: 1;
  min-width: 0;
}
.loop-tag {
  flex: none;
  font-size: 10px;
  color: var(--warn);
}
</style>
