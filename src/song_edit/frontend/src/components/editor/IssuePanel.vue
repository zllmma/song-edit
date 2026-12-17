<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { computed, ref, watch } from 'vue'
import type { Issue, IssueCategory } from '@/api/types'
import {
  CATEGORY_LABEL,
  ISSUE_TYPE_COLOR,
  ISSUE_TYPE_GROUPS,
  ISSUE_TYPE_SHORT,
  PITCH_DOWN_COLOR,
  PITCH_UP_COLOR,
  expandTypeChips,
  issueBucket,
  issueColor,
  issueMatchesChip,
  typeChipLabel,
} from '@/api/types'
import { formatRhythmClock, isRhythmIssue, resolveRhythmDetails, type RhythmIssueDetails } from '@/utils/rhythmIssue'
import { mapIssueTimes } from '@/utils/timeMap'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'

const song = useSongStore()
const player = usePlayerStore()
const analyzing = ref(false)

const filters: Array<IssueCategory | 'all'> = ['all', 'rhythm', 'pitch', 'technique', 'timbre']

const cats: IssueCategory[] = ['rhythm', 'pitch', 'technique', 'timbre']
const busy = computed(() => analyzing.value || song.stage === 'fix')

const PAGE_SIZE = 16
const page = ref(1)

const visible = computed(() =>
  song.issues.filter((i) => {
    if (player.issueCategory !== 'all' && issueBucket(i) !== player.issueCategory) return false
    if (player.issueType !== 'all' && !issueMatchesChip(i, player.issueType)) return false
    return true
  }),
)

const pageCount = computed(() => Math.max(1, Math.ceil(visible.value.length / PAGE_SIZE)))
const paged = computed(() => {
  const p = Math.min(Math.max(1, page.value), pageCount.value)
  const start = (p - 1) * PAGE_SIZE
  return visible.value.slice(start, start + PAGE_SIZE)
})
const pageButtons = computed(() => {
  const n = pageCount.value
  const cur = Math.min(Math.max(1, page.value), n)
  if (n <= 7) return Array.from({ length: n }, (_, i) => i + 1) as Array<number | 'gap'>
  const out: Array<number | 'gap'> = [1]
  const lo = Math.max(2, cur - 1)
  const hi = Math.min(n - 1, cur + 1)
  if (lo > 2) out.push('gap')
  for (let i = lo; i <= hi; i++) out.push(i)
  if (hi < n - 1) out.push('gap')
  out.push(n)
  return out
})

watch([() => player.issueCategory, () => player.issueType], () => {
  page.value = 1
})
watch(
  () => song.songId,
  () => {
    player.issueType = 'all'
  },
)
watch(pageCount, (n) => {
  if (page.value > n) page.value = n
})
watch(
  () => player.selectedIssueId,
  (id) => {
    if (!id) return
    const idx = visible.value.findIndex((i) => i.id === id)
    if (idx < 0) return
    page.value = Math.floor(idx / PAGE_SIZE) + 1
  },
)

const visibleOpen = computed(() => visible.value.filter((i) => !i.fixed && i.fixable))
const visibleFixed = computed(() => visible.value.filter((i) => i.fixed))
const showCategoryQuick = computed(() => player.issueCategory === 'all' && player.issueType === 'all')

const scopeLabel = computed(() => {
  if (player.issueType !== 'all') return typeLabel(player.issueType)
  if (player.issueCategory !== 'all') return catLabel(player.issueCategory)
  return '全部'
})

const typeChips = computed(() => {
  const present = new Set(song.issues.map((i) => i.type))
  const types =
    player.issueCategory === 'all'
      ? Object.keys(ISSUE_TYPE_SHORT).filter((t) => present.has(t))
      : ISSUE_TYPE_GROUPS[player.issueCategory]
  return expandTypeChips(types).filter((chip) => typeCount(chip) > 0)
})

function catCount(v: IssueCategory | 'all') {
  return v === 'all' ? song.issues.length : song.issues.filter((i) => issueBucket(i) === v).length
}

function typeCount(chip: string) {
  return song.issues.filter((i) => {
    if (player.issueCategory !== 'all' && issueBucket(i) !== player.issueCategory) return false
    return issueMatchesChip(i, chip)
  }).length
}

watch(typeChips, (chips) => {
  if (player.issueType !== 'all' && !chips.includes(player.issueType)) {
    player.issueType = 'all'
  }
})

function setCategory(v: IssueCategory | 'all') {
  player.issueCategory = v
  player.issueType = 'all'
  page.value = 1
}

function setType(t: string) {
  player.issueType = player.issueType === t ? 'all' : t
  page.value = 1
}

function goPage(p: number | 'gap') {
  if (p === 'gap') return
  page.value = Math.min(Math.max(1, p), pageCount.value)
}

async function analyze() {
  analyzing.value = true
  try {
    await song.analyze(player.detectMode)
    player.variant = 'orig'
    rebindAudio()
  } catch (e) {
    /* store already wrote song.message */
  } finally {
    analyzing.value = false
  }
}

function locate(id: string) {
  const iss = song.issues.find((i) => i.id === id)
  if (!iss) return
  player.selectedIssueId = id
  const layer = iss.layer || ({ pitch: 'f0', technique: 'f0', timbre: 'mel', rhythm: 'time' }[iss.category] ?? 'f0')
  if (layer === 'f0' && player.viewLayer === 'mel') player.viewLayer = 'both'
  if (layer === 'mel' && player.viewLayer === 'f0') player.viewLayer = 'both'
  const range = mapIssueTimes(
    iss,
    player.variant === 'fixed' ? 'fixed' : 'orig',
    song.song?.sentences,
    song.song?.sentencesFixed,
  )
  player.jumpTo(range.start, range.end, iss.sentenceIndex)
}

function rebindAudio() {
  player.bindAudio(song.audioOrigUrl, song.fixedCount > 0 ? song.audioFixedUrl : null)
}

async function applyFix(ids: string[]) {
  if (!ids.length || busy.value) return
  try {
    await song.fixIssues(ids)
    rebindAudio()
  } catch {
    /* store already wrote song.message */
  }
}

async function applyUnfix(ids: string[]) {
  if (!ids.length || busy.value) return
  try {
    await song.unfixIssues(ids)
    rebindAudio()
    if (song.fixedCount === 0) player.variant = 'orig'
  } catch {
    /* store already wrote song.message */
  }
}

function openIn(cat: IssueCategory) {
  return song.issues.filter((i) => issueBucket(i) === cat && !i.fixed && i.fixable).length
}

function fixedIn(cat: IssueCategory) {
  return song.issues.filter((i) => issueBucket(i) === cat && i.fixed).length
}

function fixOne(id: string) {
  return applyFix([id])
}

function fixVisible() {
  return applyFix(visibleOpen.value.map((i) => i.id))
}

function fixCategory(cat: IssueCategory) {
  return applyFix(song.issues.filter((i) => issueBucket(i) === cat && !i.fixed && i.fixable).map((i) => i.id))
}

function unfixOne(id: string) {
  return applyUnfix([id])
}

function unfixVisible() {
  return applyUnfix(visibleFixed.value.map((i) => i.id))
}

function unfixCategory(cat: IssueCategory) {
  return applyUnfix(song.issues.filter((i) => issueBucket(i) === cat && i.fixed).map((i) => i.id))
}

function catLabel(v: IssueCategory | 'all') {
  return v === 'all' ? '全部' : CATEGORY_LABEL[v]
}

function typeLabel(t: string) {
  return typeChipLabel(t)
}

function typeSwatchStyle(chip: string): Record<string, string> | null {
  if (chip.endsWith(':+')) return { background: PITCH_UP_COLOR }
  if (chip.endsWith(':-')) return { background: PITCH_DOWN_COLOR }
  const c = ISSUE_TYPE_COLOR[chip]
  return c ? { background: c } : null
}

function rhythmInfo(iss: Issue): RhythmIssueDetails | null {
  if (!isRhythmIssue(iss)) return null
  return resolveRhythmDetails(iss, {
    variant: player.variant === 'fixed' ? 'fixed' : 'orig',
    origSentences: song.song?.sentences,
    fixedSentences: song.song?.sentencesFixed,
  })
}
</script>

<template>
  <aside class="panel">
    <div class="chips">
      <span
        class="chip"
        :class="{ active: player.detectMode === 'algorithm' }"
        @click="player.detectMode = 'algorithm'"
      >规则检测</span>
      <span
        class="chip"
        :class="{ active: player.detectMode === 'model' }"
        @click="player.detectMode = 'model'"
      >智能检测</span>
    </div>
    <button class="primary full" :disabled="analyzing || !song.song" @click="analyze">
      {{ analyzing ? '分析中…' : song.analyzed ? '重新分析' : '一键分析' }}
    </button>

    <div v-if="song.rhythmStaleReason" class="stale-tip" role="status">
      ⚠ {{ song.rhythmStaleMessage }}
    </div>

    <div v-if="!song.analyzed" class="empty">
      先选「规则检测」或「智能检测」，再点分析。
    </div>

    <template v-else>
      <div class="chips">
        <span
          v-for="f in filters"
          :key="f"
          class="chip"
          :class="{ active: player.issueCategory === f }"
          @click="setCategory(f)"
        >{{ catLabel(f) }} {{ catCount(f) }}</span>
      </div>
      <div v-if="typeChips.length" class="chips sub">
        <span
          v-for="t in typeChips"
          :key="t"
          class="chip"
          :class="{ active: player.issueType === t }"
          @click="setType(t)"
        ><i v-if="typeSwatchStyle(t)" class="swatch" :style="typeSwatchStyle(t)!" />{{ typeLabel(t) }} {{ typeCount(t) }}</span>
      </div>

      <div v-if="visible.length === 0" class="empty">这一类没有检出问题。</div>
      <div v-else class="list">
        <article
          v-for="iss in paged"
          :key="iss.id"
          class="card"
          :class="{ selected: player.selectedIssueId === iss.id, done: iss.fixed }"
          @click="locate(iss.id)"
        >
          <div class="sev" :style="{ background: iss.fixed ? '#34d399' : issueColor(iss) }" />
          <div class="body">
            <h4>
              {{ displayText(iss.title) }}
              <template v-if="rhythmInfo(iss)">
                <span
                  class="src-tag"
                  :class="rhythmInfo(iss)!.source === 'beat_this_dbn' ? 'beat-this' : 'ioi'"
                >{{ rhythmInfo(iss)!.sourceBadge }}</span>
                <span v-if="rhythmInfo(iss)!.subdivisionBadge" class="sub-tag">
                  {{ rhythmInfo(iss)!.subdivisionBadge }}
                </span>
              </template>
              <span v-if="iss.category === 'rhythm' && iss.meta?.decoding === 'model_argmax'" class="raw-tag">原始判断</span>
            </h4>
            <p>{{ displayText(iss.detail) }}</p>
            <p v-if="rhythmInfo(iss)?.targetStartView != null" class="target-line">
              {{ rhythmInfo(iss)!.isEstimated ? '估计落点' : '建议落点' }}：{{ formatRhythmClock(rhythmInfo(iss)!.targetStartView!) }}
              <span v-if="rhythmInfo(iss)!.targetRemapped && rhythmInfo(iss)!.targetStartOrig != null" class="target-note">
                （原轴 {{ formatRhythmClock(rhythmInfo(iss)!.targetStartOrig!) }}，已随伸缩映射）
              </span>
              <span v-if="!rhythmInfo(iss)!.targetFromMeta" class="target-note">（按偏移回退）</span>
            </p>
            <p v-if="rhythmInfo(iss)?.disclaimer" class="est-note">
              {{ rhythmInfo(iss)!.disclaimer }}
            </p>
            <p class="sug">建议：{{ displayText(iss.suggestion) }}</p>
            <div class="ops">
              <button @click.stop="locate(iss.id)">定位</button>
              <button
                v-if="!iss.fixed"
                class="primary"
                :disabled="busy"
                @click.stop="fixOne(iss.id)"
              >修复</button>
              <button
                v-else
                :disabled="busy"
                @click.stop="unfixOne(iss.id)"
              >撤销</button>
            </div>
          </div>
        </article>
      </div>
      <div v-if="pageCount > 1" class="pager">
        <button class="pg" :disabled="page <= 1" @click="goPage(page - 1)">‹</button>
        <button
          v-for="(p, i) in pageButtons"
          :key="p === 'gap' ? 'gap-' + i : p"
          class="pg"
          :class="{ active: p === page, gap: p === 'gap' }"
          :disabled="p === 'gap'"
          @click="goPage(p)"
        >{{ p === 'gap' ? '…' : p }}</button>
        <button class="pg" :disabled="page >= pageCount" @click="goPage(page + 1)">›</button>
        <span class="pager-meta">{{ page }}/{{ pageCount }} · {{ visible.length }} 条</span>
      </div>

      <div class="footer">
        <div v-if="showCategoryQuick" class="batch">
          <div class="batch-label">按类一键修复</div>
          <div class="quick">
            <button
              v-for="c in cats"
              :key="'fix-' + c"
              class="primary"
              :disabled="busy || openIn(c) === 0"
              @click="fixCategory(c)"
            >修{{ catLabel(c) }} {{ openIn(c) }}</button>
          </div>
          <div class="batch-label">按类一键撤销</div>
          <div class="quick">
            <button
              v-for="c in cats"
              :key="'unfix-' + c"
              :disabled="busy || fixedIn(c) === 0"
              @click="unfixCategory(c)"
            >撤{{ catLabel(c) }} {{ fixedIn(c) }}</button>
          </div>
        </div>
        <button class="gradient full" :disabled="busy || visibleOpen.length === 0" @click="fixVisible">
          一键修复{{ scopeLabel }}（{{ visibleOpen.length }}）
        </button>
        <button class="full" :disabled="busy || visibleFixed.length === 0" @click="unfixVisible">
          撤销{{ scopeLabel }}（{{ visibleFixed.length }}）
        </button>
      </div>
    </template>
  </aside>
</template>

<style scoped>
.panel {
  width: 320px;
  min-width: 320px;
  border-left: 1px solid var(--line);
  background: var(--bg-2);
  display: flex;
  flex-direction: column;
  padding: 12px;
  gap: 10px;
}
.full {
  width: 100%;
}
.empty {
  color: var(--text-dim);
  font-size: 13px;
  line-height: 1.6;
  padding: 8px 4px;
}
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.chips.sub .chip {
  font-size: 11px;
  padding: 2px 8px;
}
.swatch {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-right: 5px;
}
.list {
  flex: 1;
  min-height: 0;
  overflow: auto;
}
.pager {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
}
.pager .pg {
  min-width: 26px;
  padding: 3px 6px;
  font-size: 12px;
  border-radius: 6px;
}
.pager .pg.active {
  border-color: var(--accent);
  color: var(--accent);
  background: rgba(34, 211, 238, 0.08);
}
.pager .pg.gap {
  border-color: transparent;
  background: transparent;
  cursor: default;
  min-width: 18px;
  padding: 3px 2px;
}
.pager-meta {
  margin-left: auto;
  color: var(--text-dim);
  font-size: 11px;
}
.card {
  display: flex;
  background: var(--bg-3);
  border-radius: 10px;
  overflow: hidden;
  cursor: pointer;
  border: 1px solid transparent;
  margin-bottom: 8px;
  flex-shrink: 0;
}
.card.selected {
  border-color: var(--accent);
}
.card.done {
  opacity: 0.55;
}
.sev {
  width: 4px;
  flex: none;
  align-self: stretch;
}
.body {
  flex: 1;
  min-width: 0;
  padding: 8px 10px 10px;
  color: var(--text);
}
h4 {
  font-size: 13px;
  font-weight: 600;
  color: var(--text);
}
.raw-tag {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 10px;
  font-weight: 500;
  color: #fde68a;
  background: rgba(250, 204, 21, 0.15);
  vertical-align: middle;
}
.src-tag,
.sub-tag {
  display: inline-block;
  margin-left: 5px;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 10px;
  font-weight: 600;
  vertical-align: middle;
}
.src-tag.beat-this {
  color: #4c35b8;
  background: #ede9fe;
  border: 1px solid #cfc4f7;
}
.src-tag.ioi {
  color: #92400e;
  background: #fef3c7;
  border: 1px dashed #d97706;
}
.sub-tag {
  color: #475569;
  background: #f1f5f9;
  border: 1px solid #cbd5e1;
}
.stale-tip {
  padding: 6px 8px;
  border-radius: 7px;
  border: 1px dashed #d99b26;
  background: #fffbeb;
  color: #8a4b08;
  font-size: 11px;
  line-height: 1.45;
}
.target-line {
  color: #4a3bb8;
  font-variant-numeric: tabular-nums;
}
.target-note {
  color: var(--text-dim);
  font-size: 11px;
}
.est-note {
  color: #8a4b08;
  font-size: 11px;
}
p {
  color: var(--text-dim);
  font-size: 12px;
  margin-top: 4px;
}
.sug {
  color: #c4b5fd;
}
.ops {
  display: flex;
  gap: 6px;
  margin-top: 8px;
}
.footer {
  margin-top: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.batch {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.batch-label {
  color: var(--text-dim);
  font-size: 11px;
  padding: 2px 2px 0;
}
.quick {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.quick button {
  font-size: 12px;
  padding: 5px 8px;
}
</style>
