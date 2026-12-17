<script setup lang="ts">
import { displayText } from '@/utils/displayText'
import { useRouter } from 'vue-router'
import { computed, onMounted, ref, watch } from 'vue'
import { deleteSong, listSongs, type SongListItem } from '@/api/client'
import { useSongStore } from '@/stores/song'
import { usePlayerStore } from '@/stores/player'
import WorkProgress from '@/components/WorkProgress.vue'

const router = useRouter()
const song = useSongStore()
const player = usePlayerStore()
const dragging = ref(false)
const loading = ref(false)
const bpmText = ref<string | number | null>('')
const timeSignature = ref('4/4')
const history = ref<SongListItem[]>([])
const query = ref('')
const sortKey = ref<'recent' | 'name-az' | 'name-za'>('recent')
const page = ref(1)
const PAGE_SIZE = 8

const filtered = computed(() => {
  const q = query.value.trim().toLowerCase()
  let rows = history.value
  if (q) {
    rows = rows.filter(
      (item) => item.name.toLowerCase().includes(q) || item.id.toLowerCase().includes(q),
    )
  }
  const copy = rows.slice()
  if (sortKey.value === 'name-az') copy.sort((a, b) => a.name.localeCompare(b.name, 'zh-CN'))
  else if (sortKey.value === 'name-za') copy.sort((a, b) => b.name.localeCompare(a.name, 'zh-CN'))
  else copy.sort((a, b) => (b.updated_at || '').localeCompare(a.updated_at || ''))
  return copy
})

const pageCount = computed(() => Math.max(1, Math.ceil(filtered.value.length / PAGE_SIZE)))
const paged = computed(() => {
  const p = Math.min(Math.max(1, page.value), pageCount.value)
  const start = (p - 1) * PAGE_SIZE
  return filtered.value.slice(start, start + PAGE_SIZE)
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

watch([query, sortKey], () => {
  page.value = 1
})
watch(pageCount, (n) => {
  if (page.value > n) page.value = n
})

function goPage(p: number | 'gap') {
  if (p === 'gap') return
  page.value = Math.min(Math.max(1, p), pageCount.value)
}

function parsedBpm(): number | null {
  const raw = bpmText.value
  if (raw === '' || raw === null || raw === undefined) return null
  const n = typeof raw === 'number' ? raw : Number(String(raw).trim())
  if (!Number.isFinite(n) || n <= 0) return null
  return n
}

const meta = computed(() => ({
  bpm: parsedBpm(),
  timeSignature: String(timeSignature.value || '4/4'),
}))

const error = ref('')

function fmtDur(t?: number | null) {
  if (t == null || !Number.isFinite(t)) return '—'
  const m = Math.floor(t / 60)
  const s = Math.round(t % 60)
  return `${m}:${String(s).padStart(2, '0')}`
}

function fmtWhen(iso: string) {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const p = (n: number) => String(n).padStart(2, '0')
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

async function refreshHistory() {
  try {
    history.value = await listSongs()
  } catch {
    history.value = []
  }
}

async function enterEditor() {
  if (!song.song) throw new Error('没有拿到歌曲数据')
  player.resetForSong()
  player.bindAudio(song.audioOrigUrl, song.fixedCount > 0 ? song.audioFixedUrl : null)
  if (song.song.f0Orig) player.fitToF0(song.song.f0Orig.hz)
  player.selectedSentence = 0
  player.viewStart = Math.max(0, (song.song.sentences[0]?.start ?? 0) - 0.4)
  await router.push({ name: 'editor', params: { songId: String(song.songId) } })
}

async function go(file?: File) {
  if (loading.value) return
  if (meta.value.bpm != null && (!Number.isFinite(meta.value.bpm) || meta.value.bpm <= 0)) {
    error.value = 'BPM 请填 40–240，或留空（算法节奏默认 120）'
    return
  }
  error.value = ''
  loading.value = true
  try {
    if (file) await song.loadFromFile(file, meta.value)
    else await song.loadDemo(meta.value)
    if (song.usingBackend && !song.analyzed) {
      try {
        await song.analyze('algorithm')
      } catch {
        // The existing store reports errors. Keep the extracted views available.
      }
    }
    await enterEditor()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
    song.reportError(e, 'upload')
  } finally {
    loading.value = false
  }
}

async function removeSaved(id: string, name: string) {
  if (loading.value) return
  if (!window.confirm(`删除「${name}」？本地特征和音频都会清掉。`)) return
  error.value = ''
  try {
    await deleteSong(id)
    history.value = history.value.filter((item) => item.id !== id)
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  }
}

async function openSaved(id: string) {
  if (loading.value) return
  error.value = ''
  loading.value = true
  try {
    await song.openExisting(id)
    await enterEditor()
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
    song.reportError(e)
  } finally {
    loading.value = false
  }
}

function onDrop(e: DragEvent) {
  dragging.value = false
  const file = e.dataTransfer?.files?.[0]
  if (file) void go(file)
}

function onPick(e: Event) {
  const file = (e.target as HTMLInputElement).files?.[0]
  if (file) void go(file)
}

onMounted(() => {
  void refreshHistory()
})
</script>

<template>
  <div class="upload" @dragover.prevent="dragging = true" @dragleave="dragging = false" @drop.prevent="onDrop">
    <header class="page-head">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
        <span>song-edit-demo</span>
      </div>
      <a v-if="history.length" class="jump" href="#recent-songs">最近处理 <span aria-hidden="true">↓</span></a>
    </header>

    <main>
      <section class="hero" :class="{ dragging }" aria-labelledby="upload-title">
        <div class="hero-art" aria-hidden="true">
          <img src="../assets/studio-ribbon.webp" alt="" fetchpriority="high" />
        </div>
        <div class="hero-copy">
          <p class="eyebrow">歌声编辑工作台</p>
          <h1 id="upload-title">选中一段，<br /><span>细调歌声</span>。</h1>
          <p class="hero-summary">上传歌曲，在一条时间轴上查看音轨、谱面和歌词，选中想修改的片段再试听。</p>

          <div v-if="loading" class="load-card" role="status">
            <WorkProgress
              :progress="song.progress"
              :message="song.message || '正在对齐与提取特征…'"
              :speed="song.uploadSpeed"
              :waiting="song.waitingGpu"
            />
          </div>
          <template v-else>
            <div class="hero-actions">
              <label class="pick">
                <input class="file-input" type="file" accept="audio/*,.wav,.mp3,.flac,.m4a" @change="onPick" />
                <span>选择音频 <span aria-hidden="true">↗</span></span>
              </label>
              <button class="demo" type="button" @click="go()">试听示例 <span aria-hidden="true">▶</span></button>
            </div>
            <p class="file-hint">{{ dragging ? '松开鼠标，上传音频' : '可拖入 WAV、MP3、FLAC 或 M4A' }}</p>
          </template>

          <div class="meta">
            <label>
              <span>BPM</span>
              <input v-model="bpmText" type="number" min="40" max="240" step="0.1" placeholder="默认 120" />
            </label>
            <label>
              <span>拍号</span>
              <select v-model="timeSignature">
                <option value="4/4">4/4</option>
                <option value="3/4">3/4</option>
                <option value="2/4">2/4</option>
                <option value="6/8">6/8</option>
                <option value="12/8">12/8</option>
              </select>
            </label>
          </div>
          <p v-if="error" class="err" role="alert">{{ displayText(error) }}</p>
        </div>
      </section>

      <section v-if="history.length" id="recent-songs" class="history">
        <h2>最近处理过</h2>
        <p class="hint">点开直接进编辑器，不用重新提取 F0 / 歌词。</p>
        <div class="lib-bar">
          <input v-model="query" type="search" placeholder="搜索歌名或编号" aria-label="搜索已保存的歌曲" />
          <select v-model="sortKey" aria-label="歌曲排序">
            <option value="recent">最近更新</option>
            <option value="name-az">名字 A–Z</option>
            <option value="name-za">名字 Z–A</option>
          </select>
        </div>
        <p v-if="!filtered.length" class="empty">没有匹配的歌曲</p>
        <div v-for="item in paged" :key="item.id" class="hist">
          <button class="hist-open" :disabled="loading" @click="openSaved(item.id)">
            <strong>{{ item.name }}</strong>
            <span>
              {{ fmtDur(item.duration) }}
              · {{ item.analyzed ? `已分析 ${item.issue_count} 项` : '尚未分析' }}
              · {{ fmtWhen(item.updated_at) }}
            </span>
          </button>
          <button class="hist-del" :disabled="loading" @click="removeSaved(item.id, item.name)">删除</button>
        </div>
        <div v-if="pageCount > 1" class="pager">
          <button class="pg" :disabled="page <= 1" @click="goPage(page - 1)">‹</button>
          <button
            v-for="(p, i) in pageButtons"
            :key="i"
            class="pg"
            :class="{ active: p === page, gap: p === 'gap' }"
            :disabled="p === 'gap'"
            @click="goPage(p)"
          >
            {{ p === 'gap' ? '…' : p }}
          </button>
          <button class="pg" :disabled="page >= pageCount" @click="goPage(page + 1)">›</button>
          <span class="pager-meta">{{ page }}/{{ pageCount }} · {{ filtered.length }} 首</span>
        </div>
      </section>
    </main>
  </div>
</template>

<style scoped>
.upload {
  min-height: 100%;
  padding: 0 clamp(16px, 4vw, 72px) 60px;
  background: radial-gradient(ellipse at 75% 0%, #ece9ff 0%, #f7f6fd 49%, #fbfaff 82%);
}
.page-head {
  max-width: 1280px;
  min-height: 73px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
}
.brand { display: flex; gap: 10px; align-items: center; color: var(--text); font-size: 16px; font-weight: 750; letter-spacing: -.025em; }
.jump { color: var(--text-dim); font-size: 13px; text-decoration: none; padding: 6px 2px; }
.jump:hover { color: var(--accent-hover); }
.jump span { margin-left: 4px; }
main { max-width: 1280px; margin: 0 auto; }
.hero {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  min-height: 493px;
  display: flex;
  align-items: center;
  border: 1px solid #dfdaf8;
  border-radius: 28px;
  background: linear-gradient(115deg, #f8f6ff, #f2efff 53%, #ebe8ff);
  box-shadow: 0 18px 65px #39316d12;
}
.hero.dragging { outline: 2px dashed var(--accent); outline-offset: -5px; }
.hero-copy { position: relative; width: 57%; min-width: 0; padding: 38px 0 40px clamp(24px, 5.8vw, 88px); }
.eyebrow { font-size: 13px; color: var(--accent-ink); font-weight: 650; letter-spacing: .04em; margin-bottom: 13px; }
h1 {
  color: #12152b;
  font-weight: 800;
  font-size: clamp(45px, 5.15vw, 78px);
  letter-spacing: -.06em;
  line-height: 1.12;
}
h1 span {
  color: #5543d1;
  background: linear-gradient(100deg, #7142d6 10%, #444fe1 96%);
  background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-summary { color: var(--text-dim); font-size: 15px; max-width: 24em; margin: 17px 0 23px; }
.hero-actions { display: flex; align-items: center; flex-wrap: wrap; gap: 9px; }
.pick, .demo {
  position: relative; display: inline-flex; align-items: center; gap: 8px; padding: 0 16px;
  min-height: 43px; border: 1px solid var(--line-strong); border-radius: 999px;
  font-size: 13px; font-weight: 650; white-space: nowrap;
}
.pick { background: #171a32; border-color: #171a32; color: #fff; cursor: pointer; }
.pick:hover { background: #333564; border-color: #333564; }
.pick:focus-within { outline: 2px solid var(--accent); outline-offset: 3px; }
.file-input { position: absolute; width: 1px; height: 1px; opacity: 0; clip-path: inset(50%); }
.pick span span { margin-left: 7px; }
.demo { background: #ffffff78; }
.demo span { color: #5646ba; font-size: 10px; }
.file-hint { font-size: 11px; color: var(--text-dim); margin-top: 8px; }
.hero-art {
  position: absolute; z-index: -1; top: 0; right: 0; bottom: 0; width: 59%;
  background: radial-gradient(ellipse at 70% 45%, #c6cafa 0%, #e2dcff 46%, #f3efff00 72%);
  pointer-events: none;
}
.hero-art img {
  width: 100%; height: 100%; object-fit: cover; object-position: 58% 52%;
  mask-image: linear-gradient(90deg, transparent 0%, #000 27%);
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 27%);
}
.meta { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 22px; }
.meta label { display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--text-dim); }
.meta input, .meta select, .lib-bar input, .lib-bar select {
  height: 34px; border: 1px solid var(--line); border-radius: 8px; color: var(--text);
  background: #ffffffdd; padding: 0 9px; min-width: 0;
}
.meta input { width: 92px; }
.load-card {
  width: min(95%, 390px); min-height: 71px; display: grid; align-items: center; padding: 9px 13px;
  border: 1px solid var(--line); border-radius: 10px; background: #fffffff0;
}
.err { color: var(--danger); margin-top: 11px; font-size: 13px; }
.history { margin-top: 29px; padding: 0 4px; scroll-margin-top: 20px; }
.history h2 { font-size: 22px; margin-bottom: 4px; letter-spacing: -.02em; }
.hint { color: var(--text-dim); font-size: 13px; }
.lib-bar { display: grid; grid-template-columns: minmax(0, 1fr) 125px; gap: 8px; max-width: 465px; margin: 12px 0 8px; }
.lib-bar input, .lib-bar select { height: 37px; font-size: 13px; }
.empty { color: var(--text-dim); font-size: 13px; margin: 12px 0 0; }
.pager { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 14px; }
.pager .pg { min-width: 29px; padding: 4px 7px; font-size: 12px; border-radius: 7px; }
.pager .pg.active { border-color: var(--line-strong); color: var(--accent-ink); background: var(--surface-tint); }
.pager .pg.gap { border-color: transparent; background: transparent; cursor: default; min-width: 18px; padding: 3px 2px; }
.pager-meta { margin-left: auto; color: var(--text-dim); font-size: 11px; }
.hist {
  display: flex; align-items: center; gap: 8px; margin-top: 8px; padding: 4px 7px 4px 14px;
  border-radius: 11px; border: 1px solid var(--line); background: white;
}
.hist:hover { border-color: var(--line-strong); }
.hist-open {
  flex: 1; min-width: 0; display: flex; flex-direction: column; align-items: flex-start;
  gap: 4px; text-align: left; background: transparent; border: 0; padding: 8px 0;
}
.hist-open strong { overflow-wrap: anywhere; }
.hist-open span { color: var(--text-dim); font-size: 12px; }
.hist-del { flex: none; background: transparent; color: var(--danger); padding: 5px 9px; font-size: 12px; }
.hist-del:hover:not(:disabled) { border-color: #d9a0ae; color: var(--danger); }
@media (max-width: 800px) {
  .hero { min-height: 440px; }
  .hero-copy { width: 65%; padding-left: 24px; }
  .hero-art { width: 57%; opacity: .72; }
}
@media (max-width: 560px) {
  .page-head { min-height: 62px; }
  .hero { min-height: 0; border-radius: 19px; }
  .hero-copy { width: 100%; padding: 30px 17px 24px; }
  h1 { font-size: clamp(38px, 11vw, 50px); }
  .hero-summary { font-size: 14px; max-width: 20em; }
  .hero-art { width: 71%; top: 0; height: 54%; opacity: .36; }
  .hero-art img { object-position: 73% 50%; }
}
</style>
