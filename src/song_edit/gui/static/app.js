'use strict';

/* song-edit 前端：单文件原生 JS，没有构建步骤，也不依赖任何 CDN 资源。
 *
 * 数据流：
 *   打开音频 -> POST /api/probe 拿时长 + 全曲波形包络 -> 画 overview
 *   拖选区   -> POST /api/peaks 拿该段高分辨率包络     -> 画 detail
 *   提交编辑 -> POST /api/jobs -> SSE /api/jobs/{id}/events 推进度和日志
 *
 * 语义校验（区间 2–15 秒、句子数一致、音符个数）全部由后端 / CLI 再判一遍，
 * 这里只做前置提示，不重复实现规则。
 */

const $ = (id) => document.getElementById(id);

const state = {
  path: null,
  duration: 0,
  info: null,
  peaks: { min: [], max: [] },
  detailPeaks: null,
  sel: { start: 0, end: 0, active: false },
  drag: null,
  job: null,          // { id, source: EventSource }
  running: false,
  melody: null,       // dry-run 的 manifest
  slotPitches: [],
  suggestingPitch: false,
  mode: 'notes',
  last: null,         // { kind, result }
  tab: 'lyric',
  sourceMix: null,     // 从「打开整首歌 → 分离」走过来时记住原曲，混音默认填它
  separatedDir: null,  // 那次分离的产出目录，用来判断当前文件还是不是同一路
  history: [],         // 打开过的文件，给「← 返回」用

  ai: null,            // /api/agent/info 的结果（有没有 key）
  aiHistory: [],       // 回给模型的纯文本对话
  aiKey: null,         // 上面那串对话属于哪个 (文件, 区间)，换了就重开
  aiPending: null,     // 正在显示的工具气泡
  aiRunning: false,
};

const audio = new Audio();
audio.preload = 'auto';
let stopAt = null;
let rafId = null;

/* ------------------------------------------------------------------ */
/* 小工具                                                              */
/* ------------------------------------------------------------------ */
async function api(url, opts = {}) {
  const headers = Object.assign({ 'Content-Type': 'application/json' }, opts.headers || {});
  const resp = await fetch(url, Object.assign({}, opts, { headers }));
  if (!resp.ok) {
    let msg = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body && body.detail) {
        msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch (_) { /* 不是 JSON 就算了 */ }

    // FastAPI 的路由是启动时固定的：改了后端但没重启，前端刷新能拿到新
    // JS、却打到一个不存在的端点，只会看到干巴巴的 Not Found。
    if (resp.status === 404 && url.startsWith('/api/')) {
      msg += '\n（这个接口在后端不存在——如果刚更新过代码，重启 song-edit gui 再试）';
    }
    throw new Error(msg);
  }
  const ct = resp.headers.get('content-type') || '';
  return ct.includes('application/json') ? resp.json() : resp.text();
}

function toast(message, kind = '') {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.textContent = message;
  $('toasts').appendChild(el);
  setTimeout(() => {
    el.style.transition = 'opacity .25s';
    el.style.opacity = '0';
    setTimeout(() => el.remove(), 260);
  }, kind === 'err' ? 7000 : 3800);
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));

const fmtSec = (t) => (Math.round(t * 100) / 100).toFixed(2);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function median(values) {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/* ------------------------------------------------------------------ */
/* 画布                                                                */
/* ------------------------------------------------------------------ */
function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth;
  const h = cv.clientHeight;
  const ctx = cv.getContext('2d');

  // 面板还没展开时 clientWidth/Height 是 0。这时候千万别把 canvas 的 width/
  // height 属性写成 0——元素尺寸会跟着属性塌掉，等面板显示出来也恢复不了。
  if (w > 0 && h > 0 &&
      (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr))) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** 波形包络。按像素列聚合，一列一个矩形，放大缩小都不会有缝。 */
function drawWave(cv, mins, maxs) {
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = '#222831';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid + 0.5);
  ctx.lineTo(w, mid + 0.5);
  ctx.stroke();

  const n = mins.length;
  if (!n) return;

  const cols = Math.max(1, Math.ceil(w));
  const amp = mid - 3;
  ctx.fillStyle = '#689de9';
  for (let x = 0; x < cols; x++) {
    const a = Math.floor((x * n) / cols);
    let b = Math.floor(((x + 1) * n) / cols);
    if (b <= a) b = a + 1;
    if (a >= n) break;
    let lo = 0;
    let hi = 0;
    for (let i = a; i < Math.min(b, n); i++) {
      if (mins[i] < lo) lo = mins[i];
      if (maxs[i] > hi) hi = maxs[i];
    }
    const y0 = mid - hi * amp;
    const y1 = mid - lo * amp;
    at(x, y0, Math.max(1, y1 - y0));
  }
  function at(x, y, height) {
    ctx.fillRect(x, y, 1, height);
  }
}

/** 正在播的就是当前打开的文件吗？换文件或暂停时播放头就不该出现。 */
function isPlayingCurrent() {
  return Boolean(audio.dataset.path) &&
    audio.dataset.path === state.path &&
    !audio.paused;
}

function drawOverlay() {
  drawOverviewOverlay();
  drawDetailOverlay();
}

/** 画播放头。1px 的线在这种几十像素高的画布上几乎看不见，
 *  所以给 2px + 一点发光，顶部再加个小三角指明"这会儿在这里"。 */
function paintPlayhead(ctx, x, h, shadeTo = null) {
  if (shadeTo !== null) {
    ctx.fillStyle = 'rgba(127, 211, 255, .14)';
    ctx.fillRect(0, 0, shadeTo, h);
  }

  ctx.save();
  ctx.strokeStyle = '#8fe0ff';
  ctx.lineWidth = 2;
  ctx.shadowColor = 'rgba(127, 211, 255, .85)';
  ctx.shadowBlur = 8;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, h);
  ctx.stroke();
  ctx.restore();

  // 顶部小三角：横线本身在波形里容易被吞掉，尖头朝下更好认
  ctx.fillStyle = '#8fe0ff';
  ctx.beginPath();
  ctx.moveTo(x - 5, 0);
  ctx.lineTo(x + 5, 0);
  ctx.lineTo(x, 8);
  ctx.closePath();
  ctx.fill();
}

function drawOverviewOverlay() {
  const { ctx, w, h } = fitCanvas($('overview-overlay'));
  ctx.clearRect(0, 0, w, h);
  if (!state.duration) return;

  if (state.sel.active) {
    const x0 = (state.sel.start / state.duration) * w;
    const x1 = (state.sel.end / state.duration) * w;
    const bad = !selValid();
    ctx.fillStyle = bad ? 'rgba(255,107,107,.12)' : 'rgba(255,180,84,.13)';
    ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
    ctx.fillStyle = bad ? '#ff6b6b' : '#ffb454';
    ctx.fillRect(x0 - 1, 0, 2, h);
    ctx.fillRect(x1 - 1, 0, 2, h);
  }

  if (isPlayingCurrent()) {
    paintPlayhead(ctx, (audio.currentTime / state.duration) * w, h);
  }
}

/** 选区细节那条：坐标轴是 [sel.start, sel.end]，不是整首歌。 */
function drawDetailOverlay() {
  const { ctx, w, h } = fitCanvas($('detail-overlay'));
  ctx.clearRect(0, 0, w, h);
  if (!state.sel.active || !isPlayingCurrent()) return;

  const span = state.sel.end - state.sel.start;
  if (span <= 0.02) return;

  const t = audio.currentTime;
  if (t < state.sel.start || t > state.sel.end) return;

  const x = ((t - state.sel.start) / span) * w;
  paintPlayhead(ctx, x, h, x);
}

/* ------------------------------------------------------------------ */
/* 选区                                                                */
/* ------------------------------------------------------------------ */
function selLength() {
  return state.sel.end - state.sel.start;
}

/** 区间是否符合生成条件（2–15 秒）。只影响「生成」，不影响播放。 */
function selValid() {
  if (!state.path || !state.sel.active) return false;
  const len = selLength();
  return len >= 2 && len <= 15;
}

/** 有没有一段可以听的选区。超长区间照样能播、能看波形细节。 */
function hasSelection() {
  return Boolean(state.path) && state.sel.active && selLength() > 0.02;
}

function updateSelInfo() {
  const el = $('selinfo');
  if (!state.sel.active) {
    el.textContent = '未选区';
    el.className = '';
    $('detail-range').textContent = '';
    return;
  }
  const len = selLength();
  const ok = len >= 2 && len <= 15;
  let note = '✓';
  if (len < 2) note = `✖ 还差 ${fmtSec(2 - len)} s 才够 2 s`;
  else if (len > 15) note = `✖ 多出 ${fmtSec(len - 15)} s（上限 15 s）`;
  el.textContent = `${fmtSec(len)} s  ${note}`;
  el.className = ok ? 'ok' : 'bad';
  $('detail-range').textContent = `${fmtSec(state.sel.start)} – ${fmtSec(state.sel.end)} s`;
  updateButtons();
}

/** 把选区写回输入框。只在拖动/程序改选区时调；用户正在输入时不要调，否则光标会跳。 */
function syncInputs() {
  const startEl = $('sel-start');
  const endEl = $('sel-end');
  if (document.activeElement === startEl || document.activeElement === endEl) return;
  if (!state.sel.active) {
    startEl.value = '';
    endEl.value = '';
    return;
  }
  startEl.value = fmtSec(state.sel.start);
  endEl.value = fmtSec(state.sel.end);
}

/** 把选区两端贴到真正发声的地方。中间不动，只收两头。 */
async function trimSelection() {
  if (!hasSelection()) return;
  const btn = $('btn-trim');
  btn.disabled = true;
  btn.textContent = '计算中…';
  try {
    const data = await api('/api/trim', {
      method: 'POST',
      body: JSON.stringify({
        path: state.path,
        start: state.sel.start,
        end: state.sel.end,
        threshold_db: parseFloat($('trim-threshold').value),
      }),
    });

    state.sel.start = data.start;
    state.sel.end = data.end;
    state.sel.active = true;

    drawOverlay();
    updateSelInfo();
    syncInputs();
    refreshDetail();
    invalidateMelody();

    const head = data.removed_head;
    const tail = data.removed_tail;
    const left = Math.max(data.residual_head || 0, data.residual_tail || 0);

    if (head < 0.005 && tail < 0.005) {
      toast('两端本来就没有静音');
    } else if (data.duration < 2) {
      toast(`去完只剩 ${data.duration.toFixed(2)}s，短于 2s 下限`, 'err');
    } else if (left > 0.15) {
      // 到边界了还剩一截：多半是底噪还在阈值之上，提示换严格档
      toast(
        `去掉了 ${head.toFixed(2)}s / ${tail.toFixed(2)}s，` +
        `但两端还各剩 ${(data.residual_head || 0).toFixed(2)}s / ` +
        `${(data.residual_tail || 0).toFixed(2)}s 没裁掉，可以换「严格 −32」再试`,
        'err',
      );
    } else {
      toast(`去掉开头 ${head.toFixed(2)}s、结尾 ${tail.toFixed(2)}s`, 'ok');
    }
  } catch (err) {
    toast(err.message, 'err');
  } finally {
    btn.disabled = !hasSelection();
    btn.textContent = '去首尾静音';
  }
}

/** 微调选区的一个端点。50ms 一档，按毫秒取整避免连点累积浮点误差。 */
function nudgeSelection(side, delta) {
  if (!hasSelection()) return false;
  const round3 = (v) => Math.round(v * 1000) / 1000;

  if (side === 'start') {
    const next = round3(state.sel.start + delta);
    state.sel.start = clamp(next, 0, state.sel.end - 0.02);
  } else {
    const next = round3(state.sel.end + delta);
    state.sel.end = clamp(next, state.sel.start + 0.02, state.duration);
  }
  return true;
}

/** 输入框 -> 选区。只填一头时用另一头兜底，不用两个都填完才生效。 */
function applyTimeInputs() {
  if (!state.duration) return;
  const rawStart = parseFloat($('sel-start').value);
  const rawEnd = parseFloat($('sel-end').value);

  // 两个框都清空时什么都别做，否则会凭空冒出一个 0–5 秒的选区
  if (!Number.isFinite(rawStart) && !Number.isFinite(rawEnd)) return;

  const a = clamp(
    Number.isFinite(rawStart) ? rawStart : (state.sel.active ? state.sel.start : 0),
    0, state.duration,
  );

  // 只填了一头时给另一头兜个默认值。注意默认终点要基于刚填的起点算，
  // 否则「先填起点 69.66」会得到一个反过来的 5–69.66。
  let b;
  if (Number.isFinite(rawEnd)) b = clamp(rawEnd, 0, state.duration);
  else if (state.sel.active) b = state.sel.end;
  else b = Math.min(state.duration, a + 5);

  const start = Math.min(a, b);
  const end = Math.max(a, b);
  if (end - start < 0.02) return;

  state.sel.start = start;
  state.sel.end = end;
  state.sel.active = true;

  drawOverlay();
  updateSelInfo();
  refreshDetail();
  invalidateMelody();
}

function setTab(name) {
  state.tab = name;
  document.querySelectorAll('.tabs button').forEach((btn) => {
    const active = btn.dataset.tab === name;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
  $('tab-lyric').hidden = name !== 'lyric';
  $('tab-melody').hidden = name !== 'melody';
  // 隐藏的容器尺寸是 0，切回来得等布局完成再画
  if (name === 'melody') setTimeout(drawRoll, 0);
}

function updateButtons() {
  const selected = hasSelection();
  const ready = selValid() && !state.running;
  $('wave-empty').hidden = Boolean(state.path);
  $('selinfo').hidden = !state.path;
  $('selection-detail').hidden = !selected;
  $('selection-tools').hidden = !state.path;
  $('btn-cancel').hidden = !state.running;
  $('editor-selection').textContent = selValid()
    ? $('detail-range').textContent
    : '先选择 2–15 秒的人声片段';
  $('btn-edit').disabled = !ready;
  $('btn-analyze').disabled = !ready;
  $('btn-melody').disabled = !(ready && state.melody);
  updatePitchSuggestionButton(ready);
  $('btn-play').disabled = !selected;
  $('btn-back').disabled = state.history.length === 0;
  $('btn-download').disabled = !state.path;
  document.querySelectorAll('.transport .nudge').forEach((btn) => {
    btn.disabled = !selected;
  });
  $('btn-trim').disabled = !selected;
  $('btn-asr').disabled = !(selValid() && !state.running);
  $('btn-play-all').disabled = !state.path;
  $('btn-stop').disabled = !state.path;

  // 指令框：得先选好区间，而且服务端配了 key。生成任务在跑时不收新指令，
  // 免得两个人都去抢同一个任务队列。
  const aiReady = Boolean(state.ai && state.ai.available)
    && ready && !state.aiRunning;
  $('ai-input').disabled = !aiReady;
  $('ai-send').disabled = !aiReady;
}

function bindSelection() {
  const cv = $('overview-overlay');

  const timeAt = (ev) => {
    const rect = cv.getBoundingClientRect();
    const ratio = (ev.clientX - rect.left) / Math.max(1, rect.width);
    return Math.max(0, Math.min(state.duration, ratio * state.duration));
  };

  cv.addEventListener('pointerdown', (ev) => {
    if (!state.duration) return;
    ev.preventDefault();
    cv.setPointerCapture(ev.pointerId);

    const rect = cv.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const xs = (state.sel.start / state.duration) * rect.width;
    const xe = (state.sel.end / state.duration) * rect.width;
    const t = timeAt(ev);

    if (state.sel.active && Math.abs(x - xs) <= 7) {
      state.drag = 'start';
    } else if (state.sel.active && Math.abs(x - xe) <= 7) {
      state.drag = 'end';
    } else {
      // 空白处按下就是拉一段新的
      state.drag = 'end';
      state.sel.start = t;
      state.sel.end = Math.min(state.duration, t + 0.02);
      state.sel.active = true;
      invalidateMelody();
    }
    drawOverlay();
    updateSelInfo();
    syncInputs();
  }, { passive: false });

  cv.addEventListener('pointermove', (ev) => {
    if (!state.drag) return;
    const t = timeAt(ev);
    if (state.drag === 'start') {
      state.sel.start = Math.min(t, state.sel.end - 0.02);
    } else {
      state.sel.end = Math.max(t, state.sel.start + 0.02);
    }
    drawOverlay();
    updateSelInfo();
    syncInputs();
  });

  const finish = (ev) => {
    if (!state.drag) return;
    state.drag = null;
    try { cv.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
    invalidateMelody();
    refreshDetail();
    updateButtons();
    syncInputs();
  };
  cv.addEventListener('pointerup', finish);
  cv.addEventListener('pointercancel', finish);
}

let detailTimer = null;
function refreshDetail() {
  clearTimeout(detailTimer);
  state.detailPeaks = null;
  drawWave($('detail'), [], []);
  if (!hasSelection()) return;
  const { path, sel: { start, end } } = state;
  const isCurrent = () => state.path === path && state.sel.start === start && state.sel.end === end;
  detailTimer = setTimeout(async () => {
    try {
      const data = await api('/api/peaks', {
        method: 'POST',
        body: JSON.stringify({ path, start, end, n: 1800 }),
      });
      if (isCurrent()) {
        state.detailPeaks = data;
        drawWave($('detail'), data.min, data.max);
      }
    } catch (err) {
      if (isCurrent()) toast(err.message, 'err');
    }
  }, 160);
}

/* ------------------------------------------------------------------ */
/* 打开文件                                                            */
/* ------------------------------------------------------------------ */
/**
 * 载入一个文件到波形区。
 *
 * opts.keepSelection  新文件时长和原来一致时保留选区（编辑完接着调很常见）
 * opts.pushHistory    记进「← 返回」的历史栈
 * opts.fromResult     这是流水线的产物，不要因此清掉记住的原曲路径
 */
async function openFile(path, opts = {}) {
  if (!path) return;
  const { keepSelection = false, pushHistory = true, fromResult = false } = opts;
  const prev = { path: state.path, sel: { ...state.sel }, duration: state.duration };

  const btn = $('btn-open');
  const original = btn.textContent;
  btn.disabled = true;
  btn.textContent = '读取中…';
  try {
    const data = await api('/api/probe', {
      method: 'POST',
      body: JSON.stringify({ path, n: 2400 }),
    });

    stopPlayback();

    if (pushHistory && prev.path && prev.path !== data.path) {
      state.history.push(prev.path);
      if (state.history.length > 20) state.history.shift();
    }

    state.path = data.path;
    state.duration = data.duration_s;
    state.info = data;
    state.peaks = data.peaks;
    state.detailPeaks = null;
    state.sel = { start: 0, end: 0, active: false };
    invalidateMelody();

    $('path').value = data.path;
    $('path').title = data.path;
    $('sel-start').max = data.duration_s;
    $('sel-end').max = data.duration_s;
    $('fmeta').textContent =
      `${data.duration_s.toFixed(1)}s · ${(data.sample_rate / 1000).toFixed(1)}kHz · ` +
      `${data.channels}ch · ${data.peak_dbfs} dBFS`;

    drawWave($('overview'), data.peaks.min, data.peaks.max);
    drawWave($('detail'), [], []);
    drawOverlay();

    // 短文件直接全选，省一步操作
    if (data.duration_s >= 2 && data.duration_s <= 15) {
      state.sel = { start: 0, end: data.duration_s, active: true };
      drawOverlay();
      refreshDetail();
    }

    // 编辑结果和原文件等长，把选区还回去，方便原地再调一次或者 A/B
    if (keepSelection && prev.sel.active &&
        Math.abs(prev.duration - data.duration_s) < 0.05) {
      state.sel = prev.sel;
      drawOverlay();
      refreshDetail();
    }
    // 编辑产物沿用同一个原曲；只有用户自己换了别的文件才需要忘记
    if (!fromResult && state.separatedDir &&
        !data.path.startsWith(state.separatedDir + '/')) {
      state.separatedDir = null;
      state.sourceMix = null;
    }

    updateSelInfo();
    syncInputs();
    updateButtons();
    refreshGpus();
  } catch (err) {
    toast(err.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = original;
  }
}

function invalidateMelody() {
  state.melody = null;
  state.slotPitches = [];
  $('melody-editor').hidden = true;
  $('melody-info').innerHTML = '';
  updateButtons();
}

/* ------------------------------------------------------------------ */
/* 播放                                                                */
/* ------------------------------------------------------------------ */
function mediaUrl(path) {
  return '/api/media?path=' + encodeURIComponent(path);
}

function ensureAudio(path) {
  if (audio.dataset.path !== path) {
    audio.dataset.path = path;
    audio.src = mediaUrl(path);
    audio.load();
  }
}

/** 把服务器上的音频存到本地。走的是 /api/media 的 attachment 模式。 */
function downloadFile(path) {
  if (!path) return;
  const name = String(path).split('/').pop() || 'audio.wav';
  const link = document.createElement('a');
  link.href = mediaUrl(path) + '&download=1';
  link.download = name;          // 同源时浏览器优先用这个名字
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  link.remove();
  toast(`开始下载 ${name}`, 'ok');
}

function stopPlayback() {
  audio.pause();
  stopAt = null;
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;
  drawOverlay();
}

function playFrom(path, start, end) {
  if (!path) return;
  ensureAudio(path);
  stopAt = end;

  const go = () => {
    try {
      audio.currentTime = Math.max(0, start);
    } catch (_) { /* 有些浏览器在没 metadata 时会抛 */ }
    audio.play().then(tick).catch((err) => toast('播放失败：' + err.message, 'err'));
  };

  if (audio.readyState >= 1) go();
  else audio.addEventListener('loadedmetadata', go, { once: true });
}

function tick() {
  if (rafId) cancelAnimationFrame(rafId);
  const step = () => {
    drawOverlay();
    $('posinfo').textContent = fmtSec(audio.currentTime) + ' s';
    if (stopAt != null && audio.currentTime >= stopAt) {
      stopPlayback();
      return;
    }
    if (audio.paused) {
      drawOverlay();
      return;
    }
    rafId = requestAnimationFrame(step);
  };
  rafId = requestAnimationFrame(step);
}

/* ------------------------------------------------------------------ */
/* 任务                                                                */
/* ------------------------------------------------------------------ */
function clearLog() {
  $('log').textContent = '';
}

function appendLog(entries) {
  const box = $('log');
  const frag = document.createDocumentFragment();
  for (const e of entries) {
    const div = document.createElement('div');
    if (e.stream === 'system') div.className = 'sys';
    else if (/^[✖❌]|error|Error|Traceback/.test(e.text)) div.className = 'err';
    div.textContent = `${e.t.toFixed(1)}s  ${e.text}`;
    frag.appendChild(div);
  }
  box.appendChild(frag);
  while (box.childElementCount > 600) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

/** 任务头：状态 + 当前阶段 + 已用时间。
 *
 * 这里刻意不放进度条：模型那一段（占全程 90%）内部没有中间输出，画出来的
 * 百分比只能是按时间硬爬的，看着准其实不准。阶段文字和秒表才是真信息。
 */
function renderJobHead(snap) {
  const names = { queued: '排队中', running: '运行中', done: '完成', failed: '失败', cancelled: '已取消' };
  const stage = $('job-stage');
  stage.className = 'job-stage ' + (snap.status || '');
  stage.innerHTML = `<b>${esc(names[snap.status] || snap.status)}</b> · ${esc(snap.stage || '')}`;
  $('job-elapsed').textContent = snap.elapsed_s ? `已用 ${snap.elapsed_s.toFixed(1)} s` : '';
}

async function submitJob(kind, params) {
  if (state.job && state.job.source) state.job.source.close();
  if (params.gpu == null) delete params.gpu;

  clearLog();
  state.running = true;
  $('btn-cancel').disabled = false;
  updateButtons();
  renderJobHead({ status: 'queued', stage: '提交中', elapsed_s: 0 });

  let job;
  try {
    job = await api('/api/jobs', {
      method: 'POST',
      body: JSON.stringify({ kind, params }),
    });
  } catch (err) {
    state.running = false;
    $('btn-cancel').disabled = true;
    updateButtons();
    renderJobHead({ status: 'failed', stage: err.message, elapsed_s: 0 });
    toast(err.message, 'err');
    return;
  }

  state.job = { id: job.id, source: null };
  state.cursor = 0;
  attachEvents(job.id, 0);
}

/** 连 SSE。断线但任务还在跑时用当前游标重连，避免日志从头再放一遍。 */
function attachEvents(jobId, since) {
  const source = new EventSource(`/api/jobs/${jobId}/events?since=${since}`);
  if (state.job && state.job.id === jobId) state.job.source = source;

  source.onmessage = (ev) => {
    let snap;
    try { snap = JSON.parse(ev.data); } catch (_) { return; }
    renderJobHead(snap);
    if (snap.log && snap.log.length) appendLog(snap.log);
    state.cursor = snap.next_seq;
    if (snap.status === 'done' || snap.status === 'failed' || snap.status === 'cancelled') {
      source.close();
      finishJob(snap);
    }
  };

  source.onerror = () => {
    source.close();
    if (state.running && state.job && state.job.id === jobId) {
      setTimeout(() => attachEvents(jobId, state.cursor || 0), 600);
    }
  };
}

function finishJob(snap) {
  state.running = false;
  $('btn-cancel').disabled = true;
  updateButtons();

  if (snap.status === 'failed') {
    $('job-details').open = true;
    // 退出码本身没信息量，把日志里最后一条 ✖ 捞出来
    const lastError = [...(snap.log || [])].reverse()
      .find((e) => /^[✖❌]/.test(e.text));
    toast('任务失败：' + (lastError ? lastError.text.replace(/^[✖❌]\s*/, '') : (snap.error || '看日志')), 'err');
    return;
  }
  if (snap.status === 'cancelled') {
    toast('已取消');
    return;
  }

  const result = snap.result;
  if (!result) {
    toast('完成了，但没有结构化结果（看日志）');
    return;
  }

  if (snap.kind === 'melody') {
    if (result.dry_run) onAnalyzed(result);
    else showMelodyResult(result);
  } else if (snap.kind === 'edit') {
    showEditResult(result);
  } else if (snap.kind === 'mix') {
    showMixResult(result);
  } else if (snap.kind === 'asr') {
    fillTranscript(result);
  } else if (snap.kind === 'separate') {
    showSeparateResult(snap);
  }
}

/* ------------------------------------------------------------------ */
/* 结果卡片                                                            */
/* ------------------------------------------------------------------ */
function card(title, html) {
  const el = document.createElement('div');
  el.className = 'card';
  el.innerHTML = `<h3>${esc(title)}</h3>${html}`;
  return el;
}

function warnBlock(warnings) {
  if (!warnings || !warnings.length) return '';
  return `<div class="kv" style="margin-top:8px"><div class="k">告警</div><div class="v" style="color:var(--sel)">${
    warnings.map(esc).join('<br>')
  }</div></div>`;
}

function showEditResult(m) {
  state.last = { kind: 'edit', result: m };
  const out = m.output.path;
  const area = $('result-area');
  area.innerHTML = '';

  const el = card('改词完成', `
    <div class="kv">
      <div class="k">输出</div><div class="v">${esc(out)}</div>
      <div class="k">区间</div><div class="v">${m.interval[0].toFixed(2)} – ${m.interval[1].toFixed(2)} s</div>
      <div class="k">拉伸比</div><div class="v">${m.splice.stretch_ratio.toFixed(4)}</div>
      <div class="k">耗时</div><div class="v">${JSON.stringify(m.timings_s)}</div>
    </div>
    ${warnBlock(m.warnings)}
    <div class="row" style="margin-top:12px">
      <button data-play="${esc(m.input.path)}" data-a="${m.interval[0]}" data-b="${m.interval[1]}">▶ 原句</button>
      <button class="primary" data-play="${esc(out)}" data-a="${m.interval[0]}" data-b="${m.interval[1]}">▶ 新句</button>
      <button data-play="${esc(out)}" data-a="0" data-b="${m.output.duration_s}">▶ 整轨</button>
      <button data-download="${esc(out)}">⤓ 下载</button>
    </div>
    <p class="hint-line" style="margin-top:10px">
      已自动切到这条结果，可以接着在上面选区间继续编辑；点顶部「← 返回」回到上一步。
    </p>
    ${mixBlock()}
  `);
  area.appendChild(el);
  bindResultButtons(el);
  openFile(out, { keepSelection: true, pushHistory: true, fromResult: true });
}

function showMelodyResult(m) {
  state.last = { kind: 'melody', result: m };
  const out = m.output.path;
  const area = $('result-area');
  area.innerHTML = '';

  const st = m.stats;
  const el = card('改旋律完成', `
    <div class="kv">
      <div class="k">操作</div><div class="v">${esc(m.plan)}</div>
      <div class="k">输出</div><div class="v">${esc(out)}</div>
      <div class="k">音高</div><div class="v">中位 ${st.orig_median} → ${st.new_median}（${st.delta_median > 0 ? '+' : ''}${st.delta_median} 半音）</div>
      <div class="k">音域</div><div class="v">${st.orig_range.join('–')} → ${st.new_range.join('–')}</div>
      <div class="k">耗时</div><div class="v">${JSON.stringify(m.timings_s)}</div>
    </div>
    ${warnBlock(m.warnings)}
    <div class="row" style="margin-top:12px">
      <button data-play="${esc(m.input.path)}" data-a="${m.interval[0]}" data-b="${m.interval[1]}">▶ 原句</button>
      <button class="primary" data-play="${esc(out)}" data-a="${m.interval[0]}" data-b="${m.interval[1]}">▶ 新句</button>
      <button data-play="${esc(out)}" data-a="0" data-b="${m.output.duration_s}">▶ 整轨</button>
      <button data-download="${esc(out)}">⤓ 下载</button>
      <button id="btn-curve">📈 旋律曲线</button>
    </div>
    <div id="curve-box" hidden style="margin-top:12px">
      <div class="canvas-wrap" id="wrap-curve" style="height:200px">
        <canvas id="curve-canvas"></canvas>
      </div>
      <div id="curve-legend" class="row" style="gap:16px;margin-top:6px;font-size:11px"></div>
      <div id="curve-stats" class="hint-line" style="margin-top:4px"></div>
    </div>
    <p class="hint-line" style="margin-top:10px">
      已自动切到这条结果，可以接着在上面选区间继续编辑；点顶部「← 返回」回到上一步。
    </p>
    ${mixBlock()}
  `);
  area.appendChild(el);
  bindResultButtons(el);
  openFile(out, { keepSelection: true, pushHistory: true, fromResult: true });
}

function showSeparateResult(snap) {
  const r = snap.result || {};
  const area = $('result-area');
  area.innerHTML = '';
  // --json 现在直接给绝对路径，不用再靠 out_dir 拼
  const vocals = r.vocals || '';
  const accomp = r.accompaniment || '';
  area.appendChild(card('分离完成', `
    <div class="kv">
      <div class="k">人声</div><div class="v">${esc(vocals)}</div>
      <div class="k">伴奏</div><div class="v">${esc(accomp)}</div>
    </div>
    <div class="row" style="margin-top:12px">
      <button data-play="${esc(vocals)}" data-a="0" data-b="${state.duration || 30}">▶ 人声</button>
      <button data-play="${esc(accomp)}" data-a="0" data-b="${state.duration || 30}">▶ 伴奏</button>
      <button data-open="${esc(vocals)}">用这条人声轨</button>
      <button data-download="${esc(vocals)}">⤓ 人声</button>
      <button data-download="${esc(accomp)}">⤓ 伴奏</button>
    </div>
    <p class="hint-line" style="margin-top:10px">
      已自动切到人声轨，现在可以选 2–15 秒的区间改词或改旋律。
    </p>
  `));
  state.separatedDir = dirOf(vocals);
  bindResultButtons(area);
  openFile(vocals, { pushHistory: true, fromResult: true });
}

function showMixResult(r) {
  const area = $('result-area');
  const el = card('混音完成', `
    <div class="kv">
      <div class="k">输出</div><div class="v">${esc(r.output)}</div>
      <div class="k">模式</div><div class="v">${esc(r.mode)} · 尺度 s=${r.scale}</div>
      <div class="k">峰值</div><div class="v">${r.peak_before_dbfs} → ${r.peak_after_dbfs} dBFS</div>
      <div class="k">人声</div><div class="v">${r.stats && r.stats.delta_rms_db != null ? r.stats.delta_rms_db + ' dB RMS' : '—'}</div>
    </div>
    <div class="row" style="margin-top:12px">
      <button class="primary" data-play="${esc(r.output)}" data-a="0" data-b="${(r.stats && r.stats.duration_s) || 30}">▶ 成品</button>
      <button data-download="${esc(r.output)}">⤓ 下载</button>
      <button data-open="${esc(r.output)}">在波形里打开</button>
    </div>
  `);
  area.insertBefore(el, area.firstChild);
  bindResultButtons(el);
}

const PATH_INPUT_STYLE =
  'flex:1;min-width:0;height:28px;padding:0 8px;background:var(--bg);' +
  'border:1px solid var(--line);border-radius:4px;color:var(--text);' +
  'font-family:var(--mono);font-size:12px';

function mixBlock() {
  const mixDefault = guessMixPath();
  return `
    <details class="adv" style="margin-top:14px">
      <summary>混回原曲</summary>

      <label class="field">原始混音（整首歌）</label>
      <div class="row" style="gap:6px;flex-wrap:nowrap">
        <input id="mix-src" type="text" spellcheck="false" value="${esc(mixDefault)}"
               placeholder="比如 example/audio.wav" style="${PATH_INPUT_STYLE}">
        <button type="button" id="mix-src-browse">浏览</button>
      </div>

      <label class="field">模式</label>
      <select id="mix-mode" style="width:100%">
        <option value="delta">delta — 只加这人声的变化量（推荐）</option>
        <option value="stems">stems — 人声轨 + 伴奏轨直接相加</option>
      </select>

      <div id="mix-stems-params" class="adv-grid" hidden style="margin-top:8px">
        <div><label>人声增益 dB</label>
          <input id="mix-vocal-gain" type="number" step="0.5" value="0"></div>
        <div><label>伴奏增益 dB</label>
          <input id="mix-accomp-gain" type="number" step="0.5" value="0"></div>
      </div>

      <label class="field">伴奏轨 <span class="hint">留空 = 自动找人声同目录的</span></label>
      <div class="row" style="gap:6px;flex-wrap:nowrap">
        <input id="mix-acc" type="text" spellcheck="false"
               placeholder="留空自动推断" style="${PATH_INPUT_STYLE}">
        <button type="button" id="mix-acc-browse">浏览</button>
      </div>

      <label class="field">输出路径</label>
      <div class="row" style="gap:6px;flex-wrap:nowrap">
        <input id="mix-out" type="text" spellcheck="false"
               placeholder="留空 = outputs/<歌名>/mixes/<时间戳>_mix_<hash>/"
               style="${PATH_INPUT_STYLE}">
        <button type="button" id="mix-out-browse">浏览</button>
      </div>

      <p class="hint-line" id="mix-hint" style="margin:8px 0">
        delta 只把这段的人声变化量加到原曲上，区间外逐样本不变。
      </p>
      <button class="primary" id="btn-mix" style="width:100%">混音</button>
    </details>
  `;
}

function guessMixPath() {
  // 从「打开整首歌 → 分离」走过来的话，原曲路径还留着；否则让用户浏览
  return state.sourceMix || '';
}

/** ASR 结果直接写进「原词」框，每行一句。 */
function fillTranscript(result) {
  // 后端按标点拆好了，直接用
  const lines = (result.lines || []).filter(Boolean);
  const text = lines.length ? lines.join('\n') : (result.text || '').trim();
  if (!text) {
    toast('没识别出内容（这段可能是纯音乐或静音）', 'err');
    return;
  }
  $('ref-text').value = text;
  updateLyricCheck();
  toast(`识别完成：${lines.length || 1} 句，耗时 ${result.elapsed_s}s`, 'ok');
}

/* ------------------------------------------------------------------ */
/* 旋律曲线                                                            */
/* ------------------------------------------------------------------ */
async function requestCurve(root, outputPath) {
  const box = root.querySelector('#curve-box');
  const btn = root.querySelector('#btn-curve');
  if (!box || !btn) return;

  box.hidden = false;
  btn.disabled = true;
  btn.textContent = '计算中…';
  try {
    const data = await api('/api/melody/curve', {
      method: 'POST',
      body: JSON.stringify({ output: outputPath }),
    });
    state.lastCurve = data;
    drawCurve(root, data);
  } catch (err) {
    toast(err.message, 'err');
    box.hidden = true;
  } finally {
    btn.disabled = false;
    btn.textContent = '📈 旋律曲线';
  }
}

function drawCurve(root, data) {
  const cv = root.querySelector('#curve-canvas');
  if (!cv) return;
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);

  const padL = 34;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const iw = w - padL - padR;
  const ih = h - padT - padB;
  if (iw <= 0 || ih <= 0) return;

  const total = data.duration || 1;
  const all = [];
  ['orig', 'target', 'actual'].forEach((key) => {
    data[key].midi.forEach((m) => { if (m != null) all.push(m); });
  });
  if (!all.length) return;

  const lo = Math.floor(Math.min(...all)) - 2;
  const hi = Math.ceil(Math.max(...all)) + 2;
  const span = Math.max(6, hi - lo + 1);
  const xOf = (t) => padL + (t / total) * iw;
  const yOf = (m) => padT + ih * (1 - (m - lo) / span);

  // 半音网格，C 标八度
  ctx.font = '9px ui-monospace, monospace';
  for (let p = lo; p <= hi; p++) {
    const y = yOf(p);
    const isC = ((p % 12) + 12) % 12 === 0;
    ctx.strokeStyle = isC ? '#2c3442' : '#1b2027';
    ctx.beginPath();
    ctx.moveTo(padL, y + 0.5);
    ctx.lineTo(w - padR, y + 0.5);
    ctx.stroke();
    if (isC) {
      ctx.fillStyle = '#4c5666';
      ctx.fillText('C' + (Math.floor(p / 12) - 1), 2, y + 3);
    }
  }

  // 音符级的两条画成阶梯：一根横线 = 这个音持续多久
  const stepLine = (series, color, width, alpha) => {
    const edges = series.t.concat([series.total]);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    let pen = false;
    series.midi.forEach((m, i) => {
      if (m == null) { pen = false; return; }
      const x0 = xOf(edges[i]);
      const x1 = xOf(edges[i + 1] != null ? edges[i + 1] : total);
      const y = yOf(m);
      if (!pen) { ctx.moveTo(x0, y); pen = true; }
      else ctx.lineTo(x0, y);
      ctx.lineTo(x1, y);
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
  };

  stepLine(data.orig, '#7d8ba0', 1.2, 0.8);
  stepLine(data.target, '#ffb454', 1.6, 0.95);

  // 实际是逐帧的，画折线
  ctx.strokeStyle = '#5aa2ff';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  let pen = false;
  data.actual.t.forEach((t, i) => {
    const m = data.actual.midi[i];
    if (m == null) { pen = false; return; }
    const x = xOf(t);
    const y = yOf(m);
    if (!pen) { ctx.moveTo(x, y); pen = true; }
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // 横轴刻度
  ctx.fillStyle = '#55606f';
  ctx.font = '9px ui-monospace, monospace';
  const stepSec = Math.max(1, Math.round(total / 6));
  for (let sec = 0; sec <= total; sec += stepSec) {
    ctx.fillText(sec.toFixed(0) + 's', xOf(sec) - 5, h - 7);
  }

  const legend = root.querySelector('#curve-legend');
  if (legend) {
    legend.innerHTML = [
      '<span style="color:#7d8ba0">━ 原曲</span>',
      '<span style="color:#ffb454">━ 期望</span>',
      '<span style="color:#5aa2ff">━ 实际</span>',
    ].join('');
  }

  const stats = root.querySelector('#curve-stats');
  if (stats && data.stats && data.stats.n_notes) {
    const st = data.stats;
    stats.textContent =
      `跟随度：${st.n_notes} 个音，平均偏差 ${st.mean_abs} 半音，最大 ${st.max_abs}；` +
      `${Math.round(st.within_half * 100)}% 落在 ±0.5 内，` +
      `${Math.round(st.within_one * 100)}% 落在 ±1 内`;
  }
}

function bindResultButtons(root) {
  root.querySelectorAll('[data-play]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const path = btn.dataset.play;
      const a = parseFloat(btn.dataset.a) || 0;
      const b = parseFloat(btn.dataset.b) || state.duration;
      if (path === state.path) playFrom(state.path, a, b);
      else playFrom(path, a, b);
    });
  });

  root.querySelectorAll('[data-download]').forEach((btn) => {
    btn.addEventListener('click', () => downloadFile(btn.dataset.download));
  });

  root.querySelectorAll('[data-open]').forEach((btn) => {
    btn.addEventListener('click', () => openFile(btn.dataset.open));
  });

  // 原始混音路径：直接从服务器上挑
  const mixInput = root.querySelector('#mix-src');
  const mixBrowse = root.querySelector('#mix-src-browse');
  if (mixBrowse && mixInput) {
    mixBrowse.addEventListener('click', () => {
      openBrowser(dirOf(mixInput.value), (picked) => { mixInput.value = picked; });
    });
  }

  // 伴奏轨：delta 靠它反推尺度，留空时后端会自己找
  const accInput = root.querySelector('#mix-acc');
  const accBrowse = root.querySelector('#mix-acc-browse');
  if (accBrowse && accInput) {
    accBrowse.addEventListener('click', () => {
      openBrowser(dirOf(accInput.value), (picked) => { accInput.value = picked; });
    });
  }

  const modeSelect = root.querySelector('#mix-mode');
  const stemsBox = root.querySelector('#mix-stems-params');
  const mixHint = root.querySelector('#mix-hint');
  if (modeSelect && stemsBox) {
    modeSelect.addEventListener('change', () => {
      const isStems = modeSelect.value === 'stems';
      stemsBox.hidden = !isStems;
      if (mixHint) {
        mixHint.textContent = isStems
          ? 'stems 直接把编辑后人声和伴奏相加，增益得自己平衡；分离开过增益的话比例可能不对。'
          : 'delta 只把这段的人声变化量加到原曲上，区间外逐样本不变。';
      }
    });
  }

  // 输出路径：浏览只能选文件，所以取它所在的目录，文件名保持不变
  const outInput = root.querySelector('#mix-out');
  const outBrowse = root.querySelector('#mix-out-browse');
  if (outBrowse && outInput) {
    outBrowse.addEventListener('click', () => {
      openBrowser(dirOf(outInput.value), (picked) => {
        const name = outInput.value.split('/').pop() || 'final_mix.wav';
        const dir = dirOf(picked);
        if (dir) outInput.value = `${dir}/${name}`;
      });
    });
  }

  const curveBtn = root.querySelector('#btn-curve');
  if (curveBtn) {
    const dl = curveBtn.closest('.card').querySelector('[data-download]');
    if (dl) curveBtn.addEventListener('click', () => requestCurve(root, dl.dataset.download));
  }

  const mixBtn = root.querySelector('#btn-mix');
  if (mixBtn) {
    mixBtn.addEventListener('click', () => {
      const mixSrc = $('mix-src').value.trim();
      const out = $('mix-out').value.trim();   // 留空 = 后端自动放到 mixes/<run>/
      if (!mixSrc) {
        toast('先填原始混音路径', 'err');
        return;
      }
      const last = state.last && state.last.result;
      const edited = last && last.output ? last.output.path : null;
      // 自动切到结果之后 state.path 已经指向产物了，原始人声得从 manifest 里取
      const original = last && last.input ? last.input.path : null;
      if (!edited || !original) {
        toast('还没有编辑产物', 'err');
        return;
      }
      const mode = (root.querySelector('#mix-mode') || {}).value || 'delta';
      const params = {
        mix: mixSrc,
        vocals_original: original,
        vocals_edited: edited,
        mode,
        gpu: state.gpu,
      };
      if (out) params.out = out;

      const acc = (root.querySelector('#mix-acc') || {}).value || '';
      if (acc.trim()) params.accompaniment = acc.trim();

      if (mode === 'stems') {
        const readNum = (id, fallback) => {
          const el = root.querySelector(id);
          const v = el ? parseFloat(el.value) : NaN;
          return Number.isFinite(v) ? v : fallback;
        };
        params.vocal_gain = readNum('#mix-vocal-gain', 0);
        params.accomp_gain = readNum('#mix-accomp-gain', 0);
      }

      submitJob('mix', params);
    });
  }
}

/* ------------------------------------------------------------------ */
/* 改旋律                                                              */
/* ------------------------------------------------------------------ */
function onAnalyzed(m) {
  state.melody = m;
  state.slotPitches = m.slots.map((s) => s.orig);
  $('pitch-suggestion-status').textContent = '';
  renderMelodyInfo(m);
  // 顺序要紧：先把面板展开，canvas 才有尺寸，setMode 里的 drawRoll 才画得出东西
  $('melody-editor').hidden = false;
  setMode('notes');
  updateButtons();
  requestAnimationFrame(drawRoll);
}

function renderMelodyInfo(m) {
  const st = m.stats;
  $('melody-info').innerHTML = `
    <div class="info-grid">
      <div class="cell"><div class="k">音节</div><div class="v">${m.n_syllables}</div></div>
      <div class="cell"><div class="k">音符槽</div><div class="v">${m.n_slots}</div></div>
      <div class="cell"><div class="k">转音</div><div class="v">${m.melisma_syllables}</div></div>
      <div class="cell"><div class="k">中位音高</div><div class="v">${st.orig_median}</div></div>
    </div>
  `;
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll('#mode-pills button').forEach((b) => {
    b.classList.toggle('on', b.dataset.mode === mode);
  });

  const box = $('mode-params');
  box.innerHTML = '';
  if (mode === 'transpose') {
    box.innerHTML = `<div class="row" style="margin:8px 0">
      <span style="color:var(--dim);font-size:12px">半音数</span>
      <input id="p-transpose" type="number" value="2" min="-24" max="24" style="width:74px">
      <span id="tv" style="color:var(--dim);font-size:11px"></span>
    </div>`;
    $('p-transpose').addEventListener('input', refreshModePreview);
  } else if (mode === 'invert' || mode === 'retrograde') {
    box.innerHTML = `<p class="hint-line" style="margin:8px 0">卷帘上已经是算好的结果。想再微调就切回「拖音符」。</p>`;
  }

  refreshModePreview();
  updatePitchSuggestionButton(selValid() && !state.running);
  drawRoll();
}

function updatePitchSuggestionButton(ready) {
  const button = $('btn-suggest-pitch');
  const count = state.melody?.slots.length || 0;
  button.disabled = !(ready && state.ai?.available && state.mode === 'notes'
    && count >= 3 && count <= 256 && !state.suggestingPitch);
  button.textContent = state.suggestingPitch ? '正在生成建议…' : 'AI 音高建议（试验）';
  button.title = !state.ai?.available ? '需要配置 DeepSeek API' :
    state.mode !== 'notes' ? '切回「拖音符」模式使用' :
    count < 3 || count > 256 ? '需要 3–256 个音符槽' : '';
  const status = $('pitch-suggestion-status');
  if (!status.textContent) {
    status.textContent = '将音高、时值和音节分组发送给已配置的 AI 服务。候选可在卷帘上检查和修改。';
  }
}

async function suggestPitch() {
  if ($('btn-suggest-pitch').disabled || !state.melody) return;
  const analyzed = state.melody;
  const before = [...state.slotPitches];
  const slots = analyzed.slots.map((slot) => ({
    pitch: slot.orig,
    group: slot.syl,
    start_s: slot.start_s ?? null,
    duration_s: slot.duration_s > 0 ? slot.duration_s : null,
  }));
  const status = $('pitch-suggestion-status');
  state.suggestingPitch = true;
  updateButtons();
  status.textContent = '正在分析音符上下文…';
  try {
    const result = await api('/api/melody/pitch-suggestions', {
      method: 'POST',
      body: JSON.stringify({ slots }),
    });
    if (state.melody !== analyzed) return;
    if (state.running || state.mode !== 'notes'
        || before.some((pitch, i) => pitch !== state.slotPitches[i])) {
      status.textContent = '卷帘或任务已变化，本次建议未应用。';
      return;
    }
    // 手动编辑过的槽优先，AI 只填仍保留原谱的槽。
    let changed = 0;
    state.slotPitches = before.map((pitch, i) => {
      if (pitch !== slots[i].pitch || pitch === result.pitches[i]) return pitch;
      changed++;
      return result.pitches[i];
    });
    drawRoll();
    status.textContent = changed
      ? `已建议调整 ${changed} 个音。可拖动微调或双击单音还原，再点击生成试听。`
      : '没有可应用到未手动编辑音符的建议。';
  } catch (error) {
    if (state.melody === analyzed) status.textContent = error.message;
  } finally {
    state.suggestingPitch = false;
    updateButtons();
  }
}

/** 轮廓反转：以音节主音高的中位数为轴做镜像。和后端 apply_plan 的式子一致。
 *  base 只可能是整数或 x.5，2*base 必然是整数，所以这里用 Math.round 不会
 *  和 Python 的银行家舍入打架。 */
function previewInvert(slots, syllables) {
  const base = median(syllables.map((s) => s.orig));
  return slots.map((s) => Math.round(2 * base - s.orig));
}

/** 音高倒序：把「每个音节的主音高」序列整体反转，音节内部的转音音程保持不动。
 *  所以同一音节的几根柱子形状不变，只是整组挪到别的音高上。 */
function previewRetrograde(slots) {
  const groups = [];
  for (let i = 0; i < slots.length; i++) {
    const last = groups[groups.length - 1];
    if (!last || last.syl !== slots[i].syl) groups.push({ syl: slots[i].syl, rows: [i] });
    else last.rows.push(i);
  }

  // 每组第一根柱子的 orig 就是该音节的主音高（Syllable.pitch = pitches[0]）
  const mains = groups.map((g) => slots[g.rows[0]].orig);
  const flipped = [...mains].reverse();
  const out = new Array(slots.length);

  groups.forEach((group, k) => {
    const shift = flipped[k] - mains[k];
    group.rows.forEach((i) => { out[i] = slots[i].orig + shift; });
  });
  return out;
}

function refreshModePreview() {
  if (!state.melody) return;
  const slots = state.melody.slots;
  const orig = slots.map((s) => s.orig);

  if (state.mode === 'notes') {
    // 保持用户拖过的值
  } else if (state.mode === 'transpose') {
    const n = parseInt($('p-transpose')?.value || '0', 10) || 0;
    state.slotPitches = orig.map((p) => p + n);
    const tv = $('tv');
    if (tv) tv.textContent = `中位 ${median(orig)} → ${median(state.slotPitches)}`;
  } else if (state.mode === 'invert') {
    state.slotPitches = previewInvert(slots, state.melody.syllables);
  } else if (state.mode === 'retrograde') {
    state.slotPitches = previewRetrograde(slots);
  } else {
    state.slotPitches = [...orig];
  }
  drawRoll();
}

function rollRange() {
  const orig = state.melody.slots.map((s) => s.orig);
  const all = orig.concat(state.slotPitches);
  let lo = Math.max(0, Math.min(...all) - 3);
  let hi = Math.min(127, Math.max(...all) + 3);
  if (hi - lo < 8) hi = Math.min(127, lo + 8);
  return { lo, hi };
}

function drawRoll() {
  if (!state.melody) return;
  const cv = $('roll');
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);

  const slots = state.melody.slots;
  const pitches = state.slotPitches.length ? state.slotPitches : slots.map((s) => s.orig);
  const { lo, hi } = rollRange();
  const span = hi - lo + 1;

  const padL = 30;
  const padR = 6;
  const padT = 10;
  const padB = 20;
  const iw = w - padL - padR;
  const ih = h - padT - padB;
  if (iw <= 0 || ih <= 0) return;

  const yOf = (p) => padT + ih * (1 - (p - lo) / span) - ih / span / 2;
  const colW = iw / slots.length;

  // 半音网格，C 加亮并标八度
  ctx.font = '9px ui-monospace, monospace';
  for (let p = lo; p <= hi; p++) {
    const y = yOf(p);
    const isC = ((p % 12) + 12) % 12 === 0;
    ctx.strokeStyle = isC ? '#2c3442' : '#1b2027';
    ctx.beginPath();
    ctx.moveTo(padL, y + 0.5);
    ctx.lineTo(w - padR, y + 0.5);
    ctx.stroke();
    if (isC) {
      ctx.fillStyle = '#4c5666';
      ctx.fillText('C' + (Math.floor(p / 12) - 1), 2, y + 3);
    }
  }

  // 原始音高（暗色底柱）
  ctx.fillStyle = '#2d4560';
  slots.forEach((s, i) => {
    const y = yOf(s.orig);
    ctx.fillRect(padL + i * colW + 1, y - 1.5, Math.max(1, colW - 2), 3);
  });

  // 当前音高
  slots.forEach((s, i) => {
    const p = pitches[i];
    const y = yOf(p);
    const melisma = i > 0 && slots[i].syl === slots[i - 1].syl;
    ctx.fillStyle = melisma ? 'rgba(255,180,84,.5)' : '#ffb454';
    const barH = Math.max(4, ih / span * 0.7);
    ctx.fillRect(padL + i * colW + 1, y - barH / 2, Math.max(1, colW - 2), barH);
  });

  // 音节文字：转音不重复标
  ctx.font = '10px "PingFang SC", "Droid Sans Fallback", sans-serif';
  ctx.fillStyle = '#7d8ba0';
  slots.forEach((s, i) => {
    if (i > 0 && slots[i].syl === slots[i - 1].syl) return;
    ctx.fillText(s.text || '', padL + i * colW, h - 6);
  });
}

function bindRoll() {
  const cv = $('roll');

  const slotAt = (ev) => {
    const rect = cv.getBoundingClientRect();
    if (rect.width <= 0) return null;
    const padL = 30;
    const padR = 6;
    const iw = rect.width - padL - padR;
    const x = ev.clientX - rect.left - padL;
    if (x < 0 || x > iw) return null;
    const idx = Math.floor((x / iw) * state.melody.slots.length);
    return Math.max(0, Math.min(state.melody.slots.length - 1, idx));
  };

  const pitchAt = (ev) => {
    const rect = cv.getBoundingClientRect();
    const { lo, hi } = rollRange();
    const span = hi - lo + 1;
    const padT = 10;
    const padB = 20;
    const ih = rect.height - padT - padB;
    const y = ev.clientY - rect.top - padT;
    const p = lo + span * (1 - y / ih) - 0.5;
    return Math.max(lo, Math.min(hi, Math.round(p)));
  };

  let dragIndex = null;

  cv.addEventListener('pointerdown', (ev) => {
    if (state.mode !== 'notes' || !state.melody) return;
    const i = slotAt(ev);
    if (i == null) return;
    ev.preventDefault();
    cv.setPointerCapture(ev.pointerId);
    dragIndex = i;
    setPitch(i, pitchAt(ev));
  });

  cv.addEventListener('pointermove', (ev) => {
    if (dragIndex == null) return;
    setPitch(dragIndex, pitchAt(ev));
  });

  const stop = (ev) => {
    if (dragIndex == null) return;
    dragIndex = null;
    try { cv.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
    $('roll-readout').textContent = '';
  };
  cv.addEventListener('pointerup', stop);
  cv.addEventListener('pointercancel', stop);

  // 双击还原成原始音高
  cv.addEventListener('dblclick', (ev) => {
    if (!state.melody) return;
    const i = slotAt(ev);
    if (i == null) return;
    setPitch(i, state.melody.slots[i].orig);
  });
}

function setPitch(index, pitch) {
  if (!state.melody) return;
  if (state.mode !== 'notes') return;
  state.slotPitches[index] = pitch;
  const slot = state.melody.slots[index];
  const delta = pitch - slot.orig;
  $('roll-readout').textContent =
    `槽 ${index} 「${slot.text}」 ${slot.orig} → ${pitch}（${delta > 0 ? '+' : ''}${delta}）`;
  drawRoll();
}

/* ------------------------------------------------------------------ */
/* 提交                                                                */
/* ------------------------------------------------------------------ */
function gpuValue() {
  const v = $('gpu').value;
  return v === '' ? null : parseInt(v, 10);
}
state.gpu = null;

function submitEdit() {
  if (!selValid()) return;
  const refLines = $('ref-text').value.split('\n').map((s) => s.trim()).filter(Boolean);
  const genLines = $('gen-text').value.split('\n').map((s) => s.trim()).filter(Boolean);
  if (!refLines.length || !genLines.length) {
    toast('原词和新词都要填', 'err');
    return;
  }
  if (refLines.length !== genLines.length) {
    toast(`句数不一致：原词 ${refLines.length} 句，新词 ${genLines.length} 句`, 'err');
    return;
  }

  submitJob('edit', {
    vocals: state.path,
    start: state.sel.start,
    end: state.sel.end,
    ref_text: refLines.join('|'),
    gen_text: genLines.join('|'),
    seed: parseInt($('p-seed').value, 10),
    nfe_step: parseInt($('p-nfe').value, 10),
    cfg: parseFloat($('p-cfg').value),
    t_shift: parseFloat($('p-tshift').value),
    gpu: gpuValue(),
  });
}

function submitAnalyze() {
  if (!selValid()) return;
  submitJob('melody', {
    vocals: state.path,
    start: state.sel.start,
    end: state.sel.end,
    // 不带 plan：dry-run 时 CLI 用 identity，日志里才不会写「移调 +1 半音」
    dry_run: true,
    gpu: gpuValue(),
  });
}

function submitMelody() {
  if (!selValid() || !state.melody) return;
  let plan;
  if (state.mode === 'notes') {
    plan = { kind: 'notes', value: state.slotPitches };
  } else if (state.mode === 'transpose') {
    const n = parseInt($('p-transpose').value, 10) || 0;
    if (n === 0) {
      toast('移调不能是 0', 'err');
      return;
    }
    plan = { kind: 'transpose', value: n };
  } else {
    plan = { kind: state.mode };
  }

  submitJob('melody', {
    vocals: state.path,
    start: state.sel.start,
    end: state.sel.end,
    plan,
    gpu: gpuValue(),
  });
}

/* ------------------------------------------------------------------ */
/* AI 指令（只解析、只填表，生成还是用户点按钮）                          */
/* ------------------------------------------------------------------ */
async function loadAgentInfo() {
  const hint = $('ai-hint');
  try {
    state.ai = await api('/api/agent/info');
  } catch (_) {
    // 多半是后端还没重启（新路由不在），别让人以为是 key 没配
    state.ai = { available: false };
    hint.textContent = 'AI 指令暂不可用';
    hint.classList.add('warn');
    updateButtons();
    return;
  }
  if (!state.ai || !state.ai.available) {
    hint.textContent = 'AI 指令暂未配置';
    hint.classList.add('warn');
  } else {
    hint.textContent = '选中片段后发送指令，将建议填入编辑表单。';
  }
  updateButtons();
}

/** 把 SSE 文本切成事件。返回 [已完整的帧, 剩下的半截]，半截要留到下次拼。
 *  data 一定是一行 JSON（服务端 json.dumps 会把换行转义），所以按空行切帧就够。 */
function sseParse(buffer) {
  const events = [];
  let rest = buffer;
  while (true) {
    const cut = rest.indexOf('\n\n');
    if (cut < 0) break;
    const frame = rest.slice(0, cut);
    rest = rest.slice(cut + 2);
    for (const line of frame.split('\n')) {
      if (!line.startsWith('data:')) continue;
      const text = line.slice(5).trim();
      if (!text) continue;
      try {
        events.push(JSON.parse(text));
      } catch (_) {
        // 半截帧：服务端一次写完一帧，理论上不会出现，真出现了也只丢这一帧
      }
    }
  }
  return { events, rest };
}

/** 表单里填了什么，用一句人话说出来。 */
function agentPlanSummary(plan) {
  if (!plan) return '';
  if (plan.action === 'lyric' && plan.lyric) {
    return `改词：${(plan.lyric.gen || []).length} 句新词`;
  }
  if (plan.action === 'melody' && plan.melody) {
    const m = plan.melody;
    if (m.mode === 'transpose') {
      const n = m.transpose;
      return `改旋律：整体移调 ${n > 0 ? '+' : ''}${n} 半音`;
    }
    if (m.mode === 'invert') return '改旋律：轮廓反转';
    if (m.mode === 'retrograde') return '改旋律：音高倒序';
    if (m.mode === 'notes') return `改旋律：逐音指定 ${(m.notes || []).length} 个音高`;
  }
  return '';
}

/** 逐音节给音高时，把转音槽展开成逐槽：转音沿用原唱的音程。
 *  和后端 melody.apply_plan 里 len(values) == n_syl 那条分支一致。 */
function expandSyllablePitches(notes, slots) {
  const first = {};
  slots.forEach((s) => {
    if (first[s.syl] === undefined) first[s.syl] = s.orig;
  });
  return slots.map((s) => {
    const base = notes[s.syl];
    if (typeof base !== 'number') return s.orig;
    return base + (s.orig - first[s.syl]);
  });
}

/** 把计划灌进现有表单。返回是否真的填了东西。 */
function applyAgentPlan(plan) {
  if (!plan) return false;

  if (plan.action === 'lyric' && plan.lyric) {
    setTab('lyric');
    $('ref-text').value = (plan.lyric.ref || []).join('\n');
    $('gen-text').value = (plan.lyric.gen || []).join('\n');
    updateLyricCheck();
    $('tab-lyric').scrollIntoView({ block: 'nearest' });
    return true;
  }

  if (plan.action === 'melody' && plan.melody) {
    setTab('melody');
    // 谱面是模型调 get_score 时顺手带回来的：有它钢琴卷帘立刻能画，
    // 用户不用再点一次「① 分析」，也不用再等一轮预处理。
    if (plan.score) onAnalyzed(plan.score);
    const mel = plan.melody;
    setMode(mel.mode);

    if (mel.mode === 'transpose' && $('p-transpose')) {
      $('p-transpose').value = mel.transpose;
      refreshModePreview();
    } else if (mel.mode === 'notes' && Array.isArray(mel.notes) && plan.score) {
      const slots = plan.score.slots || [];
      state.slotPitches = mel.notes.length === slots.length
        ? mel.notes.slice()
        : expandSyllablePitches(mel.notes, slots);
      drawRoll();
    }
    $('wrap-roll').scrollIntoView({ block: 'nearest' });
    return true;
  }
  return false;
}

function aiBubble(text, kind = 'bot') {
  const log = $('ai-log');
  const el = document.createElement('div');
  el.className = 'ai-msg ' + kind;
  el.textContent = text;
  log.appendChild(el);
  log.hidden = false;
  log.scrollTop = log.scrollHeight;
  return el;
}

function aiStatus(text) {
  const el = $('ai-status');
  el.textContent = text || '';
  el.hidden = !text;
}

function handleAgentEvent(ev) {
  if (!ev || !ev.type) return;

  if (ev.type === 'status') {
    aiStatus(ev.text);
  } else if (ev.type === 'tool') {
    state.aiPending = aiBubble(ev.text, 'dim');
  } else if (ev.type === 'tool_done') {
    if (state.aiPending) {
      state.aiPending.textContent = `${ev.ok ? '✓' : '✖'} ${ev.text}`;
      if (!ev.ok) state.aiPending.className = 'ai-msg err';
      state.aiPending = null;
    }
    aiStatus('思考中…');
  } else if (ev.type === 'plan') {
    aiStatus('');
    state.aiPending = null;
    const plan = ev.plan || {};
    const filled = applyAgentPlan(plan);
    const say = (plan.say || '').trim();
    if (say) aiBubble(say, 'bot');

    const summary = agentPlanSummary(plan);
    if (filled) {
      aiBubble(`已填入表单 · ${summary}。看一眼没问题就点下面的生成按钮。`, 'dim');
      toast(`已填入${summary}`, 'ok');
      if (summary) state.aiHistory.push({ role: 'assistant', content: `${say}（${summary}）` });
    } else if (say) {
      // 只是回答/反问：下一轮它得记得自己问过什么
      state.aiHistory.push({ role: 'assistant', content: say });
    }
    if (Array.isArray(plan.warnings) && plan.warnings.length) {
      aiBubble(plan.warnings.join('\n'), 'dim');
    }
    updateButtons();
  } else if (ev.type === 'error') {
    aiStatus('');
    state.aiPending = null;
    aiBubble(ev.message, 'err');
  } else if (ev.type === 'end') {
    aiStatus('');
  }
}

async function aiSend() {
  if (state.aiRunning || !state.path) return;
  const input = $('ai-input');
  const message = input.value.trim();
  if (!message) return;
  if (!selValid()) {
    toast(hasSelection() ? '区间要在 2–15 秒之间' : '先在波形上选一段', 'err');
    return;
  }

  // 换了文件或区间，上一段对话就没意义了
  const key = `${state.path}|${state.sel.start}|${state.sel.end}`;
  if (state.aiKey !== key) {
    state.aiKey = key;
    state.aiHistory = [];
  }
  state.aiHistory.push({ role: 'user', content: message });
  if (state.aiHistory.length > 6) state.aiHistory = state.aiHistory.slice(-6);

  input.value = '';
  state.aiRunning = true;
  aiBubble(message, 'me');
  aiStatus('思考中…');
  updateButtons();

  try {
    const resp = await fetch('/api/agent/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        path: state.path,
        start: state.sel.start,
        end: state.sel.end,
        message,
        history: state.aiHistory.slice(0, -1),
        gpu: gpuValue(),
      }),
    });
    if (!resp.ok) {
      let msg = `${resp.status} ${resp.statusText}`;
      try {
        const body = await resp.json();
        if (body && body.detail) {
          msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
        }
      } catch (_) { /* 不是 JSON 就算了 */ }
      throw new Error(msg);
    }

    if (!resp.body || !resp.body.getReader) {
      // 老浏览器没有流式 body：整包到手再切帧，功能一样只是没有过程反馈
      sseParse(await resp.text()).events.forEach(handleAgentEvent);
    } else {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parsed = sseParse(buffer);
        buffer = parsed.rest;
        parsed.events.forEach(handleAgentEvent);
      }
    }
  } catch (err) {
    aiStatus('');
    aiBubble(err.message, 'err');
    // 这一轮没成功，把刚才那句从历史里摘掉，免得重试时模型看到两遍同样的指令
    if (state.aiHistory.length && state.aiHistory[state.aiHistory.length - 1].role === 'user') {
      state.aiHistory.pop();
    }
  } finally {
    state.aiRunning = false;
    state.aiPending = null;
    aiStatus('');
    updateButtons();
  }
}

/* ------------------------------------------------------------------ */
/* 改词句子数提示                                                      */
/* ------------------------------------------------------------------ */
function updateLyricCheck() {
  const ref = $('ref-text').value.split('\n').map((s) => s.trim()).filter(Boolean);
  const gen = $('gen-text').value.split('\n').map((s) => s.trim()).filter(Boolean);
  const el = $('lyric-check');
  el.hidden = !ref.length && !gen.length;
  if (!ref.length && !gen.length) {
    el.textContent = '';
    el.className = 'check';
    return;
  }
  if (ref.length !== gen.length) {
    el.textContent = `✖ 原词 ${ref.length} 句 / 新词 ${gen.length} 句`;
    el.className = 'check bad';
  } else {
    el.textContent = `✓ ${ref.length} 句对 ${gen.length} 句`;
    el.className = 'check ok';
  }
}

/* ------------------------------------------------------------------ */
/* 浏览弹窗                                                            */
/* ------------------------------------------------------------------ */
/** 取路径的目录部分（服务器是 Linux，直接按 / 切）。 */
function dirOf(path) {
  if (!path) return '';
  const parts = String(path).split('/');
  parts.pop();
  return parts.join('/');
}

let browsePick = null;

/** 打开文件浏览器。onPick 为空时就是「打开这个文件」。 */
function openBrowser(startPath, onPick = null) {
  browsePick = onPick;
  $('browser').hidden = false;
  browseTo(startPath || '');
}

async function browseTo(path) {
  try {
    const data = await api('/api/browse' + (path ? '?path=' + encodeURIComponent(path) : ''));
    $('br-path').value = data.cwd;
    const list = $('br-list');
    list.innerHTML = '';

    if (data.parent) {
      const up = document.createElement('div');
      up.className = 'br-row up';
      up.innerHTML = '<span class="n">..</span>';
      up.addEventListener('click', () => browseTo(data.parent));
      list.appendChild(up);
    }

    for (const entry of data.entries) {
      const row = document.createElement('div');
      row.className = 'br-row' + (entry.dir ? ' dir' : '');
      const size = entry.dir ? '' : `${(entry.size / 1024 / 1024).toFixed(1)} MB`;
      row.innerHTML = `<span class="n">${esc(entry.name)}</span><span class="s">${size}</span>`;
      row.addEventListener('click', () => {
        if (entry.dir) {
          browseTo(entry.path);
          return;
        }
        $('browser').hidden = true;
        const pick = browsePick;
        browsePick = null;
        if (pick) pick(entry.path);
        else openFile(entry.path);
      });
      list.appendChild(row);
    }
  } catch (err) {
    toast(err.message, 'err');
  }
}

/* ------------------------------------------------------------------ */
/* 分离                                                                */
/* ------------------------------------------------------------------ */
function openSeparateDialog() {
  if (!state.path) {
    toast('先打开一个混音文件', 'err');
    return;
  }
  $('sep-input').textContent = state.path;
  $('sep-dialog').hidden = false;
  checkSeparateTarget();
}

/** 目标目录已存在就提醒会覆盖——以前这是 window.confirm 干的活。 */
async function checkSeparateTarget() {
  const warn = $('sep-warn');
  const target = $('sep-outdir').value.trim();
  if (!target) {
    warn.textContent = '留空会自动放到 outputs/<歌名>/stems/';
    warn.style.color = 'var(--dim)';
    return;
  }
  try {
    await api('/api/browse?path=' + encodeURIComponent(target));
    warn.textContent = '⚠ 这个目录已存在，里面的 vocals.wav / accompaniment.wav 会被覆盖';
    warn.style.color = 'var(--sel)';
  } catch (err) {
    const msg = String((err && err.message) || '');
    if (msg.includes('不在允许范围')) {
      warn.textContent = '⚠ 这个位置不在允许范围内，换个目录或用 --allow-root 放开';
      warn.style.color = 'var(--err)';
    } else {
      warn.textContent = '（目录不存在，会自动创建）';
      warn.style.color = 'var(--dim)';
    }
  }
}

/* ------------------------------------------------------------------ */
/* 历史                                                                */
/* ------------------------------------------------------------------ */
const KIND_NAMES = { separate: '分离', edit: '改词', melody: '改旋律', mix: '混音' };

async function openHistory() {
  const list = $('hist-list');
  $('history-dialog').hidden = false;
  list.innerHTML = '<div class="br-row">加载中…</div>';
  try {
    const rows = await api('/api/history?limit=300');
    if (!rows.length) {
      list.innerHTML = '<div class="br-row">还没有任何运行记录</div>';
      return;
    }
    list.innerHTML = '';
    rows.forEach((row) => list.appendChild(historyRow(row)));
  } catch (err) {
    list.innerHTML = '';
    toast(err.message, 'err');
  }
}

function historyRow(row) {
  const el = document.createElement('div');
  el.className = 'hist-row';

  const kind = document.createElement('span');
  kind.className = 'hist-kind k-' + row.kind;
  kind.textContent = KIND_NAMES[row.kind] || row.kind;

  const when = document.createElement('span');
  when.className = 'hist-when';
  when.textContent = String(row.created_at || '').replace('T', ' ').slice(5, 16);

  const main = document.createElement('span');
  main.className = 'hist-main';
  const bits = [];
  if (row.interval) {
    bits.push(`${row.interval[0].toFixed(2)}–${row.interval[1].toFixed(2)}s`);
  }
  // run id 形如 20261118-083634_69.66-83.18_transpose2_0059，第 3 段是参数
  const label = String(row.run || '').split('_')[2];
  // 分离/混音的 run 里这段是 kind 本身，没必要重复显示
  if (label && label !== 'full' && label !== row.kind) bits.push(label);
  main.textContent = bits.join('  ') || row.title || '';
  main.title = row.out || '';

  const actions = document.createElement('span');
  actions.className = 'hist-actions';
  if (row.out) {
    const play = document.createElement('button');
    play.textContent = '▶';
    play.title = '试听（前 30 秒）';
    play.addEventListener('click', (ev) => {
      ev.stopPropagation();
      playFrom(row.out, 0, Math.min(30, row.duration_s || 30));
    });

    const open = document.createElement('button');
    open.textContent = '↗';
    open.title = '在波形里打开';
    open.addEventListener('click', (ev) => {
      ev.stopPropagation();
      $('history-dialog').hidden = true;
      openFile(row.out);
    });
    actions.append(play, open);
  }

  el.append(kind, when, main, actions);
  el.addEventListener('click', () => {
    if (!row.out) return;
    $('history-dialog').hidden = true;
    openFile(row.out);
  });
  return el;
}

/* ------------------------------------------------------------------ */
/* GPU                                                                 */
/* ------------------------------------------------------------------ */
async function refreshGpus() {
  try {
    const health = await api('/api/health');
    const sel = $('gpu');
    const current = sel.value;
    sel.innerHTML = '<option value="">自动</option>';
    for (const gpu of health.gpus || []) {
      const opt = document.createElement('option');
      opt.value = String(gpu.index);
      opt.textContent = `GPU${gpu.index} ${gpu.memory_used_mb}/${gpu.memory_total_mb}MB`;
      sel.appendChild(opt);
    }
    sel.value = current;
    state.gpu = gpuValue();
  } catch (_) { /* 没卡或者 nvidia-smi 挂了，忽略 */ }
}

/* ------------------------------------------------------------------ */
/* 初始化                                                              */
/* ------------------------------------------------------------------ */
function bindAll() {
  $('btn-open').addEventListener('click', () => openFile($('path').value.trim()));
  $('btn-trim').addEventListener('click', trimSelection);

  $('btn-asr').addEventListener('click', () => {
    if (!selValid()) {
      toast(hasSelection() ? '区间要在 2–15 秒之间' : '先在波形上选一段', 'err');
      return;
    }
    submitJob('asr', {
      vocals: state.path,
      start: state.sel.start,
      end: state.sel.end,
      gpu: gpuValue(),
    });
  });

  document.querySelectorAll('.transport .nudge').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (!nudgeSelection(btn.dataset.side, parseFloat(btn.dataset.delta))) return;
      drawOverlay();
      updateSelInfo();
      syncInputs();
      refreshDetail();
      invalidateMelody();
    });
  });

  $('btn-download').addEventListener('click', () => downloadFile(state.path));
  const fileMenu = $('file-menu');
  fileMenu.addEventListener('click', (e) => {
    if (e.target.closest('button:not(:disabled)')) fileMenu.open = false;
  });
  document.addEventListener('click', (e) => {
    if (fileMenu.open && !fileMenu.contains(e.target)) fileMenu.open = false;
  });
  fileMenu.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && fileMenu.open) {
      fileMenu.open = false;
      fileMenu.querySelector('summary').focus();
    }
  });
  $('job-details').addEventListener('toggle', () => {
    if ($('job-details').open) $('log').scrollTop = $('log').scrollHeight;
  });

  $('btn-history').addEventListener('click', openHistory);
  $('hist-close').addEventListener('click', () => { $('history-dialog').hidden = true; });
  $('history-dialog').addEventListener('click', (e) => {
    if (e.target.id === 'history-dialog') $('history-dialog').hidden = true;
  });
  $('btn-back').addEventListener('click', () => {
    const previous = state.history.pop();
    if (previous) openFile(previous, { pushHistory: false, fromResult: true });
  });
  $('path').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') openFile($('path').value.trim());
  });
  $('btn-browse').addEventListener('click', () => openBrowser(dirOf(state.path || '')));
  $('br-path').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      browseTo($('br-path').value.trim());
    } else if (ev.key === 'Escape') {
      $('browser').hidden = true;
      browsePick = null;
    }
  });
  $('br-close').addEventListener('click', () => {
    $('browser').hidden = true;
    browsePick = null;
  });
  $('browser').addEventListener('click', (e) => {
    if (e.target.id === 'browser') {
      $('browser').hidden = true;
      browsePick = null;
    }
  });

  $('btn-upload').addEventListener('click', () => $('file').click());
  $('file').addEventListener('change', async (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    $('btn-upload').disabled = true;
    $('btn-upload').textContent = '上传中…';
    try {
      const resp = await fetch('/api/upload?name=' + encodeURIComponent(file.name), {
        method: 'POST',
        body: file,
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || '上传失败');
      }
      const data = await resp.json();
      toast('上传完成', 'ok');
      await openFile(data.path);
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      $('btn-upload').disabled = false;
      $('btn-upload').textContent = '上传';
      ev.target.value = '';
    }
  });

  $('gpu').addEventListener('change', () => { state.gpu = gpuValue(); });

  $('btn-sep').addEventListener('click', () => openSeparateDialog());

  $('sep-browse').addEventListener('click', () => {
    const target = $('sep-outdir').value.trim();
    openBrowser(target || dirOf(state.path || ''), (picked) => {
      $('sep-outdir').value = dirOf(picked) || picked;
      checkSeparateTarget();
    });
  });

  $('sep-outdir').addEventListener('input', checkSeparateTarget);

  $('sep-run').addEventListener('click', () => {
    if (!state.path) return;
    const outDir = $('sep-outdir').value.trim();
    state.sourceMix = state.path;   // 混音时默认填它
    $('sep-dialog').hidden = true;
    const params = { input: state.path, gpu: gpuValue() };
    if (outDir) params.out_dir = outDir;   // 留空 = 后端自动落到 stems/
    submitJob('separate', params);
  });

  const closeSeparate = () => { $('sep-dialog').hidden = true; };
  $('sep-close').addEventListener('click', closeSeparate);
  $('sep-cancel').addEventListener('click', closeSeparate);
  $('sep-dialog').addEventListener('click', (e) => {
    if (e.target.id === 'sep-dialog') closeSeparate();
  });

  $('btn-play').addEventListener('click', () => {
    if (hasSelection()) playFrom(state.path, state.sel.start, state.sel.end);
  });
  $('btn-play-all').addEventListener('click', () => playFrom(state.path, 0, state.duration));
  $('btn-stop').addEventListener('click', stopPlayback);

  // 起止时间输入框：和波形双向同步
  ['sel-start', 'sel-end'].forEach((id) => {
    const el = $(id);
    el.addEventListener('input', applyTimeInputs);
    el.addEventListener('blur', () => {
      applyTimeInputs();
      syncInputs();          // 失焦后把值规范化（60 -> 60.00）
    });
    el.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        el.blur();
      } else if (ev.key === 'Escape') {
        if (state.sel.active) {
          $('sel-start').value = fmtSec(state.sel.start);
          $('sel-end').value = fmtSec(state.sel.end);
        }
        el.blur();
      }
    });
  });

  $('btn-cancel').addEventListener('click', async () => {
    if (!state.job) return;
    try {
      await api(`/api/jobs/${state.job.id}/cancel`, { method: 'POST' });
      toast('已请求取消');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  document.querySelectorAll('.tabs button').forEach((btn) => {
    btn.addEventListener('click', () => setTab(btn.dataset.tab));
  });

  $('ai-send').addEventListener('click', aiSend);
  $('ai-input').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && !ev.isComposing) {
      ev.preventDefault();
      aiSend();
    }
  });

  $('ref-text').addEventListener('input', updateLyricCheck);
  $('gen-text').addEventListener('input', updateLyricCheck);

  $('btn-edit').addEventListener('click', submitEdit);
  $('btn-analyze').addEventListener('click', submitAnalyze);
  $('btn-suggest-pitch').addEventListener('click', suggestPitch);
  $('btn-melody').addEventListener('click', submitMelody);

  document.querySelectorAll('#mode-pills button').forEach((btn) => {
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  });

  bindSelection();
  bindRoll();

  window.addEventListener('resize', () => {
    if (state.peaks.min.length) drawWave($('overview'), state.peaks.min, state.peaks.max);
    if (state.detailPeaks) drawWave($('detail'), state.detailPeaks.min, state.detailPeaks.max);
    drawOverlay();
    drawRoll();
    if (state.lastCurve) drawCurve($('result-area'), state.lastCurve);
  });

  // 空格键播放/暂停
  window.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || e.code !== 'Space' ||
        e.target.closest?.('button, summary, input, textarea, select, a, [contenteditable]')) return;
    e.preventDefault();
    if (audio.paused) {
      if (hasSelection()) playFrom(state.path, state.sel.start, state.sel.end);
    } else {
      stopPlayback();
    }
  });
}

window.addEventListener('load', async () => {
  bindAll();
  updateLyricCheck();
  updateSelInfo();
  updateButtons();
  loadAgentInfo();

  const preset = new URLSearchParams(location.search).get('path');
  if (preset) {
    $('path').value = preset;
    openFile(preset);
  } else {
    refreshGpus();
  }
});
