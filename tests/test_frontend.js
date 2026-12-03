/**
 * 前端纯逻辑测试。
 *
 * app.js 没有构建步骤也没有模块系统，所以这里直接从源文件里把函数抠出来，
 * 用假的 state / DOM / canvas 跑一遍。测的是真代码，不是抄一份逻辑对答案。
 *
 *     node tests/test_frontend.js
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(ROOT, 'src/song_edit/gui/static/app.js'), 'utf8');

function extract(pattern, what) {
  const match = source.match(pattern);
  if (!match) {
    console.error(`在 app.js 里找不到 ${what}，可能被改名了`);
    process.exit(1);
  }
  return match[0];
}

const results = [];
function check(name, fn, expected) {
  let got;
  try {
    got = fn();
  } catch (err) {
    got = `抛异常: ${err.message}`;
  }
  const ok = JSON.stringify(got) === JSON.stringify(expected);
  results.push({ name, ok, got, expected });
}

// ==========================================================================
// applyTimeInputs：起止时间输入框
// ==========================================================================
const applySrc = extract(/function applyTimeInputs\(\) \{[\s\S]*?\n\}/, 'applyTimeInputs');
const DURATION = 244.968;
const els = { 'sel-start': { value: '' }, 'sel-end': { value: '' } };
const state = { duration: DURATION, sel: { start: 0, end: 0, active: false } };
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const noop = () => {};

const apply = new Function(
  'state', '$', 'clamp', 'drawOverlay', 'updateSelInfo', 'refreshDetail', 'invalidateMelody',
  `${applySrc}\nreturn applyTimeInputs;`,
)(state, (id) => els[id], clamp, noop, noop, noop, noop);

function resetSel() {
  state.sel = { start: 0, end: 0, active: false };
  els['sel-start'].value = '';
  els['sel-end'].value = '';
}
function setInputs(startValue, endValue) {
  els['sel-start'].value = startValue;
  els['sel-end'].value = endValue;
}
function currentSel() {
  if (!state.sel.active) return 'inactive';
  return `${state.sel.start.toFixed(2)}-${state.sel.end.toFixed(2)}`;
}

check('只填起点时补 5 秒终点', () => {
  resetSel(); setInputs('69.66', ''); apply(); return currentSel();
}, '69.66-74.66');

check('接着填终点', () => {
  setInputs('69.66', '83.18'); apply(); return currentSel();
}, '69.66-83.18');

check('只填终点时起点取 0', () => {
  resetSel(); setInputs('', '100'); apply(); return currentSel();
}, '0.00-100.00');

check('超出文件时长夹到末尾', () => {
  resetSel(); setInputs('200', '300'); apply(); return currentSel();
}, '200.00-244.97');

check('起止写反自动交换', () => {
  resetSel(); setInputs('90', '83'); apply(); return currentSel();
}, '83.00-90.00');

check('完全重合就先不动', () => {
  resetSel(); setInputs('10', '10'); apply(); return currentSel();
}, 'inactive');

check('负数起点夹到 0', () => {
  resetSel(); setInputs('-5', '20'); apply(); return currentSel();
}, '0.00-20.00');

check('两个框都清空不动选区', () => {
  resetSel(); setInputs('', ''); apply(); return currentSel();
}, 'inactive');

// ==========================================================================
// dirOf：浏览弹窗的起始目录
// ==========================================================================
const dirSrc = extract(/function dirOf\(path\) \{[\s\S]*?\n\}/, 'dirOf');
const dirOf = new Function(`${dirSrc}\nreturn dirOf;`)();

check('dirOf 取目录', () => dirOf('outputs/audio/final_mix.wav'), 'outputs/audio');
check('dirOf 没有斜杠时返回空', () => dirOf('song.wav'), '');
check('dirOf 空串返回空', () => dirOf(''), '');
check('dirOf 尾部斜杠', () => dirOf('outputs/audio/'), 'outputs/audio');

// ==========================================================================
// nudgeSelection：±50ms 微调选区端点
// ==========================================================================
const nudgeSrc = extract(/function nudgeSelection\(side, delta\) \{[\s\S]*?\n\}/, 'nudgeSelection');

function makeNudge(start, end, duration = 244.968, active = true) {
  const st = { duration, sel: { start, end, active } };
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const hasSelection = () => st.sel.active && st.sel.end - st.sel.start > 0.02;
  const fn = new Function(
    'state', 'clamp', 'hasSelection',
    `${nudgeSrc}\nreturn nudgeSelection;`,
  )(st, clamp, hasSelection);
  return { st, fn };
}

check('起点 +50ms', () => {
  const { st, fn } = makeNudge(10, 23.52);
  fn('start', 0.05);
  return st.sel.start;
}, 10.05);

check('起点连点 3 次不累积浮点误差', () => {
  const { st, fn } = makeNudge(10, 23.52);
  fn('start', 0.05); fn('start', 0.05); fn('start', 0.05);
  return st.sel.start;
}, 10.15);

check('起点不能小于 0', () => {
  const { st, fn } = makeNudge(0.03, 10);
  fn('start', -0.05);
  return st.sel.start;
}, 0);

check('起点不能顶到终点', () => {
  const { st, fn } = makeNudge(10, 10.1);
  fn('start', 0.05); fn('start', 0.05); fn('start', 0.05);
  return st.sel.start;
}, 10.08);

check('终点 +50ms', () => {
  const { st, fn } = makeNudge(10, 23.52);
  fn('end', 0.05);
  return st.sel.end;
}, 23.57);

check('终点不能超过文件时长', () => {
  const { st, fn } = makeNudge(240, 244.95);
  fn('end', 0.05);
  return st.sel.end;
}, 244.968);

check('终点不能压到起点', () => {
  const { st, fn } = makeNudge(10, 10.1);
  fn('end', -0.05); fn('end', -0.05); fn('end', -0.05);
  return st.sel.end;
}, 10.02);

check('没有选区时不动', () => {
  const { st, fn } = makeNudge(0, 0, 244.968, false);
  const changed = fn('start', 0.05);
  return [changed, st.sel.start];
}, [false, 0]);

// ==========================================================================
// 旋律预览：invert / retrograde 的前端算法要和后端算得一样
// ==========================================================================
const medianSrc = extract(/function median\(values\) \{[\s\S]*?\n\}/, 'median');
const invertSrc = extract(/function previewInvert\(slots, syllables\) \{[\s\S]*?\n\}/, 'previewInvert');
const retroSrc = extract(/function previewRetrograde\(slots\) \{[\s\S]*?\n\}/, 'previewRetrograde');

const { previewInvert, previewRetrograde } = new Function(
  `${medianSrc}\n${invertSrc}\n${retroSrc}\n` +
  'return { previewInvert, previewRetrograde };',
)();

// 三个音节，第一个带转音（两根柱子）
const demoSlots = [
  { i: 0, syl: 0, orig: 60 },
  { i: 1, syl: 0, orig: 62 },
  { i: 2, syl: 1, orig: 64 },
  { i: 3, syl: 2, orig: 65 },
];
const demoSyllables = [{ i: 0, orig: 60 }, { i: 1, orig: 64 }, { i: 2, orig: 65 }];

check('反转：以音节主音高的中位数为轴', () => {
  // median([60,64,65]) = 64，2*64 - [60,62,64,65] = [68,66,64,63]
  return previewInvert(demoSlots, demoSyllables);
}, [68, 66, 64, 63]);

check('反转：中位数落在 .5 也不偏', () => {
  // median([60,61]) = 60.5，2*60.5 = 121，整数，round 没歧义
  const slots = [{ i: 0, syl: 0, orig: 60 }, { i: 1, syl: 1, orig: 61 }];
  const sylls = [{ i: 0, orig: 60 }, { i: 1, orig: 61 }];
  return previewInvert(slots, sylls);
}, [61, 60]);

check('倒序：主音高序列反转', () => {
  // 主音 [60,64,65] -> [65,64,60]
  return previewRetrograde(demoSlots);
}, [65, 67, 64, 60]);

check('倒序：转音音程不变', () => {
  const out = previewRetrograde(demoSlots);
  // 原音节 0 是 60->62（+2），反转后应该还是 +2
  return out[1] - out[0];
}, 2);

// ==========================================================================
// fitCanvas：面板隐藏时不能把 canvas 属性写成 0
// ==========================================================================
const fitSrc = extract(/function fitCanvas\(cv\) \{[\s\S]*?\n\}/, 'fitCanvas');

function makeCanvas(clientWidth, clientHeight) {
  return {
    width: 300,          // canvas 元素的出厂默认值
    height: 150,
    clientWidth,
    clientHeight,
    transformed: false,
    getContext() {
      const self = this;
      return {
        setTransform() { self.transformed = true; },
      };
    },
  };
}

function runFit(cv, dpr) {
  const fit = new Function('window', `return (${fitSrc});`)({ devicePixelRatio: dpr });
  return fit(cv);
}

check('正常尺寸按 dpr 放大', () => {
  const cv = makeCanvas(800, 210);
  runFit(cv, 2);
  return [cv.width, cv.height];
}, [1600, 420]);

check('dpr=1 时 1:1', () => {
  const cv = makeCanvas(800, 210);
  runFit(cv, 1);
  return [cv.width, cv.height];
}, [800, 210]);

check('面板隐藏(0 尺寸)不写坏属性', () => {
  const cv = makeCanvas(0, 0);
  runFit(cv, 2);
  return [cv.width, cv.height];
}, [300, 150]);

check('隐藏后展开能恢复尺寸', () => {
  const cv = makeCanvas(800, 210);
  runFit(cv, 1);
  cv.clientWidth = 0; cv.clientHeight = 0;
  runFit(cv, 1);
  cv.clientWidth = 800; cv.clientHeight = 210;
  runFit(cv, 1);
  return [cv.width, cv.height];
}, [800, 210]);

check('属性被改坏时能纠正回来', () => {
  const cv = makeCanvas(800, 210);
  runFit(cv, 1);
  cv.width = 12345;                    // 故意改坏，看它会不会被纠正
  runFit(cv, 1);
  return cv.width;
}, 800);

// ==========================================================================
// AI 指令：SSE 切帧、计划摘要、逐音节展开
// ==========================================================================
const sseSrc = extract(/function sseParse\(buffer\) \{[\s\S]*?\n\}/, 'sseParse');
const sseParse = new Function(`${sseSrc}\nreturn sseParse;`)();

check('SSE：两帧一起到', () => {
  const r = sseParse('data: {"type":"status"}\n\ndata: {"type":"plan"}\n\n');
  return [r.events.map((e) => e.type), r.rest];
}, [['status', 'plan'], '']);

check('SSE：半截帧留在 rest 里', () => {
  const r = sseParse('data: {"type":"tool","text":"识别"}\n\ndata: {"type":"pl');
  return [r.events.length, r.rest];
}, [1, 'data: {"type":"pl']);

check('SSE：中文和多行不像 JSON 的帧不炸', () => {
  const r = sseParse('data: {"say":"升三度"}\n\n: keep-alive\n\n');
  return [r.events.length, r.events[0].say, r.rest];
}, [1, '升三度', '']);

const summarySrc = extract(/function agentPlanSummary\(plan\) \{[\s\S]*?\n\}/, 'agentPlanSummary');
const agentPlanSummary = new Function(`${summarySrc}\nreturn agentPlanSummary;`)();

check('摘要：改旋律移调带正负号', () => [
  agentPlanSummary({ action: 'melody', melody: { mode: 'transpose', transpose: 3 } }),
  agentPlanSummary({ action: 'melody', melody: { mode: 'transpose', transpose: -2 } }),
], ['改旋律：整体移调 +3 半音', '改旋律：整体移调 -2 半音']);

check('摘要：其余三种模式', () => [
  agentPlanSummary({ action: 'melody', melody: { mode: 'invert' } }),
  agentPlanSummary({ action: 'melody', melody: { mode: 'retrograde' } }),
  agentPlanSummary({ action: 'melody', melody: { mode: 'notes', notes: [1, 2, 3] } }),
], ['改旋律：轮廓反转', '改旋律：音高倒序', '改旋律：逐音指定 3 个音高']);

check('摘要：改词数句子，none 是空串', () => [
  agentPlanSummary({ action: 'lyric', lyric: { gen: ['一', '二'] } }),
  agentPlanSummary({ action: 'none', say: '你想改成什么？' }),
  agentPlanSummary(null),
], ['改词：2 句新词', '', '']);

check('摘要：选中区间、去静音、分离、混音', () => [
  agentPlanSummary({ action: 'select', interval: [12.3, 18.4] }),
  agentPlanSummary({ action: 'trim' }),
  agentPlanSummary({ action: 'separate' }),
  agentPlanSummary({ action: 'mix', mix: { mode: 'stems' } }),
], ['选中区间：12.30–18.40s', '去首尾静音', '分离人声与伴奏', '混回成品（stems）']);

const expandSrc = extract(/function expandSyllablePitches\(notes, slots\) \{[\s\S]*?\n\}/, 'expandSyllablePitches');
const expandSyllablePitches = new Function(`${expandSrc}\nreturn expandSyllablePitches;`)();

// 春(60,62) 眠(64) 不(65,67)：逐音节给 [72,74,76]，转音沿用原唱音程
const SLOTS = [
  { i: 0, syl: 0, orig: 60 }, { i: 1, syl: 0, orig: 62 },
  { i: 2, syl: 1, orig: 64 },
  { i: 3, syl: 2, orig: 65 }, { i: 4, syl: 2, orig: 67 },
];

check('逐音节展开成逐槽：转音跟随', () => expandSyllablePitches([72, 74, 76], SLOTS),
  [72, 74, 74, 76, 78]);

check('逐音节展开：缺项时保留原音高', () => expandSyllablePitches([72], SLOTS),
  [72, 74, 64, 65, 67]);

// ==========================================================================
// 整曲词轴选区：划字范围、原词提取、边界吸附、密集标签折叠
// ==========================================================================
const spanSrc = extract(/function rangeFromWordSpan\(words, a, b\) \{[\s\S]*?\n\}/, 'rangeFromWordSpan');
const extractLyricsSrc = extract(/function extractLyricsForRange\(timeline, start, end\) \{[\s\S]*?\n\}/, 'extractLyricsForRange');
const snapSrc = extract(/function snapTimeToBoundary\(t, points, tolerance\) \{[\s\S]*?\n\}/, 'snapTimeToBoundary');
const labelsSrc = extract(/function visibleWordLabels\(words, start, end, widthPx, minGapPx = 18\) \{[\s\S]*?\n\}/, 'visibleWordLabels');

const {
  rangeFromWordSpan,
  extractLyricsForRange,
  snapTimeToBoundary,
  visibleWordLabels,
} = new Function(
  `${spanSrc}\n${extractLyricsSrc}\n${snapSrc}\n${labelsSrc}\n` +
  'return { rangeFromWordSpan, extractLyricsForRange, snapTimeToBoundary, visibleWordLabels };',
)();

const TL_WORDS = [
  { index: 0, text: '春', start: 1.0, end: 1.4, sentence: 0 },
  { index: 1, text: '眠', start: 1.4, end: 1.9, sentence: 0 },
  { index: 2, text: '不', start: 1.9, end: 2.3, sentence: 0 },
  { index: 3, text: '处', start: 3.0, end: 3.4, sentence: 1 },
  { index: 4, text: '处', start: 3.4, end: 3.9, sentence: 1 },
];

check('划字选区：反向拖选自动规范化', () => rangeFromWordSpan(TL_WORDS, 3, 1),
  { lo: 1, hi: 3, start: 1.4, end: 3.4 });

check('划字选区：越界下标夹到合法范围', () => rangeFromWordSpan(TL_WORDS, -2, 99),
  { lo: 0, hi: 4, start: 1.0, end: 3.9 });

check('提取选区原词：按句子分组且按中点/重叠判断', () =>
  extractLyricsForRange({ words: TL_WORDS }, 1.45, 3.65),
['眠不', '处处']);

check('边界吸附：容差内吸附最近点，超出不变', () => [
  snapTimeToBoundary(1.86, [1.0, 1.9, 3.0], 0.1),
  snapTimeToBoundary(2.5, [1.0, 1.9, 3.0], 0.1),
], [1.9, 2.5]);

check('放大波形字标：太挤时隐藏部分文字但保留竖线位置', () => {
  const dense = [
    { index: 0, text: '一', start: 1.00, end: 1.05 },
    { index: 1, text: '二', start: 1.05, end: 1.10 },
    { index: 2, text: '三', start: 1.50, end: 1.80 },
  ];
  const out = visibleWordLabels(dense, 1.0, 2.0, 200, 18);
  return out.map((x) => [x.text, x.showText]);
}, [['一', true], ['二', false], ['三', true]]);

// ==========================================================================
// AI 助手自动点击生成：判定逻辑与保护分支
// ==========================================================================
const autoExecSrc = extract(
  /function shouldAutoExecutePlan\(plan, ctx = \{\}\) \{[\s\S]*?\n\}/,
  'shouldAutoExecutePlan',
);
const shouldAutoExecutePlan = new Function(`${autoExecSrc}\nreturn shouldAutoExecutePlan;`)();

check('自动生成：改词与改旋律默认触发', () => [
  shouldAutoExecutePlan({ action: 'lyric', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, selValid: true, hasScore: false }),
  shouldAutoExecutePlan({ action: 'melody', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, selValid: true, hasScore: true }),
], [
  { run: true, kind: 'lyric', reason: '' },
  { run: true, kind: 'melody', reason: '' },
]);

check('自动生成：模型说 execute=false 或用户关掉开关时不触发', () => [
  shouldAutoExecutePlan({ action: 'lyric', execute: false },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, selValid: true }).run,
  shouldAutoExecutePlan({ action: 'lyric', execute: true },
    { filled: true, autoRunEnabled: false, running: false, sameContext: true, selValid: true }).run,
], [false, false]);

check('自动生成：切歌/运行中/缺谱面/action=none 时拦住', () => [
  shouldAutoExecutePlan({ action: 'lyric', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: false, selValid: true }).run,
  shouldAutoExecutePlan({ action: 'lyric', execute: true },
    { filled: true, autoRunEnabled: true, running: true, sameContext: true, selValid: true }).run,
  shouldAutoExecutePlan({ action: 'melody', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, selValid: true, hasScore: false }).run,
  shouldAutoExecutePlan({ action: 'none', execute: false },
    { filled: false, autoRunEnabled: true, running: false, sameContext: true, selValid: true }).run,
], [false, false, false, false]);

check('自动生成：select 不自动执行，trim/separate/mix 按前提触发', () => [
  shouldAutoExecutePlan({ action: 'select', interval: [1, 5] },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true }).run,
  shouldAutoExecutePlan({ action: 'separate', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true }),
  shouldAutoExecutePlan({ action: 'trim', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, hasSelection: false }).run,
  shouldAutoExecutePlan({ action: 'mix', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, canMix: false }).run,
  shouldAutoExecutePlan({ action: 'mix', execute: true },
    { filled: true, autoRunEnabled: true, running: false, sameContext: true, canMix: true }),
], [
  false,
  { run: true, kind: 'separate', reason: '' },
  false,
  false,
  { run: true, kind: 'mix', reason: '' },
]);

// ==========================================================================
// 历史列表：参数摘要与筛选
// ==========================================================================
const splitPipeSrc = extract(/function splitPipeLines\(text\) \{[\s\S]*?\n\}/, 'splitPipeLines');
const histSumSrc = extract(/function formatHistorySummary\(row\) \{[\s\S]*?\n\}/, 'formatHistorySummary');
const histMatchSrc = extract(/function historyMatchesFilter\(row, kindFilter, query\) \{[\s\S]*?\n\}/, 'historyMatchesFilter');

const { splitPipeLines, formatHistorySummary, historyMatchesFilter } = new Function(
  `${splitPipeSrc}\n${histSumSrc}\n${histMatchSrc}\n` +
  'return { splitPipeLines, formatHistorySummary, historyMatchesFilter };',
)();

check('splitPipeLines：支持竖线和换行拆句', () => [
  splitPipeLines('春眠不觉晓|处处闻啼鸟'),
  splitPipeLines('夜来风雨声\n\n花落知多少'),
  splitPipeLines(''),
], [
  ['春眠不觉晓', '处处闻啼鸟'],
  ['夜来风雨声', '花落知多少'],
  [],
]);

check('formatHistorySummary：改词和改旋律摘要与参数', () => {
  const editSum = formatHistorySummary({
    kind: 'edit',
    title: '光良_-_童话_92bda736',
    params: { ref_text: '原词一|原词二', gen_text: '新词一|新词二', seed: 42, nfe_step: 32, cfg_strength: 3.0, t_shift: 0.5 },
  });
  const melSum = formatHistorySummary({
    kind: 'melody',
    title: 'By2_-_我知道_afaad772',
    params: { plan: { kind: 'transpose', value: 3 }, control: 'score', fp16: true },
  });
  return [
    editSum.title,
    editSum.subtitle,
    editSum.paramsText.includes('seed=42') && editSum.paramsText.includes('cfg=3'),
    melSum.title,
    melSum.subtitle,
    melSum.paramsText,
  ];
}, [
  '光良_-_童话',
  '原词一 / 原词二 → 新词一 / 新词二',
  true,
  'By2_-_我知道',
  '整体移调 +3 半音',
  'score · fp16',
]);

check('historyMatchesFilter：按类型与关键词过滤', () => {
  const rowEdit = {
    kind: 'edit',
    title: '童话_1234abcd',
    run: 'r1',
    params: { ref_text: '天使', gen_text: '精灵' },
  };
  const rowMel = {
    kind: 'melody',
    title: '童话_1234abcd',
    run: 'r2',
    params: { plan: { kind: 'transpose', value: -4 } },
  };
  return [
    historyMatchesFilter(rowEdit, 'all', '精灵'),
    historyMatchesFilter(rowEdit, 'melody', '精灵'),
    historyMatchesFilter(rowMel, 'melody', '-4'),
    historyMatchesFilter(rowMel, 'melody', '精灵'),
  ];
}, [true, false, true, false]);

// ==========================================================================
let failed = 0;
for (const r of results) {
  if (!r.ok) failed += 1;
  const detail = r.ok ? '' : `：得到 ${JSON.stringify(r.got)}，期望 ${JSON.stringify(r.expected)}`;
  console.log(`  ${r.ok ? '✔' : '✖'}  ${r.name}${detail}`);
}

process.exit(failed ? 1 : 0);
