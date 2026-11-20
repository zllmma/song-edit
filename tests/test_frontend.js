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
let failed = 0;
for (const r of results) {
  if (!r.ok) failed += 1;
  const detail = r.ok ? '' : `：得到 ${JSON.stringify(r.got)}，期望 ${JSON.stringify(r.expected)}`;
  console.log(`  ${r.ok ? '✔' : '✖'}  ${r.name}${detail}`);
}

process.exit(failed ? 1 : 0);
