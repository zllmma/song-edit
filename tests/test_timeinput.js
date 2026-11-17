/**
 * 起止时间输入框的纯逻辑测试。
 *
 * 这些逻辑嵌在 app.js 里，没有构建步骤也没有模块系统，所以这里直接
 * 从源文件里把 applyTimeInputs 抠出来，用假的 state / DOM 跑一遍。
 * 测的是真代码，不是抄一份逻辑出来对答案。
 *
 *     node tests/test_timeinput.js
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(ROOT, 'src/song_edit/gui/static/app.js'), 'utf8');
const match = source.match(/function applyTimeInputs\(\) \{[\s\S]*?\n\}/);
if (!match) {
  console.error('在 app.js 里找不到 applyTimeInputs，可能被改名了');
  process.exit(1);
}

const DURATION = 244.968;
const els = { 'sel-start': { value: '' }, 'sel-end': { value: '' } };
const state = { duration: DURATION, sel: { start: 0, end: 0, active: false } };
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const noop = () => {};

const factory = new Function(
  'state', '$', 'clamp', 'drawOverlay', 'updateSelInfo', 'refreshDetail', 'invalidateMelody',
  `${match[0]}\nreturn applyTimeInputs;`,
);
const apply = factory(state, (id) => els[id], clamp, noop, noop, noop, noop);

function reset() {
  state.sel = { start: 0, end: 0, active: false };
  els['sel-start'].value = '';
  els['sel-end'].value = '';
}

function set(startValue, endValue) {
  els['sel-start'].value = startValue;
  els['sel-end'].value = endValue;
}

function current() {
  if (!state.sel.active) return 'inactive';
  return `${state.sel.start.toFixed(2)}-${state.sel.end.toFixed(2)}`;
}

const cases = [
  ['未选区只填起点 69.66', () => { reset(); set('69.66', ''); apply(); }, '69.66-74.66'],
  ['接着填终点 83.18', () => { set('69.66', '83.18'); apply(); }, '69.66-83.18'],
  ['未选区只填终点 100', () => { reset(); set('', '100'); apply(); }, '0.00-100.00'],
  ['超出文件时长', () => { reset(); set('200', '300'); apply(); }, '200.00-244.97'],
  ['起止写反自动交换', () => { reset(); set('90', '83'); apply(); }, '83.00-90.00'],
  ['完全重合就先不动', () => { reset(); set('10', '10'); apply(); }, 'inactive'],
  ['负数起点夹到 0', () => { reset(); set('-5', '20'); apply(); }, '0.00-20.00'],
  ['空输入不改选区', () => { reset(); set('', ''); apply(); }, 'inactive'],
];

let failed = 0;
for (const [name, run, expected] of cases) {
  run();
  const got = current();
  const ok = got === expected;
  if (!ok) failed += 1;
  console.log(`  ${ok ? '✔' : '✖'}  ${name}${ok ? '' : `：得到 ${got}，期望 ${expected}`}`);
}

process.exit(failed ? 1 : 0);
