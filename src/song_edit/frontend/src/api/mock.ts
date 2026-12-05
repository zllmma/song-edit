import type { Issue, NoteBlock, Sentence, SongData } from "./types";

/**
 * 示例数据生成：后端接口就绪前，用它演示完整交互。
 * 旋律 → 音符块 → 带颤音/毛刺的原始 F0 → 修复后 F0 → 问题清单。
 */

const HOP = 0.01; // 10ms 一帧

const LYRICS: string[][] = [
  ["你", "说", "把", "爱", "渐", "渐", "放", "下", "会", "走", "更", "远"],
  ["又", "何", "必", "去", "改", "变", "已", "错", "过", "的", "时", "间"],
  ["你", "用", "你", "的", "指", "尖", "阻", "止", "我", "说", "再", "见"],
  ["想", "象", "你", "在", "身", "边", "在", "完", "全", "失", "去", "之", "前"],
  ["你", "说", "把", "爱", "渐", "渐", "放", "下", "会", "走", "更", "远"],
  ["或", "许", "命", "运", "的", "签", "只", "让", "我", "们", "遇", "见"],
  ["只", "怪", "我", "不", "该", "用", "情", "太", "过", "缠", "绵"],
  ["让", "回", "忆", "在", "心", "里", "面", "慢", "慢", "沉", "淀"],
];

const SCALE = [57, 59, 60, 62, 64, 65, 67, 69, 71, 72]; // A3 起 C 大调附近

function mulberry(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const midiToHz = (m: number) => 440 * Math.pow(2, (m - 69) / 12);

interface BuildResult {
  song: SongData;
  issues: Issue[];
}

export function buildMockSong(): BuildResult {
  const rnd = mulberry(20260813);
  const sentences: Sentence[] = [];
  const notes: NoteBlock[] = [];
  const issues: Issue[] = [];

  let t = 1.2;
  let prevDeg = 4;
  LYRICS.forEach((chars, si) => {
    const words = chars.map((ch) => {
      const dur = 0.28 + rnd() * 0.5;
      const w = { text: ch, start: t, end: t + dur };
      t += dur + (rnd() < 0.12 ? 0.12 : 0.01);
      return w;
    });
    // 句尾长音
    words[words.length - 1].end += 0.55;
    t = words[words.length - 1].end + 0.9;

    sentences.push({
      index: si,
      text: chars.join(""),
      start: words[0].start,
      end: words[words.length - 1].end,
      words,
    });

    words.forEach((w) => {
      prevDeg = Math.max(1, Math.min(SCALE.length - 2, prevDeg + Math.round((rnd() - 0.5) * 3)));
      notes.push({ start: w.start, end: w.end, midi: SCALE[prevDeg] });
    });
  });

  const duration = t + 1.5;
  const nFrames = Math.ceil(duration / HOP);
  const orig = new Float32Array(nFrames);
  const fixed = new Float32Array(nFrames);

  // 计划注入的问题（相对句内音符）
  const plans: { si: number; wi: number; kind: string }[] = [
    { si: 0, wi: 3, kind: "flat" },        // 音高偏低
    { si: 1, wi: 7, kind: "wobble" },      // 颤音不平稳
    { si: 2, wi: 4, kind: "flat" },
    { si: 2, wi: 11, kind: "wobble" },
    { si: 3, wi: 9, kind: "gliss" },       // 滑音不流畅
    { si: 4, wi: 11, kind: "stair" },      // 长音楼梯
    { si: 5, wi: 2, kind: "rush" },        // 节奏抢拍
    { si: 6, wi: 8, kind: "flat" },
    { si: 6, wi: 10, kind: "wobble" },
    { si: 7, wi: 6, kind: "gliss" },
    { si: 7, wi: 9, kind: "breath" },      // 气口过强
  ];

  const noteAt = (si: number, wi: number) => {
    let idx = 0;
    for (let s = 0; s < si; s++) idx += LYRICS[s].length;
    return notes[idx + wi];
  };

  // 逐帧合成 F0
  notes.forEach((n, ni) => {
    const plan = plans.find((p) => {
      const target = noteAt(p.si, p.wi);
      return target === n;
    });
    const f0Center = n.midi;
    const startF = Math.floor(n.start / HOP);
    const endF = Math.floor(n.end / HOP);
    for (let f = startF; f < endF && f < nFrames; f++) {
      const rel = (f - startF) / Math.max(1, endF - startF);
      const time = f * HOP;
      // 基础：入音滑 + 微颤音 + 呼吸抖动
      let m = f0Center;
      if (rel < 0.12) m -= (0.12 - rel) * 6; // 起音从下方滑入
      m += Math.sin(2 * Math.PI * 5.5 * time) * 0.07 * Math.min(1, rel * 4);
      m += (rnd() - 0.5) * 0.04;
      let mf = f0Center + Math.sin(2 * Math.PI * 5.5 * time) * 0.06 * Math.min(1, rel * 4);
      if (rel < 0.12) mf -= (0.12 - rel) * 6;

      if (plan) {
        switch (plan.kind) {
          case "flat":
            m -= 0.45; // 低 45 cents
            break;
          case "wobble":
            m += Math.sin(2 * Math.PI * (3 + 4 * rel) * time) * 0.35 * rel;
            break;
          case "gliss":
            if (rel > 0.55 && rel < 0.85) m += Math.sin(rel * 40) * 0.5;
            break;
          case "stair":
            m += rel > 0.5 ? (rel > 0.75 ? 0.9 : 0.45) : 0;
            mf += rel > 0.5 ? (rel > 0.75 ? 1 : 0) : 0; // 修复后切成干净台阶
            break;
          case "rush":
            break;
        }
      }
      orig[f] = midiToHz(m);
      fixed[f] = midiToHz(mf);
    }
    void ni;
  });

  // 生成问题清单
  const KIND_META: Record<string, { cat: Issue["category"]; type: string; sev: Issue["severity"]; unit: string; value: () => number; detail: string; suggestion: string }> = {
    flat: { cat: "pitch", type: "音高偏低", sev: "high", unit: "cents", value: () => -45, detail: "稳定段中心明显低于目标音", suggestion: "将稳定段中心拉回目标音高（保留颤音起伏）" },
    wobble: { cat: "technique", type: "颤音不平稳", sev: "mid", unit: "cents", value: () => 32, detail: "颤音速率与深度不均匀", suggestion: "按当前 BPM 规整为均匀正弦颤音" },
    gliss: { cat: "technique", type: "滑音不流畅", sev: "mid", unit: "cents", value: () => 58, detail: "音间过渡出现折返毛刺", suggestion: "平滑过渡段，保留滑音方向" },
    stair: { cat: "pitch", type: "长音楼梯", sev: "low", unit: "级", value: () => 3, detail: "长音内部出现多个音高平台", suggestion: "按平台切分为子音符并分别对中" },
    rush: { cat: "rhythm", type: "节奏抢拍", sev: "high", unit: "ms", value: () => -120, detail: "该字起音早于网格约 120ms", suggestion: "温柔变速对齐词头，后续字顺势平移" },
    breath: { cat: "timbre", type: "气口过强", sev: "low", unit: "dB", value: () => 6, detail: "句间换气声能量偏高", suggestion: "对气口区间做音量衰减" },
  };

  plans.forEach((p, i) => {
    const n = noteAt(p.si, p.wi);
    const meta = KIND_META[p.kind]
    if (!meta) return;
    const word = sentences[p.si].words[p.wi];
    issues.push({
      id: `iss_${String(i).padStart(3, "0")}`,
      category: meta.cat,
      type: meta.type,
      severity: meta.sev,
      sentenceIndex: p.si,
      start: n.start,
      end: n.end,
      value: meta.value(),
      unit: meta.unit,
      title: `第${p.si + 1}句「${word.text}」 ${meta.type} ${Math.abs(meta.value())} ${meta.unit}`,
      detail: meta.detail,
      suggestion: meta.suggestion,
      fixable: true,
      fixed: false,
    });
  });

  // minimap 波形包络
  const wf = new Float32Array(800);
  for (let i = 0; i < wf.length; i++) {
    const time = (i / wf.length) * duration;
    const inSentence = sentences.some((s) => time >= s.start && time <= s.end);
    wf[i] = inSentence ? 0.35 + rnd() * 0.55 : 0.03 + rnd() * 0.05;
  }

  return {
    song: {
      id: "demo",
      name: "示例曲目（模拟数据）",
      duration,
      bpm: 100,
      timeSignature: "4/4",
      sentences,
      notes,
      f0Orig: { hopSec: HOP, hz: orig },
      f0Fixed: { hopSec: HOP, hz: fixed },
      mel: null,
      melFixed: null,
      pipeline: "mock",
      waveform: wf,
    },
    issues,
  };
}
