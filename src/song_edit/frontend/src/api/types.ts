export interface Word {
  text: string;
  start: number;
  end: number;
}

export interface Sentence {
  index: number;
  text: string;
  start: number;
  end: number;
  words: Word[];
}

export interface NoteBlock {
  start: number;
  end: number;
  midi: number;
}

export interface F0Track {
  hopSec: number;
  /** Hz，无声帧为 0 */
  hz: Float32Array;
}

export interface MelSpec {
  hopSec: number;
  nMels: number;
  cols: number;
  fminHz: number;
  fmaxHz: number;
  binHz: number[];
  dbMin: number;
  dbMax: number;
  /** 行优先，bin0 为最低频，值 0–255 */
  u8: Uint8Array;
  /** 修后 Mel 真正重算过的时间段（节奏是整句 clip） */
  regions?: Array<[number, number]>;
}

export type IssueCategory = "rhythm" | "pitch" | "technique" | "timbre";
export type Severity = "high" | "mid" | "low";
export type RhythmSource = "beat_this_dbn" | "ioi";
export type RhythmSubdivision = 1 | 2 | 3 | 4 | 6;

export interface IssueMeta {
  rhythm_source?: RhythmSource | string;
  target_start?: number;
  beat_index?: number;
  beat_interval?: [number, number];
  subdivision?: RhythmSubdivision | number;
  decoding?: string;
  [key: string]: unknown;
}

export interface Issue {
  id: string;
  category: IssueCategory;
  type: string;
  severity: Severity;
  sentenceIndex: number;
  start: number;
  end: number;
  value: number;
  unit: string;
  midi?: number;
  /** 画在哪一层：f0=沿音高曲线，mel=频谱区域，time=歌词时间轴 */
  layer?: "f0" | "mel" | "time";
  title: string;
  detail: string;
  suggestion: string;
  fixable: boolean;
  fixed: boolean;
  meta?: IssueMeta;
}

export interface SongSection {
  start: number;
  end: number;
  label: string;
}

export interface AudioStem {
  id: string
  kind: string
  label?: string
  audioUrl: string
  updated?: boolean
  hasMidi?: boolean
  midiUrl?: string
}

export interface MidiNote {
  start: number
  end: number
  midi: number
  velocity: number
}

export interface StemMidiData {
  stem_id: string
  kind: string
  is_drum: boolean
  engine?: string
  notes: MidiNote[]
  midi_range: [number, number]
  note_count: number
  drum_labels?: Record<string, string>
}

export interface MusicProfileSummary {
  key?: { tonic?: string; mode?: string; name?: string; confidence?: number } | null
  bpm?: number | null
  time_signature?: string | null
  vocal_range?: {
    low?: number
    median?: number
    high?: number
    low_name?: string
    median_name?: string
    high_name?: string
  } | null
  chord_count?: number
}

export interface SongData {
  id: string;
  name: string;
  duration: number;
  bpm: number | null;
  timeSignature: string;
  sentences: Sentence[];
  sentencesFixed?: Sentence[];
  notes: NoteBlock[];
  sections?: SongSection[];
  stems?: AudioStem[];
  stemsFixed?: AudioStem[];
  f0Orig: F0Track;
  f0Fixed: F0Track;
  mel: MelSpec | null;
  melFixed: MelSpec | null;
  pipeline: string;
  accompVersion?: string;
  mixParams?: { vocalGain: number; accompGain: number };
  musicProfile?: MusicProfileSummary | null;
  /** 全曲波形包络（minimap 用） */
  waveform: Float32Array;
}

export const CATEGORY_LABEL: Record<IssueCategory, string> = {
  rhythm: "节奏",
  pitch: "音高",
  technique: "技巧",
  timbre: "音质",
};

export const CATEGORY_COLOR: Record<IssueCategory, string> = {
  rhythm: "#8c6717",
  pitch: "#b04059",
  technique: "#6e4db2",
  timbre: "#356bab",
};

/** 音高：value>0 要往上拉（偏低），value<0 要往下压（偏高）。 */
export const PITCH_UP_COLOR = "#3b61ae";
export const PITCH_DOWN_COLOR = "#b04059";

export const ISSUE_TYPE_COLOR: Record<string, string> = {
  半音纠错: "#6e4db2",
  音高偏离: "#b04059",
  颤音不平稳: "#a95928",
  长音: "#925d16",
  滑音不流畅: "#1e756e",
  长音楼梯: "#74439e",
  节奏抢拍: "#8c6717",
  节奏拖拍: "#4d58ae",
  节奏偏快: "#8c6717",
  节奏偏慢: "#4d58ae",
  气口过强: "#576784",
  齿音爆破: "#9b3b92",
  能量异常: "#287957",
};

export function issueColor(iss: {
  type: string;
  category: IssueCategory;
  value?: number;
}): string {
  if (iss.type === "半音纠错" || iss.type === "音高偏离") {
    return (iss.value ?? 0) >= 0 ? PITCH_UP_COLOR : PITCH_DOWN_COLOR;
  }
  return ISSUE_TYPE_COLOR[iss.type] || CATEGORY_COLOR[iss.category];
}

export function hexAlpha(hex: string, a: number): string {
  const n = hex.replace("#", "");
  const r = parseInt(n.slice(0, 2), 16);
  const g = parseInt(n.slice(2, 4), 16);
  const b = parseInt(n.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${a})`;
}

export const SEVERITY_COLOR: Record<Severity, string> = {
  high: "#b04059",
  mid: "#8f631a",
  low: "#28795f",
};

export const ISSUE_TYPE_GROUPS: Record<IssueCategory | "all", string[]> = {
  all: [],
  rhythm: ["节奏抢拍", "节奏拖拍"],
  pitch: ["半音纠错", "音高偏离", "长音楼梯"],
  technique: ["颤音不平稳", "长音", "滑音不流畅"],
  timbre: ["气口过强", "齿音爆破", "能量异常"],
};

export const ISSUE_TYPE_SHORT: Record<string, string> = {
  半音纠错: "升调",
  音高偏离: "音准",
  颤音不平稳: "颤音",
  长音: "长音",
  滑音不流畅: "滑音",
  长音楼梯: "楼梯",
  气口过强: "气口",
  齿音爆破: "齿音",
  能量异常: "能量",
  节奏抢拍: "抢拍",
  节奏拖拍: "拖拍",
  节奏偏快: "快了",
  节奏偏慢: "慢了",
};

/** 音高类按升降拆芯片。value>0 往上拉，value<0 往下压。 */
const PITCH_DIR_TYPES = new Set(["半音纠错", "音高偏离"]);

export function expandTypeChips(types: string[]): string[] {
  const out: string[] = [];
  for (const t of types) {
    if (PITCH_DIR_TYPES.has(t)) {
      out.push(`${t}:+`, `${t}:-`);
    } else {
      out.push(t);
    }
  }
  return out;
}

export function issueBucket(iss: { category: string; type: string }): IssueCategory {
  if (iss.type === "长音楼梯") return "pitch"
  return iss.category as IssueCategory
}

export function issueMatchesChip(
  iss: { type: string; value?: number },
  chip: string | "all",
): boolean {
  if (chip === "all") return true;
  if (chip.endsWith(":+") || chip.endsWith(":-")) {
    const type = chip.slice(0, -2);
    const up = chip.endsWith(":+");
    if (iss.type !== type) return false;
    const v = iss.value ?? 0;
    return up ? v >= 0 : v < 0;
  }
  return iss.type === chip;
}

export function typeChipLabel(chip: string): string {
  if (chip === "半音纠错:+") return "升调";
  if (chip === "半音纠错:-") return "降调";
  if (chip === "音高偏离:+") return "偏低";
  if (chip === "音高偏离:-") return "偏高";
  return ISSUE_TYPE_SHORT[chip] || chip;
}
