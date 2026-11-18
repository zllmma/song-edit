"""SoulX-Singer 谱（metadata JSON）的读写与音节分组。

上游 metadata 是一个 segment 列表，每个 segment 里逐 token 存了：
    text / phoneme / note_pitch / note_type / duration / f0 / time

直接按 token 编辑是不行的，因为 token 不等于「音节」：
    i=2  愿 59 type=2   ← 音节起点
    i=3  愿 61 type=3   ← 同音节的延续（melisma），不是新音节
    i=32 <SP> 56 type=1 ← 静音（这个 pitch 非 0 是上游预处理的瑕疵）

所以对外只暴露「音节」这一层：用户给 N 个音高，N 就是这段歌词的字数。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REST_PHONEME = "<SP>"
CONTINUATION_TYPE = 3


@dataclass
class Syllable:
    """一个音节：可能横跨多个 token（melisma）。"""

    index: int
    token_indices: list[int]
    text: str
    pitches: list[int]          # 与 token_indices 一一对应

    @property
    def pitch(self) -> int:
        """主音高（第一个 token 的音高）。"""
        return self.pitches[0]


@dataclass
class Score:
    """一个 segment 的谱。"""

    segment: dict                       # 原样保留，未知字段不丢
    syllables: list[Syllable]

    @property
    def pitch(self) -> list[int]:
        return [s.pitch for s in self.syllables]

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.syllables)

    @property
    def token_pitches(self) -> list[int]:
        return [int(x) for x in self.segment["note_pitch"].split()]

    @property
    def f0(self) -> list[float]:
        return [float(x) for x in self.segment.get("f0", "").split()]

    def with_token_pitches(self, token_pitches: dict[int, int]) -> dict:
        """返回替换了部分 token 音高的新 segment。"""
        pitches = self.token_pitches
        for idx, p in token_pitches.items():
            if not 0 <= idx < len(pitches):
                raise IndexError(f"token 下标越界：{idx}")
            pitches[idx] = int(p)
        seg = dict(self.segment)
        seg["note_pitch"] = " ".join(str(p) for p in pitches)
        return seg


# --------------------------------------------------------------------------
def parse_segment(segment: dict) -> Score:
    """把一个 segment 解析成音节结构。"""
    phonemes = segment["phoneme"].split()
    pitches = [int(x) for x in segment["note_pitch"].split()]
    types = [int(x) for x in segment.get("note_type", " ".join(["1"] * len(phonemes))).split()]
    texts = segment.get("text", " ".join(phonemes)).split()

    if not (len(phonemes) == len(pitches) == len(types) == len(texts)):
        raise ValueError(
            "metadata 字段长度不一致："
            f"phoneme={len(phonemes)} note_pitch={len(pitches)} "
            f"note_type={len(types)} text={len(texts)}"
        )

    syllables: list[Syllable] = []
    for i, (ph, p, t, tx) in enumerate(zip(phonemes, pitches, types, texts)):
        if ph == REST_PHONEME:
            continue
        # 音素识别出来了但音高没测到（气声、耳语）。当休止处理，
        # 否则移调会把它变成 0+n 这个假音高，check_range 直接炸。
        if p <= 0:
            continue
        if t == CONTINUATION_TYPE and syllables:
            syllables[-1].token_indices.append(i)
            syllables[-1].pitches.append(p)
        else:
            syllables.append(Syllable(len(syllables), [i], tx, [p]))
    return Score(segment=segment, syllables=syllables)


def load_score(path: str | Path) -> Score:
    """读 preprocess 产出的 metadata.json，取第一个 segment。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"{path} 里没有任何 segment")
    if len(data) > 1:
        # 我们的编辑区间都在 15s 以内，正常只会有一段；多段说明切分没合并
        raise ValueError(f"{path} 有 {len(data)} 段，预期 1 段（检查 max_merge_duration）")
    return parse_segment(data[0])


def write_metadata(segments: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(segments, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def pitch_range(score: Score, *, lo_pct: float = 5.0, hi_pct: float = 95.0) -> tuple[float, float]:
    """从 segment 自带的 f0 估出可用音域（MIDI）。没有 f0 就退回音节音高。"""
    import numpy as np

    f0 = [v for v in score.f0 if v > 0]
    if len(f0) >= 20:
        arr = np.asarray(f0, dtype=float)
        lo_hz, hi_hz = np.percentile(arr, lo_pct), np.percentile(arr, hi_pct)
        return 69 + 12 * np.log2(lo_hz / 440), 69 + 12 * np.log2(hi_hz / 440)
    p = [x for x in score.pitch if x > 0]
    if not p:
        return 36.0, 84.0
    return float(min(p)), float(max(p))
