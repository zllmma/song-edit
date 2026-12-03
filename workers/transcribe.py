"""在 envs/asr 里跑：一段 16kHz 单声道 wav -> 文字。

结果写到 `--out` 指定的 JSON 文件，stdout 留给模型自己的日志——FireRedAsr2System
加载时话很多，混在 stdout 里没法解析。

开 VAD + ASR + PUNC。LID（语种识别）关着——输入本来就是中文人声。
标点模型缺失时主进程会传 --no-punc，退化成整段一行。
"""
from __future__ import annotations

import argparse
import json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--out", required=True, help="结果 JSON 写到哪")
    parser.add_argument("--no-vad", action="store_true",
                        help="整段当一句话，不按静音切")
    parser.add_argument("--no-punc", action="store_true",
                        help="不加标点（标点模型缺失时用）")
    parser.add_argument("--timestamps", action="store_true",
                        help="输出字级时间戳和 VAD 区间")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="ASR 批大小（默认 4）")
    args = parser.parse_args()

    from fireredasr2s import FireRedAsr2System, FireRedAsr2SystemConfig

    config = FireRedAsr2SystemConfig()
    config.enable_lid = False          # 输入本来就是中文人声
    config.enable_punc = not args.no_punc
    config.asr_batch_size = max(1, int(args.batch_size))
    if args.timestamps:
        config.asr_config.return_timestamp = True
    if args.no_vad:
        config.enable_vad = False

    system = FireRedAsr2System(config)
    result = system.process(args.wav)

    payload = {
        "text": (result.get("text") or "").strip(),
        "sentences": [
            {
                "start_ms": s.get("start_ms"),
                "end_ms": s.get("end_ms"),
                "text": (s.get("text") or "").strip(),
            }
            for s in result.get("sentences", [])
            if (s.get("text") or "").strip()
        ],
        "duration_s": result.get("dur_s"),
    }
    if args.timestamps:
        ignore = {"<blank>", "<sil>", "<s>", "</s>"}
        words = []
        for w in result.get("words") or []:
            text = (w.get("text") or "").strip()
            if not text or text in ignore:
                continue
            words.append({
                "start_ms": int(w["start_ms"]),
                "end_ms": int(w["end_ms"]),
                "text": text,
            })
        payload["words"] = words
        payload["vad_segments_ms"] = [
            [int(s), int(e)] for s, e in (result.get("vad_segments_ms") or [])
        ]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
