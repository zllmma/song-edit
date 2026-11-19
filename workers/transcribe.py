"""在 envs/asr 里跑：一段 16kHz 单声道 wav -> 文字。

结果写到 `--out` 指定的 JSON 文件，stdout 留给模型自己的日志——FireRedAsr2System
加载时话很多，混在 stdout 里没法解析。

只开 VAD + ASR：LID（语种识别）和 PUNC（标点）的权重没下，而且输入本来就是
中文人声、断句按 VAD 段来就够用了。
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
    args = parser.parse_args()

    from fireredasr2s import FireRedAsr2System, FireRedAsr2SystemConfig

    config = FireRedAsr2SystemConfig()
    config.enable_lid = False
    config.enable_punc = False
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
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
