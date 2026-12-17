#!/usr/bin/env python3
"""人声/伴奏分离 worker —— 必须在 envs/yingmusic 里运行。

上游 `infer_api.py` 把 Separator 藏在合成流程里，没有独立的分离入口，
所以这里直接包一层。调用方是 `src/song_edit/separate.py`：

    cd libs/YingMusic-Singer-Plus
    PYTHONPATH=. ../../envs/yingmusic/.venv/bin/python ../../workers/separate.py \\
        --input 歌.wav --out-dir /path/sep \\
        --config ../../pretrained/YingMusic-Singer-Plus/ckpts/config_vocals_mel_band_roformer_kj.yaml \\
        --checkpoint ../../pretrained/YingMusic-Singer-Plus/ckpts/MelBandRoformer.ckpt

约束：
- cwd 必须是 libs/YingMusic-Singer-Plus，且 PYTHONPATH 指向它（靠 `src.` 前缀导入）。
- stdout 只输出一行 JSON 收据，日志一律走 stderr，方便调用方解析。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

if __package__:
    from ._common import make_logger
else:
    _workers_dir = str(Path(__file__).resolve().parent)
    _added = _workers_dir not in sys.path
    if _added:
        sys.path.insert(0, _workers_dir)
    try:
        from _common import make_logger
    finally:
        if _added and sys.path and sys.path[0] == _workers_dir:
            sys.path.pop(0)

log = make_logger("separate")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MelBandRoformer 人声/伴奏分离")
    p.add_argument("--input", required=True, help="输入混音")
    p.add_argument("--out-dir", required=True, help="输出目录")
    p.add_argument("--config", required=True, help="roformer 的 yaml 配置")
    p.add_argument("--checkpoint", required=True, help=".ckpt 权重")
    p.add_argument("--device", default="cuda", help="cuda / cpu / auto")
    p.add_argument("--subtype", default="PCM_24", help="wav 子类型")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    inp = Path(args.input)
    if not inp.is_file():
        log(f"输入不存在：{inp}")
        return 2
    for p in (args.config, args.checkpoint):
        if not Path(p).is_file():
            log(f"缺少分离器文件：{p}")
            return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torchaudio

    t0 = time.time()
    wav, sr = torchaudio.load(str(inp))
    log(f"输入 {inp.name}  {sr}Hz  {wav.shape[0]}ch  {wav.shape[1] / sr:.2f}s")

    from src.third_party.MusicSourceSeparationTraining.inference_api import Separator

    sep = Separator(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    log(f"分离器就绪，耗时 {time.time() - t0:.1f}s，开始分离")

    t1 = time.time()
    vocals, inst, out_sr = sep.separate(wav, sr)
    log(f"分离完成，耗时 {time.time() - t1:.1f}s，输出 {out_sr}Hz")

    # 上游返回 (channels, samples)，soundfile 要 (samples, channels)
    vocals = np.ascontiguousarray(np.asarray(vocals).T, dtype=np.float32)
    inst = np.ascontiguousarray(np.asarray(inst).T, dtype=np.float32)

    # 两轨用同一个增益，保持相对平衡；只在过载时降
    peak = float(max(np.abs(vocals).max(), np.abs(inst).max()))
    gain = (0.999 / peak) if peak > 1.0 else 1.0
    if gain != 1.0:
        log(f"峰值 {peak:.3f} > 1.0，两轨同降 {20 * np.log10(gain):+.2f} dB")
        vocals *= gain
        inst *= gain

    vocals_path = out_dir / "vocals.wav"
    accomp_path = out_dir / "accompaniment.wav"
    sf.write(str(vocals_path), vocals, int(out_sr), subtype=args.subtype)
    sf.write(str(accomp_path), inst, int(out_sr), subtype=args.subtype)

    receipt = {
        "input": str(inp.resolve()),
        "out_sr": int(out_sr),
        "channels": int(vocals.shape[1]),
        "duration_s": round(vocals.shape[0] / out_sr, 4),
        "vocals": str(vocals_path.resolve()),
        "accompaniment": str(accomp_path.resolve()),
        "gain_applied": round(float(gain), 6),
        "elapsed_s": round(time.time() - t0, 2),
    }
    # 只把这行给 stdout，调用方按最后一行解析
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                                        # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
