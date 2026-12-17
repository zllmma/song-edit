#!/usr/bin/env python3
"""多轨乐器分离 worker（Demucs htdemucs_6s）—— 运行在 envs/separate 中。

通常在混合模式下接收 MelBandRoformer 产出的 `accompaniment.wav`，将其细分为
`drums`、`bass`、`guitar`、`piano`、`other` 5 条乐器分轨；也可直接对整曲做 6 轨分离。

stdout 最后一行输出 JSON 收据，日志走 stderr。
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
    from ._common import make_logger, resolve_device
else:
    _workers_dir = str(Path(__file__).resolve().parent)
    _added = _workers_dir not in sys.path
    if _added:
        sys.path.insert(0, _workers_dir)
    try:
        from _common import make_logger, resolve_device
    finally:
        if _added and sys.path and sys.path[0] == _workers_dir:
            sys.path.pop(0)

log = make_logger("separate_multi")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Demucs htdemucs_6s 多轨分离")
    p.add_argument("--input", required=True, help="输入音频（伴奏或混音）")
    p.add_argument("--out-dir", required=True, help="输出目录")
    p.add_argument("--model", default="htdemucs_6s", help="Demucs 模型名（默认 htdemucs_6s）")
    p.add_argument("--device", default="auto", help="cuda / cpu / auto")
    p.add_argument("--subtype", default="PCM_24", help="wav 子类型")
    p.add_argument(
        "--fold-vocals-into-other",
        action="store_true",
        help="输入已是伴奏时，把 Demucs vocals 槽中的残余乐器能量并回 other，保持 5 轨能量守恒",
    )
    return p.parse_args()


def _resolve_device(req: str):
    import torch

    return torch.device(resolve_device(req))


def main() -> int:
    args = parse_args()
    inp = Path(args.input).resolve()
    if not inp.is_file():
        log(f"输入不存在：{inp}")
        return 2
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    device = _resolve_device(args.device)

    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    log(f"加载 {args.model} 到 {device}")
    model = get_model(args.model)
    model.to(device)
    model.eval()
    target_sr = int(model.samplerate)
    sources = list(model.sources)
    log(f"模型就绪（{time.time() - t0:.1f}s），sources={sources}, sr={target_sr}")

    data, sr = sf.read(str(inp), dtype="float32", always_2d=True)
    # soundfile: (samples, channels) -> torch: (channels, samples)
    wav = torch.from_numpy(data.T.copy())
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    ref = wav.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    norm = (wav - ref_mean) / ref_std

    t1 = time.time()
    with torch.no_grad():
        est = apply_model(
            model,
            norm.unsqueeze(0).to(device),
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )[0]
    est = est * ref_std + ref_mean
    est_np = est.cpu().numpy().astype(np.float32)  # (S, C, N)
    log(f"推理完成（{time.time() - t1:.1f}s）")

    stem_arrays: dict[str, np.ndarray] = {}
    for idx, name in enumerate(sources):
        stem_arrays[name] = est_np[idx]  # (C, N)

    if args.fold_vocals_into_other and "vocals" in stem_arrays:
        residual = stem_arrays.pop("vocals")
        if "other" in stem_arrays:
            stem_arrays["other"] = stem_arrays["other"] + residual
        else:
            stem_arrays["other"] = residual

    # 统一增益防削波（所有分轨同乘，保持相对平衡）
    peak = max(float(np.abs(arr).max()) for arr in stem_arrays.values()) if stem_arrays else 0.0
    gain = (0.999 / peak) if peak > 1.0 else 1.0

    written: dict[str, str] = {}
    preferred_order = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    ordered_names = [n for n in preferred_order if n in stem_arrays] + [
        n for n in stem_arrays if n not in preferred_order
    ]
    for name in ordered_names:
        arr = np.ascontiguousarray((stem_arrays[name] * gain).T, dtype=np.float32)
        dst = out_dir / f"{name}.wav"
        sf.write(str(dst), arr, target_sr, subtype=args.subtype)
        written[name] = str(dst.resolve())

    receipt = {
        "input": str(inp),
        "model": args.model,
        "out_sr": target_sr,
        "channels": 2,
        "duration_s": round(wav.shape[1] / float(target_sr), 4),
        "stems": written,
        "gain_applied": round(float(gain), 6),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
