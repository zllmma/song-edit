#!/usr/bin/env python3
"""多轨乐器分离 worker（BS-Roformer-SW 6-stem）—— 运行在 envs/yingmusic 中。

复用 `libs/YingMusic-Singer-Plus/src/third_party/MusicSourceSeparationTraining`
的原生 BSRoformer + demix 推理框架，将音频拆分为 6 轨：
`vocals`、`drums`、`bass`、`guitar`、`piano`、`other`。

在混合模式下接收 MelBandRoformer 产出的 `accompaniment.wav` 并开启
`--fold-vocals-into-other`，将残余 vocals 槽能量并回 `other`，输出 5 条乐器轨。

stdout 最后一行输出 JSON 收据，日志走 stderr。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings
from argparse import Namespace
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

warnings.filterwarnings("ignore")

log = make_logger("separate_bsroformer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BS-Roformer-SW 6 轨分离")
    p.add_argument("--input", required=True, help="输入音频（伴奏或混音）")
    p.add_argument("--out-dir", required=True, help="输出目录")
    p.add_argument("--config", required=True, help="BS-Roformer yaml 配置文件")
    p.add_argument("--checkpoint", required=True, help="BS-Roformer .ckpt 权重文件")
    p.add_argument("--device", default="auto", help="cuda / cpu / auto")
    p.add_argument("--subtype", default="PCM_24", help="wav 子类型")
    p.add_argument(
        "--fold-vocals-into-other",
        action="store_true",
        help="输入已是伴奏时，把 vocals 槽中的残余乐器能量并回 other，保持 5 轨能量守恒",
    )
    return p.parse_args()


def _resolve_device(req: str):
    import torch

    return torch.device(resolve_device(req))


def _load_audio(path: Path):
    import torch
    import torchaudio

    try:
        wav, sr = torchaudio.load(str(path))
        return wav.float(), int(sr)
    except Exception:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)


def main() -> int:
    args = parse_args()
    inp = Path(args.input).resolve()
    cfg_path = Path(args.config).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    if not inp.is_file():
        log(f"输入不存在：{inp}")
        return 2
    for p in (cfg_path, ckpt_path):
        if not p.is_file():
            log(f"缺少模型文件：{p}")
            return 2

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 定位仓库自带的 MSST 推理目录
    repo_root = Path(__file__).resolve().parents[1]
    msst_dir = (
        repo_root
        / "libs"
        / "YingMusic-Singer-Plus"
        / "src"
        / "third_party"
        / "MusicSourceSeparationTraining"
    )
    if str(msst_dir) not in sys.path:
        sys.path.insert(0, str(msst_dir))

    import torch
    import torchaudio
    from utils.audio_utils import denormalize_audio, normalize_audio
    from utils.model_utils import demix, load_start_checkpoint
    from utils.settings import get_model_from_config

    t0 = time.time()
    device = _resolve_device(args.device)
    torch.backends.cudnn.benchmark = True

    wav, sr = _load_audio(inp)
    log(f"输入 {inp.name}  {sr}Hz  {wav.shape[0]}ch  {wav.shape[1] / sr:.2f}s  device={device}")

    model_type = "bs_roformer"
    model, config = get_model_from_config(model_type, str(cfg_path))
    if "model_type" in config.training:
        model_type = config.training.model_type

    fake_args = Namespace(
        model_type=model_type,
        config_path=str(cfg_path),
        start_check_point=str(ckpt_path),
        device="auto",
        output_dir=str(out_dir),
        use_tta=False,
        extract_instrumental=False,
        pcm_type="FLOAT",
        lora_checkpoint_loralib="",
        draw_spectro=False,
    )
    ckpt = torch.load(str(ckpt_path), weights_only=False, map_location="cpu")
    load_start_checkpoint(fake_args, model, ckpt, type_="inference")
    model = model.to(device)
    model.eval()

    target_sr = int(getattr(config.audio, "sample_rate", 44100))
    target_ch = int(getattr(config.audio, "num_channels", 2))
    log(
        f"模型 BS-Roformer-SW 就绪（stems={list(config.training.instruments)}），"
        f"加载耗时 {time.time() - t0:.1f}s"
    )

    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
        sr = target_sr
    mix = wav.numpy()
    if mix.shape[0] == 1 and target_ch == 2:
        mix = np.concatenate([mix, mix], axis=0)
    elif mix.shape[0] > target_ch:
        mix = mix[:target_ch]

    norm_params = None
    if getattr(config.inference, "normalize", False):
        mix, norm_params = normalize_audio(mix)

    t1 = time.time()
    waveforms = demix(
        config,
        model,
        mix,
        device,
        model_type=model_type,
        pbar=False,
    )
    log(f"分离完成，推理耗时 {time.time() - t1:.1f}s")

    stem_arrays: dict[str, np.ndarray] = {}
    for name, arr in waveforms.items():
        if norm_params is not None:
            arr = denormalize_audio(arr, norm_params)
        stem_arrays[str(name)] = np.asarray(arr, dtype=np.float32)

    if args.fold_vocals_into_other and "vocals" in stem_arrays and "other" in stem_arrays:
        stem_arrays["other"] = stem_arrays["other"] + stem_arrays.pop("vocals")

    # 统一增益，避免各分轨相对平衡失真
    peak = max((float(np.abs(a).max()) for a in stem_arrays.values() if a.size), default=0.0)
    gain = (0.999 / peak) if peak > 1.0 else 1.0
    if gain != 1.0:
        log(f"峰值 {peak:.3f} > 1.0，各分轨同降 {20 * np.log10(gain):+.2f} dB")

    out_paths: dict[str, str] = {}
    preferred_order = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    ordered_names = [n for n in preferred_order if n in stem_arrays] + [
        n for n in stem_arrays if n not in preferred_order
    ]
    n_samples = 0
    for name in ordered_names:
        arr = stem_arrays[name] * gain
        data_t = np.ascontiguousarray(arr.T, dtype=np.float32)
        n_samples = data_t.shape[0]
        dst = out_dir / f"{name}.wav"
        sf.write(str(dst), data_t, sr, subtype=args.subtype)
        out_paths[name] = str(dst.resolve())

    receipt = {
        "input": str(inp),
        "model": "bs_roformer_sw",
        "out_sr": sr,
        "channels": target_ch,
        "duration_s": round(n_samples / float(sr), 4) if sr else 0.0,
        "stems": out_paths,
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
