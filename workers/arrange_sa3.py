#!/usr/bin/env python3
"""Stable Audio 3 (small-music / medium) offline accompaniment restyle & inpaint worker.
Runs inside envs/sa3.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "libs/stable-audio-3"))
from stable_audio_3 import StableAudioModel
from stable_audio_3.loading_utils import load_diffusion_cond

SA3_WEIGHTS = (REPO / "pretrained/stable_audio_3").resolve()
SR = 44100

if __package__:
    from ._common import match_rms as _match_rms, rms as _rms
else:
    _workers_dir = str(Path(__file__).resolve().parent)
    _added = _workers_dir not in sys.path
    if _added:
        sys.path.insert(0, _workers_dir)
    try:
        from _common import match_rms as _match_rms, rms as _rms
    finally:
        if _added and sys.path and sys.path[0] == _workers_dir:
            sys.path.pop(0)


def load_local_sa3(model_tag: str, device: str = "cuda"):
    ckpt_dir = SA3_WEIGHTS / model_tag
    t5_dir = ckpt_dir / "t5gemma-b-b-ul2"
    if not t5_dir.is_dir():
        t5_dir = SA3_WEIGHTS / "small-music/t5gemma-b-b-ul2"
    cfg_path = ckpt_dir / "model_config.json"
    ckpt_path = ckpt_dir / "model.safetensors"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing Stable Audio 3 checkpoint: {ckpt_path}")

    model_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    for c in model_config.get("model", {}).get("conditioning", {}).get("configs", []):
        cc = c.get("config", {})
        if "t5gemma" in str(cc.get("model_name", "")).lower() or "t5gemma" in str(cc.get("subfolder", "")).lower():
            cc["model_path"] = str(t5_dir)
            cc.pop("repo_id", None)
            cc.pop("subfolder", None)

    t0 = time.perf_counter()
    model_half = device.startswith("cuda")
    model = load_diffusion_cond(model_config, str(ckpt_path), device=device, model_half=model_half)
    model.use_lora = False
    model.lora_names = []
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return StableAudioModel(model, model_config, device, model_half), round(time.perf_counter() - t0, 3)


def restyle_windows(model, audio, args):
    """限长推理以控制显存，重叠区在原采样坐标上交叉淡化，避免长曲截断。"""
    n = len(audio)
    overlap = SR
    limit = 24 * SR
    count = max(1, (n - overlap + limit - overlap - 1) // (limit - overlap))
    result = np.empty_like(audio)
    for index in range(count):
        left = index * (n - overlap) // count
        right = (index + 1) * (n - overlap) // count + overlap
        segment = audio[left:right]
        generated = model.generate(
            prompt=args.prompt,
            duration=(len(segment) + 0.5) / SR,
            steps=args.steps,
            seed=args.seed + index,
            init_audio=(SR, torch.from_numpy(segment.T.copy())),
            init_noise_level=args.noise_level,
            chunked_decode=False,
        )
        if generated.ndim == 3:
            generated = generated[0]
        piece = generated.detach().float().cpu().numpy().T[:len(segment)]
        if piece.shape != segment.shape or not np.isfinite(piece).all():
            raise RuntimeError("Stable Audio 3 返回残缺或无效片段")
        level = _rms(segment)
        if level >= 1e-5 and _rms(piece) < 1e-8:
            raise RuntimeError("Stable Audio 3 返回空白片段")
        piece = _match_rms(piece, level) if level >= 1e-5 else segment.copy()
        if index:
            fade = np.linspace(0, 1, overlap, dtype=np.float32)[:, None]
            piece[:overlap] = (1 - fade) * result[left:left + overlap] + fade * piece[:overlap]
        result[left:right] = piece
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stable Audio 3 accompaniment restyle/inpaint worker")
    parser.add_argument("--input-wav", required=True, help="Input accompaniment WAV (44.1 kHz)")
    parser.add_argument("--out-wav", required=True, help="Output accompaniment WAV")
    parser.add_argument("--prompt", required=True, help="Style prompt")
    parser.add_argument("--model", choices=["small-music", "medium"], default="medium")
    parser.add_argument("--mode", choices=["restyle", "inpaint"], default="restyle")
    parser.add_argument("--noise-level", type=float, default=0.45)
    parser.add_argument("--inpaint-start", type=float, default=0.0)
    parser.add_argument("--inpaint-end", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--receipt", default="")
    args = parser.parse_args()

    t_all = time.perf_counter()
    wav_in, sr = sf.read(args.input_wav, always_2d=True, dtype="float32")
    if wav_in.shape[1] == 1:
        wav_in = np.repeat(wav_in, 2, axis=1)
    wav_in = wav_in[:, :2]
    dur_s = len(wav_in) / float(sr)
    ref_rms = _rms(wav_in)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sa_model, load_s = load_local_sa3(args.model, device=device)

    if sr != SR or not len(wav_in):
        raise ValueError("Stable Audio 3 需要非空的 44.1 kHz 音频")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Use chunked decode for long tracks (>60s) to keep VRAM safe
    chunked = dur_s > 60.0
    if args.mode == "inpaint":
        out = sa_model.generate(
            prompt=args.prompt,
            duration=(len(wav_in) + 0.5) / sr,
            steps=int(args.steps),
            seed=int(args.seed),
            inpaint_audio=(sr, torch.from_numpy(wav_in.T.copy())),
            inpaint_mask_start_seconds=float(args.inpaint_start),
            inpaint_mask_end_seconds=float(args.inpaint_end),
            chunked_decode=chunked,
        )
        if out.ndim == 3:
            out = out[0]
        wav_out = out.detach().float().cpu().numpy().T
    else:
        wav_out = restyle_windows(sa_model, wav_in, args)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    infer_s = round(time.perf_counter() - t0, 3)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.startswith("cuda") else 0.0

    if len(wav_out) < len(wav_in):
        raise RuntimeError("生成长度不足，已停止写入以免尾部静音")
    wav_out = wav_out[:len(wav_in)]
    wav_out = _match_rms(wav_out, ref_rms)
    peak = float(np.max(np.abs(wav_out)))
    if peak > 0.96:
        wav_out = wav_out * (0.94 / peak)

    out_p = Path(args.out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_p, wav_out, sr, subtype="PCM_24")

    receipt = {
        "ok": True,
        "engine": f"sa3_{args.model}",
        "mode": args.mode,
        "duration_s": round(dur_s, 4),
        "noise_level": float(args.noise_level),
        "load_s": load_s,
        "infer_s": infer_s,
        "total_s": round(time.perf_counter() - t_all, 3),
        "peak_alloc_MiB": peak_alloc,
        "prompt": args.prompt,
        "seed": int(args.seed),
    }
    if args.receipt:
        Path(args.receipt).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
