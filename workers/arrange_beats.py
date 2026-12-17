#!/usr/bin/env python3
"""Beat This! (DBN) 拍点与强拍提取子进程 worker（运行于 envs/beat）。"""
from __future__ import annotations

import argparse
import collections
import collections.abc
import itertools
import json
import os
import time
from pathlib import Path

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import soundfile as sf
import torch

# Compatibility shims for madmom==0.16.1 on Python 3.10 + NumPy 1.26
for _attr in ("MutableSequence", "MutableMapping", "MutableSet", "Mapping", "Sequence", "Iterable"):
    if not hasattr(collections, _attr):
        setattr(collections, _attr, getattr(collections.abc, _attr))
for _alias, _py in (("float", float), ("int", int), ("complex", complex)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _py)


def _patch_madmom() -> None:
    import madmom.features.downbeats as md_db

    def _fixed_process(self, activations, **kwargs):
        first = 0
        if self.threshold:
            idx = np.nonzero(activations >= self.threshold)[0]
            if idx.any():
                first = max(first, np.min(idx))
                last = min(len(activations), np.max(idx) + 1)
            else:
                last = first
            activations = activations[first:last]
        if not activations.any():
            return np.empty((0, 2))
        results = list(self.map(md_db._process_dbn, zip(self.hmms, itertools.repeat(activations))))
        best = int(np.argmax([r[1] for r in results]))
        path, _ = results[best]
        st = self.hmms[best].transition_model.state_space
        om = self.hmms[best].observation_model
        positions = st.state_positions[path]
        beat_numbers = positions.astype(int) + 1
        if self.correct:
            beats = np.empty(0, dtype=int)
            beat_range = om.pointers[path] >= 1
            idx = np.nonzero(np.diff(beat_range.astype(int)))[0] + 1
            if beat_range[0]:
                idx = np.r_[0, idx]
            if beat_range[-1]:
                idx = np.r_[idx, beat_range.size]
            if idx.any():
                for left, right in idx.reshape((-1, 2)):
                    peak = np.argmax(activations[left:right]) // 2 + left
                    beats = np.hstack((beats, peak))
        else:
            beats = np.nonzero(np.diff(beat_numbers))[0] + 1
        return np.vstack(((beats + first) / float(self.fps), beat_numbers[beats])).T

    md_db.DBNDownBeatTrackingProcessor.process = _fixed_process


def main() -> int:
    parser = argparse.ArgumentParser(description="Beat This! DBN beat/downbeat detector")
    parser.add_argument("--audio", required=True, help="Input WAV/MP3 path")
    parser.add_argument("--out", required=True, help="Output beat_grid.json path")
    parser.add_argument("--ckpt", required=True, help="Path to beat_this-final0.ckpt")
    parser.add_argument("--input-kind", default="mix", help="Metadata tag: mix | vocals")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _patch_madmom()
    from beat_this.inference import Audio2Beats

    t0 = time.perf_counter()
    wav, sr = sf.read(args.audio, dtype="float32")
    if wav.ndim > 1:
        wav_mono = wav.mean(axis=1)
    else:
        wav_mono = wav
    dur_s = len(wav_mono) / float(sr)

    predictor = Audio2Beats(checkpoint_path=args.ckpt, device=args.device, dbn=True)
    beats, downbeats = predictor(wav_mono, sr)
    beats_list = [round(float(t), 4) for t in beats]
    downbeats_list = [round(float(t), 4) for t in downbeats]

    if len(beats_list) >= 2:
        ibi = float(np.median(np.diff(beats_list)))
        bpm = round(60.0 / ibi, 2) if ibi > 0 else 120.0
    else:
        bpm = 120.0

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "source": "beat_this_dbn",
        "input": args.input_kind,
        "duration_s": round(dur_s, 4),
        "bpm": bpm,
        "beats": beats_list,
        "downbeats": downbeats_list,
        "elapsed_s": elapsed,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "bpm": bpm, "beats": len(beats_list), "downbeats": len(downbeats_list), "elapsed_s": elapsed}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
