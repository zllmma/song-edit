#!/usr/bin/env python3
"""MIDI-SAG (GAME + AccoMontage2 + MuseControlLite on Stable Audio Open 1.0) worker.
Runs inside envs/arrange with 100% offline local checkpoints.
Subcommands:
  harmonize : vocal WAV + beat_grid.json -> chords.json
  generate  : vocal WAV + beat_grid.json + chords.json + prompt (+ optional prefix audio)
              -> 44.1 kHz stereo accompaniment WAV (supports <=47s single window and >47s sliding continuation)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

REPO = Path(__file__).resolve().parents[1]
MIDI_SAG_DIR = (REPO / "libs/MIDI-SAG").resolve()
LOCAL_SAO = (REPO / "pretrained/stable_audio_open_1").resolve()
SAG_CKPTS = (REPO / "pretrained/midi_sag").resolve()

SR = 44100
WIN_SAMPLES = 2097152
WIN_SEC = WIN_SAMPLES / SR  # ~47.554467s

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


# Native MuseControlLite IDs. The checkpoint's intro embedding is zero.
STRUCTURE_IDS = {"intro": 0, "outro": 1, "break": 2, "bridge": 3, "inst": 4,
                 "solo": 5, "verse": 6, "chorus": 7}


def structure_ids(sections, win_start):
    """1024 positions cover the entire model window including any audio prefix."""
    import numpy as np

    times = win_start + np.arange(1024) * (WIN_SEC / 1024)
    starts = [row["start"] for row in sections]
    codes = np.array([0] + [STRUCTURE_IDS.get(row["label"], 0) for row in sections])
    return codes[np.searchsorted(starts, times, side="right")]


def structure_window(sections, start, usable, end):
    """Prefer a section seam for continuation, never change the requested outer range."""
    stop = min(start + usable, end)
    if stop < end - 1e-3:
        cuts = [r["start"] for r in sections if start + 0.5 * usable <= r["start"] <= stop]
        if cuts:
            return max(cuts) - start
    return usable


def _strip_module(sd: dict) -> dict:
    return {k[len("module.") :] if k.startswith("module.") else k: v for k, v in sd.items()}


def _normalize_key_for_accomontage(key: str, mode: str) -> str:
    k = (key or "auto").strip()
    if k.lower() == "auto":
        return "auto"
    k = k.replace("♯", "#").replace("♭", "b")
    # Remove trailing major/minor words if any
    k = k.replace("major", "").replace("maj", "").replace("minor", "m").strip()
    if mode and "min" in mode.lower() and not k.endswith("m"):
        k += "m"
    return k


def cmd_harmonize(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    bg = json.loads(Path(args.beat_grid).read_text(encoding="utf-8"))
    beats = [float(x) for x in bg.get("beats", [])]
    downbeats = [float(x) for x in bg.get("downbeats", [])]
    if not beats:
        raise RuntimeError("beat_grid.json has no beats")

    # Determine downbeat_phase = index of first downbeat in beats
    phase = 0
    if downbeats:
        first_db = downbeats[0]
        phase = min(range(len(beats)), key=lambda i: abs(beats[i] - first_db))

    key_arg = _normalize_key_for_accomontage(args.key, args.mode)

    with tempfile.TemporaryDirectory(prefix="sag_harm_") as td:
        td_p = Path(td)
        beats_txt = td_p / "beats.txt"
        beats_txt.write_text("\n".join(f"{t:.4f}" for t in beats) + "\n", encoding="utf-8")

        vocal_abs = str(Path(args.vocal).resolve())
        vocal_stem = Path(args.vocal).stem
        midi_dir = td_p / "vocal_midi"
        harm_dir = td_p / "harm"

        # 1. GAME vocal MIDI transcription
        game_ckpt = str((MIDI_SAG_DIR / "GAME/GAME-1.0-medium/model.pt").resolve())
        subprocess.run(
            [sys.executable, "GAME/infer.py", "extract", vocal_abs, "-m", game_ckpt, "--output-dir", str(midi_dir)],
            cwd=str(MIDI_SAG_DIR),
            check=True,
        )
        midi_path = midi_dir / f"{vocal_stem}.mid"
        if not midi_path.is_file():
            cands = list(midi_dir.glob("*.mid"))
            if not cands:
                raise RuntimeError("GAME failed to produce vocal MIDI")
            midi_path = cands[0]

        # 2. AccoMontage2 harmonization
        subprocess.run(
            [
                sys.executable,
                "AccoMontage2/demo_SOME.py",
                "--midi_path",
                str(midi_path),
                "--beat_file",
                str(beats_txt),
                "--beat_file_detected",
                str(beats_txt),
                "--output_dir",
                str(harm_dir),
                "--beat_subdivision",
                "1",
                "--downbeat_phase",
                str(phase),
                "--chord_style",
                args.chord_style,
                "--chords_per_bar",
                str(args.chords_per_bar),
                "--key",
                key_arg,
            ],
            cwd=str(MIDI_SAG_DIR),
            check=True,
        )
        btc_files = list((harm_dir / "btc_txt").glob("*_chord_gen.txt"))
        if not btc_files:
            raise RuntimeError("AccoMontage2 failed to produce chord BTC txt")

        # Parse BTC lines & merge contiguous identical chords into clean bar/segment blocks
        raw_segs = []
        for line in btc_files[0].read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                raw_segs.append((float(parts[0]), float(parts[1]), parts[2]))

        merged = []
        dur_limit = float(bg.get("duration_s", 0.0)) or (beats[-1] + 2.0)
        for s, e, lab in raw_segs:
            if s >= dur_limit:
                break
            e = min(e, dur_limit)
            if e <= s + 1e-3:
                continue
            # Clean ":1" / ":5" suffix only if user prefers standard readable labels? Keep BTC-compatible!
            if merged and merged[-1]["chord"] == lab and abs(merged[-1]["end"] - s) < 0.05:
                merged[-1]["end"] = round(e, 4)
            else:
                merged.append({"start": round(s, 4), "end": round(e, 4), "chord": lab})

        # Assign bar index from downbeats
        for seg in merged:
            mid = 0.5 * (seg["start"] + seg["end"])
            bar_idx = sum(1 for db in downbeats if db <= mid + 0.05)
            seg["bar"] = int(bar_idx)

    payload = {
        "key": args.key,
        "mode": args.mode,
        "source": f"accomontage2:{args.chord_style}",
        "chords_per_bar": args.chords_per_bar,
        "segments": merged,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "segments": len(merged), "elapsed_s": payload["elapsed_s"]}), flush=True)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    # Resolve all CLI paths BEFORE chdir into MIDI_SAG_DIR
    vocal_path = str(Path(args.vocal).resolve())
    beat_grid_path = str(Path(args.beat_grid).resolve())
    chords_path = str(Path(args.chords).resolve())
    prefix_audio_path = str(Path(args.prefix_audio).resolve()) if args.prefix_audio else ""
    out_wav_path = str(Path(args.out_wav).resolve())
    receipt_path = str(Path(args.receipt).resolve()) if args.receipt else ""

    os.chdir(str(MIDI_SAG_DIR))
    sys.path.insert(0, str(MIDI_SAG_DIR))
    sys.path.insert(0, str(MIDI_SAG_DIR / "MuseControlLite"))

    from config_inference import get_config
    from MuseControlLite_attn_processor import (
        StableAudioAttnProcessor2_0,
        StableAudioAttnProcessor2_0_rotary,
    )
    from pipeline.stable_audio_multi_cfg_pipe import StableAudioPipeline
    from rmvpe import RMVPE
    from utils.audio_processing import extract_chords_lab
    from utils.extract_conditions import create_activations_from_timestamps
    import MuseControlLite_inference_47s_scale_up as mcl

    t_all = time.perf_counter()
    voc_full, sr_v = sf.read(vocal_path, always_2d=True, dtype="float32")
    if sr_v != SR:
        voc_l = librosa.resample(voc_full[:, 0], orig_sr=sr_v, target_sr=SR)
        voc_r = librosa.resample(voc_full[:, -1], orig_sr=sr_v, target_sr=SR)
        voc_full = np.stack([voc_l, voc_r], axis=-1)
    total_dur = len(voc_full) / SR

    bg = json.loads(Path(beat_grid_path).read_text(encoding="utf-8"))
    beats_all = [float(x) for x in bg.get("beats", [])]
    downbeats_all = [float(x) for x in bg.get("downbeats", [])]

    chords_data = json.loads(Path(chords_path).read_text(encoding="utf-8"))
    chord_segs = chords_data.get("segments", [])
    sections = chords_data.get("sections", [])

    # Determine generation timeline [gen_start, gen_end]
    gen_start = max(0.0, float(args.start))
    gen_end = min(total_dur, float(args.end)) if args.end is not None and float(args.end) > 0 else total_dur
    assert gen_end > gen_start + 0.5, f"Invalid range [{gen_start}, {gen_end}]"

    # Optional prefix audio (original accompaniment before gen_start, e.g. up to 10s)
    prefix_wav = None
    prefix_dur = 0.0
    if prefix_audio_path and Path(prefix_audio_path).is_file():
        pw, sr_p = sf.read(prefix_audio_path, always_2d=True, dtype="float32")
        if sr_p != SR:
            pl = librosa.resample(pw[:, 0], orig_sr=sr_p, target_sr=SR)
            pr = librosa.resample(pw[:, -1], orig_sr=sr_p, target_sr=SR)
            pw = np.stack([pl, pr], axis=-1)
        if pw.shape[1] == 1:
            pw = np.repeat(pw, 2, axis=1)
        prefix_wav = pw[:, :2]
        prefix_dur = len(prefix_wav) / SR

    # Load models once
    t_load0 = time.perf_counter()
    cfg = get_config()
    ckpt_dir = str(SAG_CKPTS / "MuseControlLite_checkpoint")
    weight_dtype = torch.float16 if cfg["weight_dtype"] == "fp16" else torch.bfloat16

    struct = None
    if sections:
        struct = mcl.Structure_extractor().cuda().float().eval()
        struct.load_state_dict(_strip_module(load_file(os.path.join(ckpt_dir, "struct_emb.safetensors"))))
    chord_ext = mcl.Chord_extractor().cuda().float().eval()
    chord_ext.load_state_dict(_strip_module(load_file(os.path.join(ckpt_dir, "chord_cnn.safetensors"))))
    rhythm_ext = mcl.Rhythm_extractor().cuda().float().eval()
    rhythm_ext.load_state_dict(_strip_module(load_file(os.path.join(ckpt_dir, "rhythm_cnn.safetensors"))))
    melody_emb_ext = mcl.MelodyEncoder().cuda().float().eval()
    melody_emb_ext.load_state_dict(_strip_module(load_file(os.path.join(ckpt_dir, "melody_emb.safetensors"))))

    rmvpe_m = RMVPE(str(SAG_CKPTS / "rmvpe_model.pt"), hop_length=mcl.HOP_RMVPE, device="cuda")
    f0_enc = mcl.F0MelodyEncoder().cuda().eval()
    _f0_st = torch.load(str(SAG_CKPTS / "melody_encoder.pt"), map_location="cuda")
    if isinstance(_f0_st, dict) and "model" in _f0_st:
        _f0_st = _f0_st["model"]
    f0_enc.load_state_dict(_f0_st)

    pipe = StableAudioPipeline.from_pretrained(str(LOCAL_SAO), torch_dtype=weight_dtype, local_files_only=True)
    pipe.scheduler.config.sigma_max = cfg["sigma_max"]
    pipe.scheduler.config.sigma_min = cfg["sigma_min"]
    attn_procs = {}
    for name in pipe.transformer.attn_processors.keys():
        if name.endswith("attn1.processor"):
            attn_procs[name] = StableAudioAttnProcessor2_0()
        else:
            attn_procs[name] = StableAudioAttnProcessor2_0_rotary(
                layer_id=name.split(".")[1],
                hidden_size=768,
                name=name,
                cross_attention_dim=768,
                scale=cfg["ap_scale"],
            ).to("cuda", dtype=torch.float)
    sd = load_file(os.path.join(ckpt_dir, "attn_procs.safetensors"), device="cuda")
    for name, proc in attn_procs.items():
        if isinstance(proc, StableAudioAttnProcessor2_0_rotary):
            proc.to_v_ip.weight = torch.nn.Parameter(sd[name + ".to_v_ip.weight"].to(torch.float32))
            proc.to_k_ip.weight = torch.nn.Parameter(sd[name + ".to_k_ip.weight"].to(torch.float32))
            proc.conv_out.weight = torch.nn.Parameter(sd[name + ".conv_out.weight"].to(torch.float32))
    pipe.transformer.set_attn_processor(attn_procs)
    mcl.load_attn1_qkv_into_pipeline(pipe, os.path.join(ckpt_dir, "attn1_qkv.safetensors"), dtype=torch.float32, strict=False)
    pipe = pipe.to("cuda")
    pipe.transformer.eval()
    load_s = round(time.perf_counter() - t_load0, 3)

    # Write full-song BTC chord file in temp dir
    tmp_dir = Path(tempfile.mkdtemp(prefix="sag_gen_"))
    btc_path = tmp_dir / "chords.txt"
    btc_lines = [f"{float(s['start']):.3f} {float(s['end']):.3f} {s['chord']}" for s in chord_segs]
    if not btc_lines:
        btc_lines = [f"0.000 {total_dur:.3f} C"]
    btc_path.write_text("\n".join(btc_lines) + "\n", encoding="utf-8")

    # Pre-load 16k mono vocal for fast RMVPE slicing
    voc16, _ = librosa.load(vocal_path, sr=mcl.SR_RMVPE, mono=True)

    def run_window(win_start: float, ref_prefix_wav, prompt_text: str, seed: int):
        # Rhythm condition
        b_rel = [t - win_start for t in beats_all if win_start <= t < win_start + WIN_SEC]
        db_rel = [t - win_start for t in downbeats_all if win_start <= t < win_start + WIN_SEC]
        rc = create_activations_from_timestamps(b_rel, db_rel)
        with torch.no_grad():
            r_emb = F.interpolate(
                rhythm_ext(torch.from_numpy(rc).cuda().unsqueeze(0).float()),
                size=1024,
                mode="linear",
                align_corners=False,
            )

            # Melody condition from vocal F0
            i0 = max(0, int(round(win_start * mcl.SR_RMVPE)))
            i1 = min(len(voc16), int(round((win_start + WIN_SEC) * mcl.SR_RMVPE)))
            sl = voc16[i0:i1]
            if len(sl) < 1600:
                sl = np.pad(sl, (0, 1600 - len(sl)))
            f0_len = math.ceil(len(sl) / mcl.HOP_RMVPE)
            f0, _ = rmvpe_m.get_pitch(sl, mcl.SR_RMVPE, mcl.HOP_RMVPE, f0_len, fmin=mcl.FMIN_RMVPE, fmax=mcl.FMAX_RMVPE)
            f0_in = mcl._melody_preprocess(f0, "cuda")
            mc = f0_enc(f0_in)
            m_emb = F.interpolate(melody_emb_ext(mc), size=1024, mode="linear", align_corners=False)

            # Chord condition
            cc, _ = extract_chords_lab(str(btc_path), segment_starts=win_start)
            c_emb = F.interpolate(chord_ext(cc), size=1024, mode="linear", align_corners=False)

            if struct is None:
                s_emb = torch.zeros((1, 176, 1024), device="cuda")
            else:
                ids = torch.as_tensor(structure_ids(sections, win_start), device="cuda")
                s_emb = struct(ids[None]).transpose(1, 2)

            # Optional left-side prefix audio condition
            a_emb = torch.zeros((1, 64, 1024), device="cuda", dtype=torch.float32)
            if ref_prefix_wav is not None and len(ref_prefix_wav) > SR * 0.5:
                pre_t = torch.from_numpy(ref_prefix_wav.T.copy()).unsqueeze(0).to(device="cuda", dtype=weight_dtype)
                lat = pipe.vae.encode(pre_t).latent_dist.sample().float()
                L = min(lat.shape[2], 1024)
                a_emb[:, :, :L] = lat[:, :, :L]

            cond = torch.concat((r_emb, m_emb, s_emb, a_emb, c_emb), dim=1)
            uncond = torch.zeros_like(cond)
            full_cond = torch.concat((uncond, uncond, cond), dim=0).transpose(1, 2)

            gen = torch.Generator().manual_seed(seed)
            wf = pipe(
                extracted_condition=full_cond,
                prompt=prompt_text,
                negative_prompt=args.negative_prompt or cfg["negative_text_prompt"],
                num_inference_steps=int(args.steps),
                guidance_scale_text=float(args.guidance_text),
                guidance_scale_con=float(args.guidance_con),
                num_waveforms_per_prompt=1,
                audio_end_in_s=WIN_SEC,
                generator=gen,
            ).audios[0].detach().float().cpu().numpy().T  # (T, 2)
        return wf

    # Sliding continuation support for any target duration (both <=47s and >47s full songs!)
    # If prefix_wav is supplied (length prefix_dur before gen_start), first window starts at gen_start - prefix_dur.
    target_len = round((gen_end - gen_start) * SR)
    output_wav = np.zeros((target_len, 2), dtype=np.float32)

    cur_pos = gen_start
    cur_prefix = prefix_wav
    cur_prefix_dur = prefix_dur
    chunk_idx = 0
    windows = []
    overlap_sec = 10.0  # carry 10s of previous generated tail into next chunk's audio_condition
    fade_samples = round(0.15 * SR)

    torch.cuda.reset_peak_memory_stats()
    while cur_pos < gen_end - 1e-3:
        win_start = max(0.0, cur_pos - cur_prefix_dur)
        actual_pre_dur = cur_pos - win_start
        # Usable new audio in this window (leave 2s margin from 47.55s edge)
        usable_new_sec = min(gen_end - cur_pos, max(5.0, WIN_SEC - actual_pre_dur - 2.0))
        usable_new_sec = structure_window(sections, cur_pos, usable_new_sec, gen_end)
        windows.append({"start": cur_pos, "end": cur_pos + usable_new_sec})
        wf = run_window(win_start, cur_prefix, args.prompt, int(args.seed) + chunk_idx)

        # Slice newly generated region [actual_pre_dur, actual_pre_dur + usable_new_sec]
        s_off = round(actual_pre_dur * SR)
        n_new = min(round(usable_new_sec * SR), len(wf) - s_off, target_len - round((cur_pos - gen_start) * SR))
        new_chunk = wf[s_off : s_off + n_new]
        dst_off = round((cur_pos - gen_start) * SR)

        if chunk_idx == 0:
            output_wav[dst_off : dst_off + n_new] = new_chunk
        else:
            # Crossfade seamlessly at chunk boundary using previous tail
            ref_r = _rms(output_wav[max(0, dst_off - SR * 4) : dst_off])
            new_chunk = _match_rms(new_chunk, ref_r)
            # Blend first fade_samples with previous generated overlap from wf[s_off-fade:s_off] if available
            nf = min(fade_samples, dst_off, n_new)
            theta = np.linspace(0.0, np.pi / 2.0, nf, dtype=np.float32)[:, None]
            # Smooth transition on the boundary samples
            prev_tail = output_wav[dst_off - nf : dst_off]
            wf_pre_tail = _match_rms(wf[max(0, s_off - nf) : s_off], ref_r)
            if len(wf_pre_tail) == nf:
                output_wav[dst_off - nf : dst_off] = prev_tail * np.cos(theta) + wf_pre_tail * np.sin(theta)
            output_wav[dst_off : dst_off + n_new] = new_chunk

        cur_pos += n_new / SR
        chunk_idx += 1

        if cur_pos < gen_end - 1e-3:
            # Prepare next chunk's prefix from last overlap_sec of output_wav so far
            filled = round((cur_pos - gen_start) * SR)
            ov = min(filled, round(overlap_sec * SR))
            cur_prefix = output_wav[filled - ov : filled].copy()
            cur_prefix_dur = ov / SR

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak = float(np.max(np.abs(output_wav)))
    if peak > 0.96:
        output_wav = output_wav * (0.94 / peak)

    out_wav_p = Path(out_wav_path)
    out_wav_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav_p, output_wav, SR, subtype="PCM_24")

    receipt = {
        "ok": True,
        "engine": "midi_sag",
        "start_s": round(gen_start, 4),
        "end_s": round(gen_end, 4),
        "duration_s": round(target_len / SR, 4),
        "chunks": chunk_idx,
        "windows": windows,
        "sections": sections,
        "used_prefix_s": round(prefix_dur, 3),
        "load_s": load_s,
        "total_s": round(time.perf_counter() - t_all, 3),
        "peak_alloc_MiB": peak_alloc,
        "prompt": args.prompt,
        "seed": int(args.seed),
    }
    if receipt_path:
        Path(receipt_path).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MIDI-SAG worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("harmonize")
    p_h.add_argument("--vocal", required=True)
    p_h.add_argument("--beat-grid", required=True)
    p_h.add_argument("--out", required=True)
    p_h.add_argument("--key", default="auto")
    p_h.add_argument("--mode", default="major")
    p_h.add_argument("--chord-style", default="POP_STANDARD")
    p_h.add_argument("--chords-per-bar", type=int, default=1)

    p_g = sub.add_parser("generate")
    p_g.add_argument("--vocal", required=True)
    p_g.add_argument("--beat-grid", required=True)
    p_g.add_argument("--chords", required=True)
    p_g.add_argument("--prompt", required=True)
    p_g.add_argument("--negative-prompt", default="")
    p_g.add_argument("--start", type=float, default=0.0)
    p_g.add_argument("--end", type=float, default=0.0)
    p_g.add_argument("--prefix-audio", default="")
    p_g.add_argument("--out-wav", required=True)
    p_g.add_argument("--receipt", default="")
    p_g.add_argument("--steps", type=int, default=50)
    p_g.add_argument("--guidance-text", type=float, default=7.0)
    p_g.add_argument("--guidance-con", type=float, default=1.5)
    p_g.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "harmonize":
        return cmd_harmonize(args)
    return cmd_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
