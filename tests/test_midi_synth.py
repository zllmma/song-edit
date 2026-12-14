"""tests/test_midi_synth.py —— Phase 3 纯 CPU 伴奏 MIDI 合成与融合单测。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from song_edit import midi_synth  # noqa: E402


def test_render_all_six_instruments_and_write_mid() -> None:
    tmp = Path("/data/local/tmp/song_edit_midi_synth_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        pitched_notes = [
            {"start": 0.05, "end": 0.45, "midi": 60, "velocity": 90},
            {"start": 0.48, "end": 0.90, "midi": 64, "velocity": 85},
            {"start": 0.92, "end": 1.35, "midi": 67, "velocity": 95},
        ]
        drum_notes = [
            {"start": 0.0, "end": 0.15, "midi": 36, "velocity": 100},
            {"start": 0.25, "end": 0.35, "midi": 42, "velocity": 75},
            {"start": 0.5, "end": 0.7, "midi": 38, "velocity": 95},
            {"start": 0.75, "end": 0.95, "midi": 49, "velocity": 90},
        ]
        for inst in midi_synth.INSTRUMENTS:
            notes = drum_notes if inst == "drums" else pitched_notes
            audio, meta = midi_synth.render_midi_notes(notes, duration_s=1.6, instrument=inst, sr=44100, reverb=0.2)
            assert audio.ndim == 2 and audio.shape[1] == 2
            assert np.isfinite(audio).all()
            peak = float(np.max(np.abs(audio)))
            assert 0.005 < peak <= 0.99, (inst, peak)
            if inst != "drums":
                mono = audio.mean(axis=1)
                spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) + 1e-12
                flatness = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
                assert flatness < 0.35, (inst, flatness)
            assert meta["instrument"] == inst and meta["note_count"] == len(notes)

            mid_p = tmp / f"{inst}.mid"
            midi_synth.write_midi_file(
                notes,
                mid_p,
                bpm=120.0,
                program=int(midi_synth.INSTRUMENTS[inst]["program"]),
                is_drum=bool(midi_synth.INSTRUMENTS[inst]["is_drum"]),
            )
            raw = mid_p.read_bytes()
            assert raw.startswith(b"MThd") and b"MTrk" in raw, inst
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_generate_arrangement_notes_all_patterns() -> None:
    chords = [
        {"start": 0.0, "end": 2.0, "chord": "C", "bars": 1},
        {"start": 2.0, "end": 4.0, "chord": "F", "bars": 1},
        {"start": 4.0, "end": 6.0, "chord": "G", "bars": 1},
    ]
    for pat in midi_synth.PATTERNS:
        notes = midi_synth.generate_arrangement_notes(
            chords,
            start=0.0,
            end=6.0,
            bpm=120.0,
            time_signature="4/4",
            pattern=pat,
            key={"tonic": "C", "mode": "major"},
        )
        assert len(notes) >= 4, (pat, len(notes))
        for n in notes:
            assert 0.0 <= n["start"] < n["end"] <= 6.0 + 1e-4
            assert 0 <= n["midi"] <= 127
            assert 1 <= n["velocity"] <= 127


def test_render_and_blend_modes() -> None:
    tmp = Path("/data/local/tmp/song_edit_midi_blend_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        sr = 44100
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        acc = np.column_stack((0.15 * np.sin(2 * np.pi * 220 * t), 0.15 * np.sin(2 * np.pi * 220 * t)))
        stem = np.column_stack((0.08 * np.sin(2 * np.pi * 330 * t), 0.08 * np.sin(2 * np.pi * 330 * t)))
        acc_p = tmp / "acc.wav"
        stem_p = tmp / "piano.wav"
        sf.write(str(acc_p), acc, sr, subtype="PCM_16")
        sf.write(str(stem_p), stem, sr, subtype="PCM_16")

        notes = [{"start": 0.2, "end": 1.4, "midi": 60, "velocity": 95}]
        for mode in midi_synth.BLEND_MODES:
            out_p = tmp / f"out_{mode}.wav"
            res = midi_synth.render_and_blend_accompaniment(
                acc_p,
                out_p,
                notes=notes,
                instrument="piano",
                blend_mode=mode,
                gain_db=-2.0,
                reverb=0.2,
                region=[0.2, 1.4],
                orig_stem_wav=stem_p,
            )
            assert out_p.is_file() and res["blend_mode"] == mode
            y, y_sr = sf.read(str(out_p), dtype="float32", always_2d=True)
            assert y_sr == sr and y.shape == acc.shape
            assert 0.01 < float(np.max(np.abs(y))) <= 0.99

        # 无 orig_stem_wav 时的 replace_region 应彻底静音选区内原伴奏，同时保留选区外原伴奏
        out_full_rep = tmp / "out_replace_all_region.wav"
        midi_synth.render_and_blend_accompaniment(
            acc_p,
            out_full_rep,
            notes=[{"start": 0.6, "end": 0.7, "midi": 60, "velocity": 1}],
            instrument="guitar",
            blend_mode="replace_region",
            gain_db=-36.0,
            reverb=0.0,
            region=[0.5, 1.5],
            orig_stem_wav=None,
        )
        y_rep, _ = sf.read(str(out_full_rep), dtype="float32", always_2d=True)
        # 选区外 (0.05..0.35s) 原伴奏保持原幅 (~0.15)
        assert float(np.max(np.abs(y_rep[int(0.05 * sr) : int(0.35 * sr)]))) > 0.12
        # 选区内无音符段 (1.0..1.35s) 原伴奏应被彻底静音 (<0.005)
        assert float(np.max(np.abs(y_rep[int(1.0 * sr) : int(1.35 * sr)]))) < 0.005
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_render_midi_preview_wav() -> None:
    import io

    notes = [
        {"start": 10.1, "end": 10.6, "midi": 60, "velocity": 90},
        {"start": 10.6, "end": 11.2, "midi": 64, "velocity": 86},
        {"start": 11.2, "end": 11.8, "midi": 67, "velocity": 92},
    ]
    wav_bytes, meta = midi_synth.render_midi_preview_wav(
        notes,
        instrument="piano",
        start=10.0,
        end=12.0,
        reverb=0.25,
    )
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
    assert meta["instrument"] == "piano" and meta["note_count"] == 3
    y, y_sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    assert y_sr == midi_synth.DEFAULT_SR and y.ndim == 2 and y.shape[1] == 2
    assert 0.005 < float(np.max(np.abs(y))) <= 0.99

    # 窗口内无音符应抛出 ValueError
    try:
        midi_synth.render_midi_preview_wav(notes, instrument="piano", start=0.0, end=2.0)
    except ValueError as exc:
        assert "没有可预听" in str(exc)
    else:
        raise AssertionError("expected ValueError when preview window has no notes")


TESTS = [(name, fn) for name, fn in sorted(globals().items())
         if name.startswith("test_") and callable(fn)]


def main() -> int:
    passed = failed = 0
    for name, fn in TESTS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ✖  {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"  ✔  {name}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
