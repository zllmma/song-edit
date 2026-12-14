"""歌声美化适配层、不可变版本库与 multipart 解析的单元测试（纯 CPU 离线可跑）。"""
from __future__ import annotations

import base64
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from song_edit import beautify
from song_edit.gui import studio, versions


def _tmp_dir(name: str) -> Path:
    d = Path("/data/local/tmp") / f"song_edit_test_{name}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_resolve_env_python_priority() -> None:
    tmp = _tmp_dir("env_resolve")
    fake_py = tmp / "custom_python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    old = os.environ.get("MUSIC_PIPELINE_STARS_PYTHON")
    os.environ["MUSIC_PIPELINE_STARS_PYTHON"] = str(fake_py)
    try:
        resolved = beautify.resolve_env_python("stars")
        assert resolved == fake_py
    finally:
        if old is None:
            os.environ.pop("MUSIC_PIPELINE_STARS_PYTHON", None)
        else:
            os.environ["MUSIC_PIPELINE_STARS_PYTHON"] = old
        shutil.rmtree(tmp, ignore_errors=True)


def test_resolve_env_python_reuses_in_repo_env_for_fireredvad() -> None:
    saved = {k: os.environ.pop(k, None) for k in ("MUSIC_PIPELINE_FIREREDVAD_PYTHON", "TECHNIQUE_FIREREDVAD_PYTHON")}
    try:
        stars_py = beautify.resolve_env_python("stars")
        vad_py = beautify.resolve_env_python("fireredvad")
        if (REPO / "envs" / "stars" / ".venv" / "bin" / "python").is_file():
            assert stars_py == (REPO / "envs" / "stars" / ".venv" / "bin" / "python")
            assert vad_py == stars_py
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_waveform_and_mel_u8_contract() -> None:
    tmp = _tmp_dir("mel_u8")
    try:
        sr = beautify.SAMPLE_RATE
        t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
        y = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        wf, mel = beautify.compute_waveform_and_mel(y, sr, tmp)

        assert len(wf) > 10
        assert max(wf) <= 1.0001 and min(wf) >= 0.0
        assert mel["nMels"] == beautify.N_MELS
        assert mel["cols"] > 10
        assert mel["encoding"] == "u8"
        raw = base64.b64decode(mel["data"])
        assert len(raw) == mel["nMels"] * mel["cols"]
        assert (tmp / "waveform.npy").is_file()
        assert (tmp / "mel_u8.json").is_file()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_notes_from_f0_detects_two_pitches() -> None:
    hop = beautify.HOP_SEC
    f0 = np.zeros(120, dtype=np.float64)
    f0[10:45] = 440.0  # A4 = MIDI 69
    f0[55:95] = 523.25  # C5 = MIDI 72
    notes = beautify.notes_from_f0(f0, hop)
    assert len(notes) == 2
    assert notes[0]["midi"] == 69
    assert notes[1]["midi"] == 72


def test_versions_publish_activate_and_traversal_guard() -> None:
    tmp = _tmp_dir("versions")
    try:
        wav1 = tmp / "v1.wav"
        wav2 = tmp / "v2.wav"
        f0_1 = tmp / "f0_1.npy"
        f0_2 = tmp / "f0_2.npy"
        sf.write(str(wav1), np.full(4410, 0.1, dtype=np.float32), 44100)
        sf.write(str(wav2), np.full(4410, 0.3, dtype=np.float32), 44100)
        np.save(f0_1, np.full(10, 220.0, dtype=np.float32))
        np.save(f0_2, np.full(10, 440.0, dtype=np.float32))

        m1 = versions.publish_version(
            tmp, "song_a", "job_1",
            operation="lyric", summary="改词：新词一",
            audio_wav=wav1, vocals_wav=wav1, f0_npy=f0_1,
            editor_payload={"sentences": [], "sentencesFixed": [{"index": 0, "text": "新词一", "start": 0, "end": 1, "words": []}]},
            regions=[[0.0, 1.0]],
        )
        m2 = versions.publish_version(
            tmp, "song_a", "job_2",
            operation="melody", summary="改旋律：移调 +2 半音",
            audio_wav=wav2, vocals_wav=wav2, f0_npy=f0_2,
            editor_payload={"sentences": [], "sentencesFixed": []},
            regions=[[0.0, 1.0]],
        )

        runs = versions.list_runs(tmp)
        assert [r["run_id"] for r in runs] == [m1["run_id"], m2["run_id"]]
        assert runs[0]["summary"] == "改词：新词一"
        assert versions.load_current(tmp)["run_id"] == m2["run_id"]
        assert np.allclose(np.load(tmp / "f0_fixed.npy"), 440.0)

        # 回退到版本 1
        versions.activate_run(tmp, m1["run_id"])
        assert versions.load_current(tmp)["run_id"] == m1["run_id"]
        assert np.allclose(np.load(tmp / "f0_fixed.npy"), 220.0)

        # 路径穿越必须拒绝
        for bad in ("../manifest.json", "../../etc/passwd", "/etc/passwd"):
            try:
                versions.artifact_path(tmp, m1["run_id"], bad)
            except FileNotFoundError:
                pass
            else:
                raise AssertionError(f"应拒绝非法路径 {bad!r}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_parse_multipart_form() -> None:
    boundary = "----TestBoundary123"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="bpm"\r\n\r\n'
        f"118\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="time_signature"\r\n\r\n'
        f"3/4\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + b"RIFFDATA\x00\x01" + f"\r\n--{boundary}--\r\n".encode("utf-8")

    fields, files = studio.parse_multipart_form(
        f"multipart/form-data; boundary={boundary}",
        body,
    )
    assert fields["bpm"] == "118"
    assert fields["time_signature"] == "3/4"
    assert files["file"] == ("test.wav", b"RIFFDATA\x00\x01")


def test_worker_splice_and_rhythm_anchors() -> None:
    """校验美化 worker 的局部拼接与单调节奏锚点构造逻辑（纯 CPU）。"""
    import importlib.util

    worker_path = REPO / "workers" / "beautify_worker.py"
    spec = importlib.util.spec_from_file_location("beautify_worker_mod", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sr = 44100
    base = np.ones(sr * 2, dtype=np.float32)
    proc = np.zeros(sr * 2, dtype=np.float32)
    spliced = mod._splice_audio_intervals(base, proc, [(0.5, 1.0)], sr, fade_ms=5.0)
    # 区间外逐样本不变，区间中心被完全替换为 proc
    assert np.array_equal(spliced[: int(0.49 * sr)], base[: int(0.49 * sr)])
    assert np.array_equal(spliced[int(1.01 * sr) :], base[int(1.01 * sr) :])
    assert float(np.abs(spliced[int(0.75 * sr)])) < 1e-5

    # 单调节奏锚点：同时包含音符偏移与句级变速
    rhythm_issues = [
        {"start": 1.0, "end": 1.4, "type": "节奏拖拍", "value": 50.0, "meta": {"native_kind": "rhythm_note", "target_start": 0.95}},
        {"start": 2.0, "end": 4.0, "type": "节奏偏快", "value": 15.0, "meta": {"native_kind": "rhythm_tempo", "duration_scale": 1.15}},
    ]
    src_b, dst_b = mod._build_rhythm_anchors_from_issues(rhythm_issues, 6.0)
    assert len(src_b) == len(dst_b) >= 4
    assert all(b > a for a, b in zip(src_b, src_b[1:]))
    assert all(b > a for a, b in zip(dst_b, dst_b[1:]))
    assert dst_b[-1] > src_b[-1]  # 偏快句子被拉长，总时长相应增加


def test_worker_region_techniques_dsp_all_six() -> None:
    import importlib.util

    worker_path = REPO / "workers" / "beautify_worker.py"
    spec = importlib.util.spec_from_file_location("beautify_worker_tech_test", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    hop = mod.HOP_SEC
    n_frames = 400
    base_f0 = np.full(n_frames, 440.0, dtype=np.float64)

    # 1. vibrato add & reduce: strictly scoped inside [1.0, 2.5]
    f0_vib, ok = mod._apply_f0_technique(base_f0, 1.0, 2.5, technique="vibrato", mode="add", strength=0.8, rate_hz=5.5)
    assert ok and np.all(np.isfinite(f0_vib))
    assert np.array_equal(f0_vib[:80], base_f0[:80])
    assert np.array_equal(f0_vib[250:], base_f0[250:])
    assert float(np.std(f0_vib[100:200])) > 3.0

    f0_red, ok = mod._apply_f0_technique(f0_vib, 1.0, 2.5, technique="vibrato", mode="reduce", strength=0.85)
    assert ok and float(np.std(f0_red[100:200])) < float(np.std(f0_vib[100:200]))

    # 2. glissando up / down / smooth
    f0_up, ok = mod._apply_f0_technique(base_f0, 1.0, 2.5, technique="glissando", mode="up", strength=0.7, semitones=2.0)
    assert ok and f0_up[int(round(1.0 / hop))] < 430.0
    f0_dn, ok = mod._apply_f0_technique(base_f0, 1.0, 2.5, technique="glissando", mode="down", strength=0.7, semitones=2.0)
    assert ok and f0_dn[int(round(2.5 / hop)) - 1] < 430.0
    step_f0 = base_f0.copy()
    step_f0[150:] = 523.25
    f0_sm, ok = mod._apply_f0_technique(step_f0, 1.0, 2.5, technique="glissando", mode="smooth", strength=0.8)
    assert ok and 445.0 < f0_sm[150] < 520.0

    # 3. pitch_stabilize pulls slightly sharp A4 (+35 cents) toward 440 Hz
    sharp_f0 = np.full(n_frames, 440.0 * (2.0 ** (0.35 / 12.0)), dtype=np.float64)
    f0_st, ok = mod._apply_f0_technique(sharp_f0, 1.0, 2.5, technique="pitch_stabilize", mode="stabilize", strength=0.9)
    assert ok and abs(float(np.median(f0_st[110:190])) - 440.0) < 3.0

    # 4. waveform techniques: onset soft/punch, breath reduce/boost, sibilance deess
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float32) / sr
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 7000.0 * t)).astype(np.float32)
    for tech, mode in (("onset", "soft"), ("onset", "punch"), ("breath", "reduce"), ("breath", "boost"), ("sibilance", "deess")):
        out, ok = mod._apply_waveform_technique(sig, sr, 1.0, 2.0, technique=tech, mode=mode, strength=0.75)
        assert ok and out.shape == sig.shape and np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 1.0
        # 选区外逐样本不变
        assert np.array_equal(out[: int(0.95 * sr)], sig[: int(0.95 * sr)])
        assert np.array_equal(out[int(2.05 * sr) :], sig[int(2.05 * sr) :])
        assert not np.array_equal(out[int(1.0 * sr) : int(2.0 * sr)], sig[int(1.0 * sr) : int(2.0 * sr)])


def test_wsola_stretch_vocals_and_stereo_accompaniment() -> None:
    tmp = _tmp_dir("wsola_stretch")
    try:
        sr = 44100
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        voc = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        acc = np.stack([
            (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32),
            (0.2 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32),
        ], axis=1)
        voc_p = tmp / "vocals.wav"
        acc_p = tmp / "accompaniment.wav"
        f0_p = tmp / "f0_orig.npy"
        sf.write(str(voc_p), voc, sr, subtype="PCM_16")
        sf.write(str(acc_p), acc, sr, subtype="PCM_16")
        np.save(f0_p, np.full(int(round(dur / beautify.HOP_SEC)), 440.0, dtype=np.float32))

        sents = [
            {
                "index": 0,
                "text": "天黑",
                "start": 0.5,
                "end": 2.2,
                "words": [
                    {"text": "天", "start": 0.5, "end": 1.0},
                    {"text": "黑", "start": 1.0, "end": 1.6},
                ],
            },
            {
                "index": 1,
                "text": "风吹",
                "start": 2.3,
                "end": 2.9,
                "words": [{"text": "风", "start": 2.3, "end": 2.9}],
            },
        ]

        # 1. 拉长「黑」(1.0–1.6s) +0.5s，伴奏同步拉伸
        res = beautify.apply_wsola_stretch(
            voc_p,
            tmp / "work_long",
            start=1.0,
            end=1.6,
            delta_sec=0.5,
            accompaniment_wav=acc_p,
            sync_accompaniment=True,
            protect_consonant=True,
            f0_path=f0_p,
            sentences=sents,
        )
        v_out, v_sr = sf.read(str(res["audio_fixed"]), dtype="float32")
        a_out, a_sr = sf.read(str(res["accompaniment_fixed"]), dtype="float32")
        assert v_sr == sr and a_sr == sr
        assert a_out.ndim == 2 and a_out.shape[1] == 2
        assert v_out.shape[0] == a_out.shape[0]
        assert abs(v_out.shape[0] / sr - 3.5) < 0.02
        # 选区前部（<0.85s）逐样本未变
        assert float(np.max(np.abs(v_out[: int(0.85 * sr)] - voc[: int(0.85 * sr)]))) < 1e-4
        # 后续歌词精确后移 +0.5s
        sfixed = res["sentences_fixed"]
        assert abs(sfixed[0]["words"][1]["end"] - 2.1) < 0.01
        assert abs(sfixed[1]["start"] - 2.8) < 0.01
        assert res["f0_fixed"] is not None and res["f0_fixed"].is_file()

        # 2. 缩短「黑」(1.0–1.6s) -0.25s
        res_short = beautify.apply_wsola_stretch(
            voc_p,
            tmp / "work_short",
            start=1.0,
            end=1.6,
            delta_sec=-0.25,
            accompaniment_wav=acc_p,
            sync_accompaniment=True,
            protect_consonant=False,
            f0_path=f0_p,
            sentences=sents,
        )
        vs, _ = sf.read(str(res_short["audio_fixed"]), dtype="float32")
        as_, _ = sf.read(str(res_short["accompaniment_fixed"]), dtype="float32")
        assert vs.shape[0] == as_.shape[0]
        assert abs(vs.shape[0] / sr - 2.75) < 0.02
        assert abs(res_short["sentences_fixed"][1]["start"] - 2.05) < 0.01
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_worker_f0_melody_all_modes() -> None:
    """校验 beautify_worker._apply_f0_melody 四种改旋律模式（纯 CPU）。"""
    import importlib.util

    worker_path = REPO / "workers" / "beautify_worker.py"
    spec = importlib.util.spec_from_file_location("beautify_worker_mel_mod", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    hop = mod.HOP_SEC
    n_frames = int(round(4.0 / hop))
    f0 = np.zeros(n_frames, dtype=np.float64)
    # 区间外 [0.1, 0.5] 固定 A4=440Hz，应保持逐帧不变
    out_a, out_b = int(round(0.1 / hop)), int(round(0.5 / hop))
    f0[out_a:out_b] = 440.0
    # 区间内 [1.0, 2.5] 两个清晰音符：C4(60) 和 E4(64)
    n1_a, n1_b = int(round(1.05 / hop)), int(round(1.65 / hop))
    n2_a, n2_b = int(round(1.75 / hop)), int(round(2.35 / hop))
    c4_hz = 440.0 * (2.0 ** ((60.0 - 69.0) / 12.0))
    e4_hz = 440.0 * (2.0 ** ((64.0 - 69.0) / 12.0))
    f0[n1_a:n1_b] = c4_hz
    f0[n2_a:n2_b] = e4_hz

    # 1. transpose +2 半音
    f_tr, ch_tr, st_tr = mod._apply_f0_melody(f0, 1.0, 2.5, mode="transpose", transpose=2)
    assert ch_tr is True
    assert np.array_equal(f_tr[out_a:out_b], f0[out_a:out_b])
    assert abs(st_tr["delta_median"] - 2.0) < 0.05
    assert abs(st_tr["max_abs_shift_semitones"] - 2.0) < 0.05

    # 2. retrograde（C4, E4 -> E4, C4）
    f_rg, ch_rg, st_rg = mod._apply_f0_melody(f0, 1.0, 2.5, mode="retrograde")
    assert ch_rg is True
    assert np.array_equal(f_rg[out_a:out_b], f0[out_a:out_b])
    m1 = 69.0 + 12.0 * np.log2(float(np.median(f_rg[n1_a + 4 : n1_b - 4])) / 440.0)
    m2 = 69.0 + 12.0 * np.log2(float(np.median(f_rg[n2_a + 4 : n2_b - 4])) / 440.0)
    assert abs(m1 - 64.0) < 0.2 and abs(m2 - 60.0) < 0.2
    assert abs(st_rg["max_abs_shift_semitones"] - 4.0) < 0.3

    # 3. invert（C4/E4 轴=62 -> 镜像成 E4/C4）
    f_iv, ch_iv, _ = mod._apply_f0_melody(f0, 1.0, 2.5, mode="invert")
    assert ch_iv is True
    m1_iv = 69.0 + 12.0 * np.log2(float(np.median(f_iv[n1_a + 4 : n1_b - 4])) / 440.0)
    assert abs(m1_iv - 64.0) < 0.2

    # 4. notes（时间对齐对象列表，精确映射）
    f_nt, ch_nt, st_nt = mod._apply_f0_melody(
        f0,
        1.0,
        2.5,
        mode="notes",
        note_targets=[
            {"start": 1.05, "end": 1.65, "orig": 60, "new": 62},
            {"start": 1.75, "end": 2.35, "orig": 64, "new": 67},
        ],
    )
    assert ch_nt is True
    assert np.array_equal(f_nt[out_a:out_b], f0[out_a:out_b])
    m2_nt = 69.0 + 12.0 * np.log2(float(np.median(f_nt[n2_a + 4 : n2_b - 4])) / 440.0)
    assert abs(m2_nt - 67.0) < 0.2
    assert abs(st_nt["max_abs_shift_semitones"] - 3.0) < 0.2


def test_choose_melody_backend_routing() -> None:
    """校验默认路由：transpose 默认 HiFiGAN，invert/retrograde 默认 SoulX，支持显式覆盖。"""
    from song_edit import melody as melody_mod, pipeline

    p2 = melody_mod.MelodyPlan.transpose(2)
    p6 = melody_mod.MelodyPlan.transpose(6)
    p_inv = melody_mod.MelodyPlan.invert()
    p_ret = melody_mod.MelodyPlan.retrograde()

    # transpose 默认走 hifigan
    eng, warns = pipeline.choose_melody_backend(p2, hifigan_ready=True, soulx_ready=True)
    assert eng == "hifigan" and warns == []

    # invert / retrograde 默认走 soulx，也允许显式覆盖回 hifigan
    eng, warns = pipeline.choose_melody_backend(p_inv, hifigan_ready=True, soulx_ready=True)
    assert eng == "soulx" and warns == []
    eng, warns = pipeline.choose_melody_backend(p_ret, hifigan_ready=True, soulx_ready=True)
    assert eng == "soulx" and warns == []
    eng, warns = pipeline.choose_melody_backend(p_inv, backend="hifigan", hifigan_ready=True, soulx_ready=True)
    assert eng == "hifigan" and warns == []

    # 大跨度移调默认走 hifigan，仅给提醒 warning
    eng, warns = pipeline.choose_melody_backend(p6, span_s=45.0, hifigan_ready=True, soulx_ready=True)
    assert eng == "hifigan" and len(warns) == 1

    # 显式 hifigan / soulx
    eng, warns = pipeline.choose_melody_backend(p6, backend="hifigan", span_s=5.0, hifigan_ready=True, soulx_ready=True)
    assert eng == "hifigan" and len(warns) == 1
    eng, warns = pipeline.choose_melody_backend(p2, backend="soulx", span_s=5.0, hifigan_ready=True, soulx_ready=True)
    assert eng == "soulx" and warns == []

    # 移除 auto 后传 auto 或未知引擎应报错
    for bad in ("auto", "unknown"):
        try:
            pipeline.choose_melody_backend(p2, backend=bad, hifigan_ready=True, soulx_ready=True)
        except pipeline.EditError as exc:
            assert "不支持的改旋律引擎" in str(exc)
        else:
            raise AssertionError(f"引擎 {bad!r} 应该报错")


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
