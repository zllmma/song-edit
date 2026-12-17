"""Studio GUI 后端与 CLI 参数翻译测试（零 GPU / 离线可全量运行）。"""
from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from song_edit import beautify, runtime
from song_edit.gui.jobs import JobError, build_argv
from song_edit.gui.studio import MAX_KEPT_JOBS, StudioManager, StudioOps


# ==========================================================================
# jobs.build_argv（保持 CLI 翻译器回归覆盖）
# ==========================================================================
def test_build_edit() -> None:
    argv = build_argv("edit", {
        "vocals": "v.wav", "start": 10.5, "end": 16.25,
        "ref_text": "原词", "gen_text": "新词", "seed": 7, "cfg": 2.5, "gpu": 1,
    })
    assert argv[3:5] == ["edit", "--vocals"]
    assert "--start" in argv and "10.5" in argv
    assert "--end" in argv and "16.25" in argv
    assert "--seed" in argv and "7" in argv
    assert "--gpu" in argv and "1" in argv


def test_build_melody_plans() -> None:
    a1 = build_argv("melody", {"vocals": "v.wav", "start": 1, "end": 5, "plan": {"kind": "transpose", "value": 3}})
    assert "--transpose" in a1 and "3" in a1
    a2 = build_argv("melody", {"vocals": "v.wav", "start": 1, "end": 5, "plan": {"kind": "invert"}})
    assert "--invert" in a2
    a3 = build_argv("melody", {"vocals": "v.wav", "start": 1, "end": 5, "plan": {"kind": "retrograde"}})
    assert "--retrograde" in a3
    a4 = build_argv("melody", {"vocals": "v.wav", "start": 1, "end": 5, "plan": {"kind": "notes", "value": [60, 62]}})
    assert "--notes" in a4 and "60 62" in a4
    a5 = build_argv("melody", {"vocals": "v.wav", "start": 1, "end": 5, "dry_run": True})
    assert "--dry-run" in a5


def test_build_mix_separate_asr_timeline() -> None:
    am = build_argv("mix", {"vocals_original": "vo.wav", "vocals_edited": "ve.wav", "accompaniment": "a.wav", "out": "m.wav", "mode": "stems"})
    argv_sub = am[3:]
    assert argv_sub[0] == "mix"
    assert "--mode" in argv_sub and "stems" in argv_sub
    assert "--mix" not in argv_sub

    as_ = build_argv("separate", {"input": "song.wav", "out_dir": "out"})
    assert as_[3:6] == ["separate", "--input", "song.wav"]

    aa = build_argv("asr", {"vocals": "v.wav", "start": 1, "end": 4})
    assert aa[3:6] == ["transcribe", "--vocals", "v.wav"]

    at = build_argv("timeline", {"vocals": "v.wav", "force": True})
    assert "--timeline" in at and "--force" in at


def test_build_rejects_unknown_kind() -> None:
    try:
        build_argv("unknown", {})
    except JobError:
        pass
    else:
        raise AssertionError("未知 kind 应抛出 JobError")


# ==========================================================================
# Studio HTTP 端到端测试（基于 FastAPI TestClient + mock StudioOps）
# ==========================================================================
def _make_wav_bytes(duration_s: float = 3.0, freq: float = 440.0) -> bytes:
    sr = 44100
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    y = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _multipart_upload(filename: str, data: bytes, fields: Dict[str, str] | None = None) -> Tuple[bytes, str]:
    boundary = "----SongEditStudioBoundary"
    parts: List[bytes] = []
    for k, v in (fields or {}).items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _mock_ops() -> StudioOps:
    def separate_stems(wav_path: Path, stems_dir: Path, gpu: Optional[int]) -> Dict[str, Path]:
        stems_dir.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Path] = {}
        for name in ("vocals", "drums", "bass", "guitar", "piano", "other", "accompaniment"):
            p = stems_dir / f"{name}.wav"
            shutil.copy2(wav_path, p)
            out[name] = p
        return out

    def transcribe_stems_midi(
        stems_map: Dict[str, Path], stems_dir: Path, gpu: Optional[int]
    ) -> Dict[str, Path]:
        stems_dir.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Path] = {}
        for sid in stems_map:
            if sid == "vocals":
                continue
            is_drum = sid == "drums"
            jp = stems_dir / f"{sid}.midi.json"
            mp = stems_dir / f"{sid}.mid"
            mp.write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x00\x60")
            payload = {
                "stem_id": sid,
                "kind": sid,
                "is_drum": is_drum,
                "engine": "mock",
                "notes": [{"start": 0.2, "end": 0.8, "midi": 36 if is_drum else 60, "velocity": 96}],
                "midi_range": [36, 49] if is_drum else [48, 72],
                "note_count": 1,
                "midi_path": str(mp),
            }
            jp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            out[sid] = jp
        return out

    def extract_lyrics(vocals_wav: Path, duration: float, gpu: Optional[int]) -> List[Dict[str, Any]]:
        return [
            {
                "index": 0,
                "text": "春眠不觉晓",
                "start": 0.2,
                "end": 1.6,
                "words": [
                    {"text": "春", "start": 0.2, "end": 0.5},
                    {"text": "眠", "start": 0.5, "end": 0.8},
                    {"text": "不", "start": 0.8, "end": 1.1},
                    {"text": "觉", "start": 1.1, "end": 1.35},
                    {"text": "晓", "start": 1.35, "end": 1.6},
                ],
            },
            {
                "index": 1,
                "text": "处处闻啼鸟",
                "start": 1.7,
                "end": 2.9,
                "words": [
                    {"text": "处", "start": 1.7, "end": 1.95},
                    {"text": "处", "start": 1.95, "end": 2.2},
                    {"text": "闻", "start": 2.2, "end": 2.45},
                    {"text": "啼", "start": 2.45, "end": 2.7},
                    {"text": "鸟", "start": 2.7, "end": 2.9},
                ],
            },
        ]

    def extract_f0_notes(vocals_wav: Path, work_dir: Path, gpu: Optional[int]) -> Dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        n = 260
        f0 = np.full(n, 440.0, dtype=np.float32)
        np.save(work_dir / "f0_orig.npy", f0)
        return {
            "f0": f0.astype(float).tolist(),
            "hop_sec": beautify.HOP_SEC,
            "notes": [{"start": 0.2, "end": 1.6, "midi": 69}, {"start": 1.7, "end": 2.9, "midi": 71}],
            "duration": 3.0,
        }

    def detect_issues(
        vocals_wav: Path, work_dir: Path, sentences: Any, bpm: Optional[float], detect_mode: str, gpu: Optional[int]
    ) -> Tuple[List[Dict[str, Any]], float]:
        return (
            [
                {
                    "id": "iss_0001",
                    "category": "pitch",
                    "type": "音高偏离",
                    "severity": "high",
                    "sentenceIndex": 0,
                    "start": 0.2,
                    "end": 1.6,
                    "value": 35.0,
                    "unit": "cents",
                    "midi": 69,
                    "layer": "f0",
                    "title": "音高偏低 35¢",
                    "detail": "测试音高偏离",
                    "suggestion": "平滑拉高 35 音分",
                    "fixable": True,
                    "fixed": False,
                },
                {
                    "id": "iss_0002",
                    "category": "timbre",
                    "type": "气口过强",
                    "severity": "mid",
                    "sentenceIndex": 1,
                    "start": 1.6,
                    "end": 1.75,
                    "value": -8.0,
                    "unit": "dB",
                    "layer": "mel",
                    "title": "气口偏强",
                    "detail": "测试气口",
                    "suggestion": "衰减 8dB",
                    "fixable": True,
                    "fixed": False,
                },
            ],
            bpm or 116.0,
        )

    def apply_fix(
        vocals_wav: Path, work_dir: Path, issues: Any, sentences: Any, gpu: Optional[int]
    ) -> Dict[str, Any]:
        out_wav = work_dir / "audio_fixed.wav"
        out_f0 = work_dir / "f0_fixed.npy"
        shutil.copy2(vocals_wav, out_wav)
        f0 = np.full(260, 445.0, dtype=np.float32)
        np.save(out_f0, f0)
        return {
            "audio_fixed": out_wav,
            "f0_fixed": out_f0,
            "regions": [[0.2, 1.6]],
            "sentences_fixed": None,
        }

    def apply_technique(
        vocals_wav: Path,
        work_dir: Path,
        *,
        start: float,
        end: float,
        technique: str,
        mode: Optional[str] = None,
        strength: float = 0.65,
        rate_hz: float = 5.4,
        semitones: float = 1.8,
        f0_path: Optional[Path] = None,
        gpu: Optional[int] = None,
    ) -> Dict[str, Any]:
        out_wav = work_dir / "audio_fixed.wav"
        out_f0 = work_dir / "f0_fixed.npy"
        shutil.copy2(vocals_wav, out_wav)
        f0 = np.full(260, 442.0, dtype=np.float32)
        np.save(out_f0, f0)
        return {
            "audio_fixed": out_wav,
            "f0_fixed": out_f0,
            "regions": [[round(start, 4), round(end, 4)]],
            "technique": technique,
            "mode": mode or "add",
            "strength": strength,
        }

    def edit_lyric(vocals_wav: Path, start: float, end: float, ref: Any, gen: Any, out_dir: Path, gpu: Any) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "lyric_out.wav"
        out.write_bytes(_make_wav_bytes(3.0, 520.0))
        return out

    def edit_melody(vocals_wav: Path, start: float, end: float, mel_cfg: Any, out_dir: Path, gpu: Any) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "melody_out.wav"
        out.write_bytes(_make_wav_bytes(3.0, 660.0))
        return out

    def mix_stems(
        orig_v: Path, edited_v: Path, accomp: Path, out_wav: Path, **kw: Any
    ) -> Path:
        shutil.copy2(edited_v, out_wav)
        return out_wav

    return StudioOps(
        separate_stems=separate_stems,
        separate_instruments=lambda wav, dest, gpu: separate_stems(wav, dest, gpu),
        transcribe_stems_midi=transcribe_stems_midi,
        extract_lyrics=extract_lyrics,
        extract_f0_notes=extract_f0_notes,
        detect_issues=detect_issues,
        apply_fix=apply_fix,
        apply_technique=apply_technique,
        edit_lyric=edit_lyric,
        edit_melody=edit_melody,
        mix_stems=mix_stems,
    )


def _poll_until_done(client: Any, job_id: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200, r.text
        job = r.json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} timed out")


def test_studio_full_lifecycle_and_agent_versions() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception:
        print("    （跳过：缺 TestClient 依赖）")
        return

    from song_edit.gui.app import create_app

    tmp = Path("/data/local/tmp/song_edit_studio_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    # 构造受控的假 Agent，根据用户消息返回不同动作
    seen_reqs: List[Dict[str, Any]] = []

    def fake_agent(req: Dict[str, Any], emit: Any) -> Dict[str, Any]:
        seen_reqs.append(req)
        msg = req["message"]
        if "选中" in msg:
            return {"action": "select", "say": "已选中第一句", "execute": False, "interval": [0.2, 1.6]}
        if "去静音" in msg:
            return {"action": "trim", "say": "已裁掉首尾静音", "execute": False, "interval": [0.0, 2.5], "trim": {"threshold_db": -40.0}}
        if "改词" in msg:
            return {
                "action": "lyric",
                "say": "把第一句改成夜来风雨声",
                "execute": True,
                "interval": [0.2, 1.6],
                "lyric": {"ref": ["春眠不觉晓"], "gen": ["夜来风雨声"]},
            }
        if "升高" in msg:
            return {
                "action": "melody",
                "say": "升高 3 个半音",
                "execute": True,
                "interval": [0.2, 2.5],
                "melody": {"mode": "transpose", "transpose": 3, "notes": None},
            }
        if "修复音高" in msg:
            return {
                "action": "beautify",
                "say": "修复音高偏离",
                "execute": True,
                "interval": None,
                "beautify": {"category": "pitch", "issue_ids": None, "revert": False},
            }
        return {"action": "none", "say": "收到", "execute": False}

    try:
        app = create_app(data_dir=tmp, studio_ops=_mock_ops(), agent_runner=fake_agent)
        with TestClient(app) as client:
            # 1. 健康检查 + SPA 托管与 History 路由回退
            assert client.get("/api/health").json()["status"] == "ok"
            assert client.get("/").status_code == 200
            assert "<!DOCTYPE html>" in client.get("/editor/song_fake").text
            assert client.get("/api/does-not-exist").status_code == 404

            # 2. Multipart 上传歌曲
            body, ct = _multipart_upload("测试歌.wav", _make_wav_bytes(), {"bpm": "", "time_signature": "4/4"})
            up = client.post("/api/songs", content=body, headers={"Content-Type": ct})
            assert up.status_code == 200, up.text
            song_id = up.json()["song_id"]

            # 3. 处理（分轨 + 词轴 + F0/音符 + 波形/Mel）
            pj = client.post(f"/api/songs/{song_id}/process").json()["job_id"]
            p_res = _poll_until_done(client, pj)
            assert p_res["status"] == "done", p_res

            assert client.get(f"/api/jobs/{pj}").json()["status"] == "done"
            assert client.post(f"/api/jobs/{pj}/cancel").status_code == 200
            assert client.post("/api/jobs/job_missing/cancel").status_code == 404

            meta = client.get(f"/api/songs/{song_id}").json()
            assert meta["name"] == "测试歌"
            assert len(meta["stems"]) == 7
            assert {s["id"] for s in meta["stems"]} == {
                "vocals", "drums", "bass", "guitar", "piano", "other", "accompaniment"
            }
            assert client.get(f"/api/songs/{song_id}/stems/vocals").status_code == 200
            assert client.get(f"/api/songs/{song_id}/stems/vocals/midi").status_code == 404
            piano_midi = client.get(f"/api/songs/{song_id}/stems/piano/midi")
            assert piano_midi.status_code == 200 and piano_midi.json()["note_count"] == 1
            drum_midi = client.get(f"/api/songs/{song_id}/stems/drums/midi")
            assert drum_midi.status_code == 200 and drum_midi.json()["is_drum"] is True
            dl_mid = client.get(f"/api/songs/{song_id}/stems/piano/midi/download")
            assert dl_mid.status_code == 200 and dl_mid.content.startswith(b"MThd")
            assert len(client.get(f"/api/songs/{song_id}/segments").json()) == 2
            assert len(client.get(f"/api/songs/{song_id}/notes").json()) == 2
            assert len(client.get(f"/api/songs/{song_id}/f0?variant=orig").json()["hz"]) == 260
            assert len(client.get(f"/api/songs/{song_id}/waveform").json()) > 10
            assert client.get(f"/api/songs/{song_id}/mel").json()["nMels"] == beautify.N_MELS
            assert any(s["id"] == song_id for s in client.get("/api/songs").json())

            # 4. 分析问题
            aj = client.post(f"/api/songs/{song_id}/analyze", json={"detect": "algorithm"}).json()["job_id"]
            assert _poll_until_done(client, aj)["status"] == "done"
            issues = client.get(f"/api/songs/{song_id}/issues").json()
            assert len(issues) == 2

            # 5. 原生美化修复 /fix -> 版本 1
            fj = client.post(f"/api/songs/{song_id}/fix", json={"issue_ids": ["iss_0001"]}).json()["job_id"]
            f_res = _poll_until_done(client, fj)
            assert f_res["status"] == "done" and f_res.get("repair_run_id")
            run1 = f_res["repair_run_id"]

            # 6. 编辑助手：选区定位（不跑后台任务）
            c_sel = client.post(f"/api/songs/{song_id}/chat", json={"message": "帮我选中第一句"}).json()
            assert c_sel["job_id"] is None
            assert c_sel["ui_action"] == {"type": "select", "start": 0.2, "end": 1.6}
            c_trim = client.post(f"/api/songs/{song_id}/chat", json={"message": "帮我去静音"}).json()
            assert c_trim["job_id"] is None
            assert c_trim["ui_action"] and c_trim["ui_action"]["type"] == "select"
            assert seen_reqs[-1]["timeline"]["sentences"][0]["text"] == "春眠不觉晓"
            assert len(seen_reqs[-1]["issues"]) == 2

            # 7. 编辑助手：局部改词 -> 版本 2（自动更新 sentencesFixed）
            c_lyr = client.post(
                f"/api/songs/{song_id}/chat",
                json={"message": "改词成夜来风雨声", "selection": [0.2, 1.6]},
            ).json()
            assert c_lyr["job_id"]
            lyr_job = _poll_until_done(client, c_lyr["job_id"])
            assert lyr_job["status"] == "done" and lyr_job.get("repair_run_id")
            run2 = lyr_job["repair_run_id"]
            fixed_sents = client.get(f"/api/songs/{song_id}/segments?variant=fixed&run_id={run2}").json()
            assert fixed_sents[0]["text"] == "夜来风雨声"

            # 8. 编辑助手：局部改旋律 -> 版本 3
            c_mel = client.post(
                f"/api/songs/{song_id}/chat",
                json={"message": "升高三度", "selection": [0.2, 2.5]},
            ).json()
            mel_job = _poll_until_done(client, c_mel["job_id"])
            assert mel_job["status"] == "done" and mel_job.get("repair_run_id")
            run3 = mel_job["repair_run_id"]

            # 8b. 选区技巧处理接口 -> 版本 4
            r_tech = client.post(
                f"/api/songs/{song_id}/technique",
                json={
                    "start": 0.4,
                    "end": 1.8,
                    "technique": "vibrato",
                    "mode": "add",
                    "strength": 0.7,
                    "rate_hz": 5.5,
                },
            )
            assert r_tech.status_code == 200, r_tech.text
            tech_job = _poll_until_done(client, r_tech.json()["job_id"])
            assert tech_job["status"] == "done" and tech_job.get("repair_run_id")
            run4 = tech_job["repair_run_id"]

            # 8c. WSOLA 单字节拍伸缩（含同步伴奏伸缩） -> 版本 5
            r_st = client.post(
                f"/api/songs/{song_id}/stretch",
                json={
                    "start": 0.4,
                    "end": 1.0,
                    "delta_beats": 1.0,
                    "bpm": 120.0,
                    "sync_accompaniment": True,
                    "word_text": "春",
                },
            )
            assert r_st.status_code == 200, r_st.text
            st_job = _poll_until_done(client, r_st.json()["job_id"])
            assert st_job["status"] == "done" and st_job.get("repair_run_id")
            run5 = st_job["repair_run_id"]

            # 8d. 直接调用 /melody 端点：SoulX 超出 2-15s 应 400，HiFiGAN 短选区应放行 -> 版本 6
            bad_mel = client.post(
                f"/api/songs/{song_id}/melody",
                json={"start": 0.4, "end": 1.2, "mode": "transpose", "transpose": 2, "backend": "soulx"},
            )
            assert bad_mel.status_code == 400
            r_mel = client.post(
                f"/api/songs/{song_id}/melody",
                json={"start": 0.4, "end": 1.2, "mode": "transpose", "transpose": 2, "backend": "hifigan"},
            )
            assert r_mel.status_code == 200, r_mel.text
            mel2_job = _poll_until_done(client, r_mel.json()["job_id"])
            assert mel2_job["status"] == "done" and mel2_job.get("repair_run_id")
            run6 = mel2_job["repair_run_id"]

            # 9. 版本历史列表与回退激活 + 下载 WAV
            runs_resp = client.get(f"/api/songs/{song_id}/repair-runs").json()
            assert len(runs_resp["runs"]) == 6
            assert runs_resp["current"]["run_id"] == run6
            assert "改词" in runs_resp["runs"][1]["summary"] and "–" in runs_resp["runs"][1]["summary"]
            assert "改旋律" in runs_resp["runs"][2]["summary"] and "–" in runs_resp["runs"][2]["summary"]
            assert "技巧" in runs_resp["runs"][3]["summary"] and "–" in runs_resp["runs"][3]["summary"]
            assert "节拍伸缩" in runs_resp["runs"][4]["summary"] and "–" in runs_resp["runs"][4]["summary"]
            for r in runs_resp["runs"]:
                assert "HiFiGAN" not in r["summary"] and "SoulX" not in r["summary"], r["summary"]
            assert client.get(f"/api/songs/{song_id}/audio?variant=fixed&run_id={run2}").status_code == 200
            assert client.get(f"/api/songs/{song_id}/audio?variant=vocals_fixed&run_id={run5}").status_code == 200
            assert client.get(f"/api/songs/{song_id}/audio?variant=accomp_fixed&run_id={run5}").status_code == 200

            # 9b. 实时混音参数持久化 + 按需「导出」接口
            mp = client.post(f"/api/songs/{song_id}/mix-params", json={"vocal_gain": 2.5, "accomp_gain": -1.5})
            assert mp.status_code == 200 and mp.json()["vocal_gain"] == 2.5
            exp = client.get(f"/api/songs/{song_id}/export?run_id={run5}&vocal_gain=2.5&accomp_gain=-1.5")
            assert exp.status_code == 200 and len(exp.content) > 1000

            # 9b-2. 画布单字起止时间微调持久化（orig 与 fixed）
            orig_before = client.get(f"/api/songs/{song_id}/segments?variant=orig").json()
            w_last_orig = orig_before[0]["words"][-1]
            p_orig = client.patch(
                f"/api/songs/{song_id}/segments",
                json={
                    "variant": "orig",
                    "updates": [{
                        "sentence_index": 0,
                        "word_index": len(orig_before[0]["words"]) - 1,
                        "start": w_last_orig["start"],
                        "end": round(w_last_orig["end"] + 0.08, 4),
                    }],
                },
            )
            assert p_orig.status_code == 200, p_orig.text
            assert abs(p_orig.json()[0]["end"] - (w_last_orig["end"] + 0.08)) < 1e-3
            orig_after = client.get(f"/api/songs/{song_id}/segments?variant=orig").json()
            assert abs(orig_after[0]["words"][-1]["end"] - (w_last_orig["end"] + 0.08)) < 1e-3

            fixed_before = client.get(f"/api/songs/{song_id}/segments?variant=fixed").json()
            p_fixed = client.patch(
                f"/api/songs/{song_id}/segments",
                json={
                    "variant": "fixed",
                    "updates": [{
                        "sentence_index": 0,
                        "word_index": 0,
                        "start": round(fixed_before[0]["words"][0]["start"] - 0.05, 4),
                        "end": fixed_before[0]["words"][0]["end"],
                    }],
                },
            )
            assert p_fixed.status_code == 200, p_fixed.text
            fixed_snap = client.get(f"/api/songs/{song_id}/segments?variant=fixed&run_id={run6}").json()
            assert abs(fixed_snap[0]["words"][0]["start"] - (fixed_before[0]["words"][0]["start"] - 0.05)) < 1e-3

            # 非法字起止边界返回 400
            bad_patch = client.patch(
                f"/api/songs/{song_id}/segments",
                json={"variant": "orig", "updates": [{"sentence_index": 0, "word_index": 0, "start": 1.0, "end": 0.9}]},
            )
            assert bad_patch.status_code == 400

            # 9c. 连续编辑后再触发增量美化修复，必须基于当前激活干声而非覆盖前面编辑
            fix_again = client.post(f"/api/songs/{song_id}/fix", json={"issue_ids": ["iss_0002"]})
            assert fix_again.status_code == 200
            fix2_job = _poll_until_done(client, fix_again.json()["job_id"])
            assert fix2_job["status"] == "done" and fix2_job.get("repair_run_id")

            act = client.post(f"/api/songs/{song_id}/repair-runs/{run1}/activate")
            assert act.status_code == 200
            assert client.get(f"/api/songs/{song_id}/repair-runs").json()["current"]["run_id"] == run1

            # 9d. 一键回退到原始未编辑状态（保留全部历史版本，并可再次切回）
            rst = client.post(f"/api/songs/{song_id}/repair-runs/reset")
            assert rst.status_code == 200 and rst.json()["repair_run_id"] is None
            runs_after_rst = client.get(f"/api/songs/{song_id}/repair-runs").json()
            assert runs_after_rst["current"] is None and len(runs_after_rst["runs"]) >= 5
            assert client.post(f"/api/songs/{song_id}/repair-runs/{run1}/activate").status_code == 200

            # 9e. 单条删除历史记录：删非当前步保留当前步；删当前步回退前一步；删第 1 步回退原始状态
            all_ids = [r["run_id"] for r in client.get(f"/api/songs/{song_id}/repair-runs").json()["runs"]]
            assert len(all_ids) >= 5 and all_ids[0] == run1
            # 当前激活为 run1，先删最后一步（非当前）-> 当前仍为 run1
            del_non_cur = client.delete(f"/api/songs/{song_id}/repair-runs/{all_ids[-1]}")
            assert del_non_cur.status_code == 200 and del_non_cur.json()["repair_run_id"] == run1
            assert client.delete(f"/api/songs/{song_id}/repair-runs/nonexistent_run").status_code == 404

            # 激活倒数第二步并删除它 -> 自动回退到其前一步
            rem_ids = [r["run_id"] for r in client.get(f"/api/songs/{song_id}/repair-runs").json()["runs"]]
            assert client.post(f"/api/songs/{song_id}/repair-runs/{rem_ids[-1]}/activate").status_code == 200
            del_cur_last = client.delete(f"/api/songs/{song_id}/repair-runs/{rem_ids[-1]}")
            assert del_cur_last.status_code == 200 and del_cur_last.json()["repair_run_id"] == rem_ids[-2]

            # 激活第 1 步 run1 并删除它 -> 自动回退到原始状态 (None)
            assert client.post(f"/api/songs/{song_id}/repair-runs/{run1}/activate").status_code == 200
            del_first = client.delete(f"/api/songs/{song_id}/repair-runs/{run1}")
            assert del_first.status_code == 200 and del_first.json()["repair_run_id"] is None
            assert client.get(f"/api/songs/{song_id}/repair-runs").json()["current"] is None

            # 9f. 批量清空接口仍可用
            clr = client.delete(f"/api/songs/{song_id}/repair-runs")
            assert clr.status_code == 200 and clr.json()["cleared"] >= 1 and clr.json()["repair_run_id"] is None
            runs_after_clr = client.get(f"/api/songs/{song_id}/repair-runs").json()
            assert runs_after_clr["current"] is None and runs_after_clr["runs"] == []

            # 10. 删除歌曲
            assert client.delete(f"/api/songs/{song_id}").status_code == 204
            assert client.get(f"/api/songs/{song_id}").status_code == 404
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_default_ops_match_real_signatures() -> None:
    """回归：studio 默认适配函数调用底层全部 8 个算法入口时参数名与返回值必须严格匹配。"""
    import inspect
    from types import SimpleNamespace
    from song_edit import (
        asr as asr_mod,
        beautify as beautify_mod,
        mix as mix_mod,
        pipeline,
        separate as sep_mod,
        stem_midi as stem_midi_mod,
    )
    from song_edit.gui import studio as studio_mod

    tmp = Path("/data/local/tmp/song_edit_default_ops_sig")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    v_in = tmp / "vocals.wav"
    acc_in = tmp / "acc.wav"
    v_in.write_bytes(_make_wav_bytes(1.0))
    acc_in.write_bytes(_make_wav_bytes(1.0))

    orig_sep_ready = sep_mod.check_ready
    orig_sep_tracks = sep_mod.separate_tracks
    orig_midi_ready = stem_midi_mod.check_ready
    orig_midi_tx = stem_midi_mod.transcribe_stems
    orig_asr_ready = asr_mod.check_ready
    orig_asr_tl = asr_mod.transcribe_timeline
    orig_extract = beautify_mod.extract_f0_and_notes
    orig_detect = beautify_mod.detect_issues
    orig_fix = beautify_mod.apply_beautify_fix
    orig_edit_vocals = pipeline.edit_vocals
    orig_edit_melody = pipeline.edit_melody
    orig_mix_back = mix_mod.mix_back

    sig_sep = inspect.signature(orig_sep_tracks)
    sig_midi = inspect.signature(orig_midi_tx)
    sig_asr = inspect.signature(orig_asr_tl)
    sig_extract = inspect.signature(orig_extract)
    sig_detect = inspect.signature(orig_detect)
    sig_fix = inspect.signature(orig_fix)
    sig_vocals = inspect.signature(orig_edit_vocals)
    sig_melody = inspect.signature(orig_edit_melody)
    sig_mix = inspect.signature(orig_mix_back)

    def stub_sep_tracks(*args: Any, **kwargs: Any) -> Any:
        bound = sig_sep.bind(*args, **kwargs)
        out_dir = Path(bound.arguments["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        vp = out_dir / "vocals.wav"
        ap = out_dir / "accompaniment.wav"
        vp.write_bytes(v_in.read_bytes())
        ap.write_bytes(acc_in.read_bytes())
        return SimpleNamespace(vocals=vp, accompaniment=ap, stems={"vocals": vp, "accompaniment": ap})

    def stub_midi_tx(*args: Any, **kwargs: Any) -> Any:
        bound = sig_midi.bind(*args, **kwargs)
        out_dir = Path(bound.arguments["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        jp = out_dir / "accompaniment.midi.json"
        jp.write_text("{}", encoding="utf-8")
        return {"accompaniment": jp}

    def stub_asr_tl(*args: Any, **kwargs: Any) -> Any:
        sig_asr.bind(*args, **kwargs)
        return {
            "sentences": [{"index": 0, "start": 0.0, "end": 1.0, "text": "测试"}],
            "words": [
                {"text": "测", "start": 0.0, "end": 0.5, "sentence": 0},
                {"text": "试", "start": 0.5, "end": 1.0, "sentence": None},
            ],
        }

    def stub_extract(*args: Any, **kwargs: Any) -> Any:
        sig_extract.bind(*args, **kwargs)
        return {"f0": [220.0], "hop_sec": beautify_mod.HOP_SEC, "notes": []}

    def stub_detect(*args: Any, **kwargs: Any) -> Any:
        sig_detect.bind(*args, **kwargs)
        return ([], 120.0)

    def stub_fix(*args: Any, **kwargs: Any) -> Any:
        sig_fix.bind(*args, **kwargs)
        return {"audio_fixed": v_in, "f0_fixed": tmp / "f0.npy", "regions": [], "sentences_fixed": None}

    def stub_edit_vocals(*args: Any, **kwargs: Any) -> Any:
        bound = sig_vocals.bind(*args, **kwargs)
        out_p = Path(bound.arguments["out_path"])
        out_p.write_bytes(v_in.read_bytes())
        return SimpleNamespace(output=object(), output_path=out_p)

    def stub_edit_melody(*args: Any, **kwargs: Any) -> Any:
        bound = sig_melody.bind(*args, **kwargs)
        out_p = Path(bound.arguments["out_path"])
        out_p.write_bytes(v_in.read_bytes())
        return SimpleNamespace(output=object(), output_path=out_p)

    def stub_mix_back(*args: Any, **kwargs: Any) -> Any:
        bound = sig_mix.bind(*args, **kwargs)
        out_p = Path(bound.arguments["out_path"])
        out_p.write_bytes(v_in.read_bytes())
        return SimpleNamespace(output=object())

    sep_mod.check_ready = lambda: []  # type: ignore[assignment]
    sep_mod.separate_tracks = stub_sep_tracks  # type: ignore[assignment]
    stem_midi_mod.check_ready = lambda: []  # type: ignore[assignment]
    stem_midi_mod.transcribe_stems = stub_midi_tx  # type: ignore[assignment]
    asr_mod.check_ready = lambda: []  # type: ignore[assignment]
    asr_mod.transcribe_timeline = stub_asr_tl  # type: ignore[assignment]
    beautify_mod.extract_f0_and_notes = stub_extract  # type: ignore[assignment]
    beautify_mod.detect_issues = stub_detect  # type: ignore[assignment]
    beautify_mod.apply_beautify_fix = stub_fix  # type: ignore[assignment]
    pipeline.edit_vocals = stub_edit_vocals  # type: ignore[assignment]
    pipeline.edit_melody = stub_edit_melody  # type: ignore[assignment]
    mix_mod.mix_back = stub_mix_back  # type: ignore[assignment]
    try:
        stems = studio_mod._default_separate_stems(v_in, tmp / "stems", 0)
        assert "vocals" in stems and "accompaniment" in stems
        mids = studio_mod._default_transcribe_stems_midi(stems, tmp / "stems", 0)
        assert "accompaniment" in mids
        sents = studio_mod._default_extract_lyrics(v_in, 1.0, 0)
        assert len(sents) == 1 and sents[0]["text"] == "测试"
        assert studio_mod._default_extract_f0_notes(v_in, tmp / "bf", 0)["f0"] == [220.0]
        assert studio_mod._default_detect_issues(v_in, tmp / "bf", sents, None, "algorithm", 0) == ([], 120.0)
        assert studio_mod._default_apply_fix(v_in, tmp / "bf", [], sents, 0)["audio_fixed"] == v_in
        out_l = studio_mod._default_edit_lyric(v_in, 1.0, 5.0, ["原词"], ["新词"], tmp / "lyr", 0)
        assert out_l.is_file()
        out_m = studio_mod._default_edit_melody(v_in, 1.0, 5.0, {"mode": "transpose", "transpose": 2}, tmp / "mel", 0)
        assert out_m.is_file()
        out_x = studio_mod._default_mix_stems(v_in, out_l, acc_in, tmp / "mix.wav", mode="stems", vocal_gain=1.0, accomp_gain=-1.0)
        assert out_x.is_file()
    finally:
        sep_mod.check_ready = orig_sep_ready
        sep_mod.separate_tracks = orig_sep_tracks
        stem_midi_mod.check_ready = orig_midi_ready
        stem_midi_mod.transcribe_stems = orig_midi_tx
        asr_mod.check_ready = orig_asr_ready
        asr_mod.transcribe_timeline = orig_asr_tl
        beautify_mod.extract_f0_and_notes = orig_extract
        beautify_mod.detect_issues = orig_detect
        beautify_mod.apply_beautify_fix = orig_fix
        pipeline.edit_vocals = orig_edit_vocals
        pipeline.edit_melody = orig_edit_melody
        mix_mod.mix_back = orig_mix_back
        shutil.rmtree(tmp, ignore_errors=True)


def test_studio_profile_sse_and_atomic_multi_plan() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception:
        print("    （跳过：缺 TestClient 依赖）")
        return

    from song_edit.gui.app import create_app

    tmp = Path("/data/local/tmp/song_edit_studio_multi_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    ops = _mock_ops()
    orig_edit_melody = ops.edit_melody
    fail_melody = False

    def guarded_edit_melody(*args: Any, **kwargs: Any) -> Path:
        if fail_melody:
            raise RuntimeError("boom on step 2")
        return orig_edit_melody(*args, **kwargs)

    ops.edit_melody = guarded_edit_melody  # type: ignore[method-assign]

    def fake_agent(req: Dict[str, Any], emit: Any) -> Dict[str, Any]:
        emit({"type": "status", "text": "分析请求中…"})
        emit({"type": "tool", "name": "get_music_profile", "text": "查看歌曲调性与和弦…"})
        emit({"type": "tool_done", "name": "get_music_profile", "ok": True, "text": "C 大调 · 116 BPM"})
        msg = req["message"]
        if "配方" in msg:
            return {
                "action": "recipe",
                "say": "套用抒情柔化配方",
                "execute": True,
                "interval": [0.2, 1.6],
                "recipe": {"name": "lyrical_soft", "label": "抒情柔化", "intensity": 1.0},
                "steps": [
                    {"action": "technique", "interval": [0.2, 1.6], "technique": {"technique": "onset", "mode": "soft", "strength": 0.55}, "label": "技巧：柔和起音（0.2–1.6s）"},
                    {"action": "technique", "interval": [0.2, 1.6], "technique": {"technique": "vibrato", "mode": "add", "strength": 0.35, "rate_hz": 5.2}, "label": "技巧：添加颤音（0.2–1.6s）"},
                ],
            }
        return {
            "action": "multi",
            "say": "先柔和起音再升高两个半音",
            "execute": True,
            "interval": [0.2, 1.6],
            "steps": [
                {"action": "technique", "interval": [0.2, 1.6], "technique": {"technique": "onset", "mode": "soft", "strength": 0.55}, "label": "技巧：柔和起音（0.2–1.6s）"},
                {"action": "melody", "interval": [0.2, 1.6], "melody": {"mode": "transpose", "transpose": 2, "notes": None}, "label": "改旋律：移调 +2 半音（0.2–1.6s）"},
            ],
            "warnings": ["测试提示"],
        }

    try:
        app = create_app(data_dir=tmp, studio_ops=ops, agent_runner=fake_agent)
        with TestClient(app) as client:
            body, ct = _multipart_upload("多步测试.wav", _make_wav_bytes(duration_s=4.0), {"bpm": "120", "time_signature": "4/4"})
            song_id = client.post("/api/songs", content=body, headers={"Content-Type": ct}).json()["song_id"]
            pj = client.post(f"/api/songs/{song_id}/process").json()["job_id"]
            assert _poll_until_done(client, pj)["status"] == "done"

            # 1. 乐理画像接口与详情摘要
            meta = client.get(f"/api/songs/{song_id}").json()
            assert meta.get("musicProfile") and meta["musicProfile"]["key"]
            prof = client.get(f"/api/songs/{song_id}/profile").json()
            assert prof["key"] and prof["vocal_range"] and len(prof["chords"]) >= 1

            # 2. SSE 流式对话触发多步计划 -> 生成 1 条原子操作快照
            with client.stream("POST", f"/api/songs/{song_id}/chat/stream", json={"message": "柔和后升全音", "selection": [0.2, 1.6]}) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers.get("content-type", "")
                raw_sse = "".join(resp.iter_text())
            assert "event: tool\n" in raw_sse and "event: tool_done\n" in raw_sse and "event: done\n" in raw_sse
            done_line = [ln for ln in raw_sse.splitlines() if ln.startswith("data:")][-1]
            done_payload = json.loads(done_line[5:].strip())
            assert done_payload["job_id"] and len(done_payload["plan"]["steps"]) == 2
            j1 = _poll_until_done(client, done_payload["job_id"])
            assert j1["status"] == "done" and j1.get("repair_run_id")

            runs1 = client.get(f"/api/songs/{song_id}/repair-runs").json()
            assert len(runs1["runs"]) == 1
            assert runs1["runs"][0]["operation"] == "multi"
            assert runs1["runs"][0].get("regions") and len(runs1["runs"][0]["regions"]) >= 1
            assert runs1["current"].get("regions") and len(runs1["current"]["regions"]) >= 1

            # 3. 语义配方执行 -> 第 2 条原子快照
            r_rec = client.post(f"/api/songs/{song_id}/chat", json={"message": "使用配方", "selection": [0.2, 1.6]}).json()
            j2 = _poll_until_done(client, r_rec["job_id"])
            assert j2["status"] == "done"
            run2 = j2["repair_run_id"]
            runs2 = client.get(f"/api/songs/{song_id}/repair-runs").json()
            assert len(runs2["runs"]) == 2 and runs2["runs"][1]["operation"] == "recipe"

            # 4. 第 2 步失败 -> 原子回滚，历史版本与当前激活版本均不变
            fail_melody = True
            r_fail = client.post(f"/api/songs/{song_id}/chat", json={"message": "先技巧后旋律", "selection": [0.2, 1.6]}).json()
            j_fail = _poll_until_done(client, r_fail["job_id"])
            assert j_fail["status"] == "error" and "boom on step 2" in j_fail["error"]["message"]
            runs_after_fail = client.get(f"/api/songs/{song_id}/repair-runs").json()
            assert len(runs_after_fail["runs"]) == 2
            assert runs_after_fail["current"]["run_id"] == run2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_studio_midi_edit_endpoints_and_agent() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception:
        print("    （跳过：缺 TestClient 依赖）")
        return

    from song_edit.gui.app import create_app

    tmp = Path("/data/local/tmp/song_edit_studio_phase3_midi_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    def fake_agent(req: Dict[str, Any], emit: Any) -> Dict[str, Any]:
        msg = req["message"]
        if "多步" in msg:
            return {
                "action": "multi",
                "say": "同时柔化人声并叠加弦乐铺底",
                "execute": True,
                "interval": [0.2, 2.0],
                "steps": [
                    {"action": "technique", "interval": [0.2, 2.0], "technique": {"technique": "onset", "mode": "soft", "strength": 0.55}, "label": "技巧：柔和起音"},
                    {"action": "midi", "interval": [0.2, 2.0], "midi": {"instrument": "strings", "pattern": "strings_pad", "blend_mode": "layer", "gain_db": -3.0, "reverb": 0.2}, "label": "伴奏 MIDI：弦乐铺底"},
                ],
            }
        return {
            "action": "midi",
            "say": "加入钢琴分解伴奏",
            "execute": True,
            "interval": [0.2, 2.0],
            "midi": {"instrument": "piano", "pattern": "piano_arp", "blend_mode": "layer", "gain_db": -2.0, "reverb": 0.2},
        }

    try:
        app = create_app(data_dir=tmp, studio_ops=_mock_ops(), agent_runner=fake_agent)
        with TestClient(app) as client:
            # 1. 乐器能力探测接口
            caps = client.get("/api/midi/instruments")
            assert caps.status_code == 200
            cap_json = caps.json()
            assert len(cap_json["instruments"]) == 8 and len(cap_json["patterns"]) == 8
            inst_ids = {x["id"] for x in cap_json["instruments"]}
            assert {"eguitar_clean", "eguitar_dist"} <= inst_ids

            # 1b. 伴奏 MIDI SFZ 预听接口
            import io
            import numpy as np
            import soundfile as sf

            prev_notes = [
                {"start": 1.0, "end": 1.6, "midi": 60, "velocity": 90},
                {"start": 1.6, "end": 2.2, "midi": 64, "velocity": 88},
            ]
            prev_res = client.post(
                "/api/midi/preview",
                json={"instrument": "piano", "notes": prev_notes, "start": 0.8, "end": 2.4, "reverb": 0.2},
            )
            assert prev_res.status_code == 200, prev_res.text
            assert "audio/wav" in prev_res.headers.get("content-type", "")
            assert prev_res.headers.get("X-Midi-Engine") == "pysfizz"
            pv_y, pv_sr = sf.read(io.BytesIO(prev_res.content), dtype="float32", always_2d=True)
            assert pv_sr == 44100 and 0.005 < float(np.max(np.abs(pv_y))) <= 0.99

            assert client.post("/api/midi/preview", json={"instrument": "piano", "notes": [], "start": 0.0, "end": 1.0}).status_code == 400
            assert client.post("/api/midi/preview", json={"instrument": "kazoo", "notes": prev_notes, "start": 0.8, "end": 2.4}).status_code == 400
            assert client.post("/api/midi/preview", json={"instrument": "piano", "notes": prev_notes, "start": 5.0, "end": 7.0}).status_code == 400

            body, ct = _multipart_upload("伴奏编辑.wav", _make_wav_bytes(duration_s=3.0), {"bpm": "120", "time_signature": "4/4"})
            song_id = client.post("/api/songs", content=body, headers={"Content-Type": ct}).json()["song_id"]
            pj = client.post(f"/api/songs/{song_id}/process").json()["job_id"]
            assert _poll_until_done(client, pj)["status"] == "done"

            # 2. 保存手改钢琴分轨 MIDI 草稿并回读 / 下载
            edited_notes = [
                {"start": 0.2, "end": 0.8, "midi": 64, "velocity": 92},
                {"start": 0.9, "end": 1.6, "midi": 67, "velocity": 88},
            ]
            put_res = client.put(
                f"/api/songs/{song_id}/stems/piano/midi",
                json={"notes": edited_notes, "instrument": "piano"},
            )
            assert put_res.status_code == 200 and put_res.json()["note_count"] == 2
            got_midi = client.get(f"/api/songs/{song_id}/stems/piano/midi").json()
            assert got_midi["note_count"] == 2 and got_midi["notes"][1]["midi"] == 67
            assert client.get(f"/api/songs/{song_id}/stems/piano/midi/download").content.startswith(b"MThd")

            # 3. 触发渲染并融合到伴奏 -> 产生 operation="midi" 快照与可访问的伴奏 WAV
            rend = client.post(
                f"/api/songs/{song_id}/midi/render",
                json={
                    "instrument": "piano",
                    "stem_id": "piano",
                    "blend_mode": "replace_stem",
                    "gain_db": -2.0,
                    "reverb": 0.25,
                    "notes": edited_notes,
                },
            )
            assert rend.status_code == 200, rend.text
            j1 = _poll_until_done(client, rend.json()["job_id"])
            assert j1["status"] == "done" and j1.get("repair_run_id")
            run1 = j1["repair_run_id"]
            assert client.get(f"/api/songs/{song_id}/audio?variant=accomp_fixed&run_id={run1}").status_code == 200

            # 4. 通过 Agent /chat 触发 action="midi" 与 action="multi"（人声+伴奏联合）
            c1 = client.post(f"/api/songs/{song_id}/chat", json={"message": "加钢琴琶音", "selection": [0.2, 2.0]}).json()
            assert _poll_until_done(client, c1["job_id"])["status"] == "done"

            c2 = client.post(f"/api/songs/{song_id}/chat", json={"message": "多步联合调整", "selection": [0.2, 2.0]}).json()
            j3 = _poll_until_done(client, c2["job_id"])
            assert j3["status"] == "done" and j3.get("repair_run_id")

            runs = client.get(f"/api/songs/{song_id}/repair-runs").json()["runs"]
            assert [r["operation"] for r in runs] == ["midi", "midi", "multi"]

            # 5. 修复结果分轨列表（stems_fixed）应包含新增弦乐轨且 variant=fixed 音频与 MIDI 可读取
            meta_fixed = client.get(f"/api/songs/{song_id}").json()
            fixed_ids = [s["id"] for s in meta_fixed.get("stems_fixed") or []]
            assert "vocals" in fixed_ids and "accompaniment" in fixed_ids and "strings" in fixed_ids, fixed_ids
            assert client.get(f"/api/songs/{song_id}/stems/vocals?variant=fixed").status_code == 200
            assert client.get(f"/api/songs/{song_id}/stems/accompaniment?variant=fixed").status_code == 200
            assert client.get(f"/api/songs/{song_id}/stems/strings?variant=fixed").status_code == 200
            str_midi = client.get(f"/api/songs/{song_id}/stems/strings/midi?variant=fixed")
            assert str_midi.status_code == 200 and str_midi.json()["note_count"] > 0
            # 切回 run1 时，run1 尚未加弦乐，stems_fixed 应同步不含 strings
            assert client.post(f"/api/songs/{song_id}/repair-runs/{run1}/activate").status_code == 200
            fixed_ids_r1 = [s["id"] for s in client.get(f"/api/songs/{song_id}").json().get("stems_fixed") or []]
            assert "strings" not in fixed_ids_r1, fixed_ids_r1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _pid_alive(pid: int) -> bool:
    """判断给定 PID 是否仍在运行（已退出或待回收僵尸进程视为已退出）。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():
        try:
            content = stat.read_text(encoding="utf-8", errors="replace")
            after_comm = content.rsplit(")", 1)[-1].strip()
            if after_comm.startswith("Z"):
                return False
        except OSError:
            return False
    return True


def test_studio_jobs_pruning() -> None:
    tmp = Path("/data/local/tmp/song_edit_studio_prune_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        # 1) 混合 running 与终态任务：超出 MAX_KEPT_JOBS 时淘汰最早的已结束任务，永不淘汰 running
        studio = StudioManager(data_dir=tmp / "mixed", ops=_mock_ops())
        running_ids = [studio._new_job("process", f"s_run_{i}")["id"] for i in range(3)]

        terminal_states = ("done", "error", "cancelled")
        finished_ids: List[str] = []
        extra_finished = MAX_KEPT_JOBS + 12
        for i in range(extra_finished):
            j = studio._new_job("fix", f"s_fin_{i}")
            j["status"] = terminal_states[i % len(terminal_states)]
            finished_ids.append(j["id"])

        # 再新建一个 running 任务，触发对最后那条终态任务的淘汰收敛
        tail_running = studio._new_job("analyze", "s_tail_run")["id"]
        assert len(studio.jobs) == MAX_KEPT_JOBS, len(studio.jobs)
        for rid in running_ids + [tail_running]:
            assert rid in studio.jobs, f"running 任务 {rid} 不应被淘汰"

        # 剩余终态槽位 = MAX_KEPT_JOBS - 4（3 个早期 running + 1 个尾部 running）
        kept_finished = MAX_KEPT_JOBS - 4
        evicted_count = extra_finished - kept_finished
        for old_id in finished_ids[:evicted_count]:
            assert old_id not in studio.jobs, f"最早的已结束任务 {old_id} 应被淘汰"
        for recent_id in finished_ids[evicted_count:]:
            assert recent_id in studio.jobs, f"较新的已结束任务 {recent_id} 应保留"

        # 2) 全 running 超出上限：一个也不淘汰；转为终态后再新建任务时正常按上限淘汰
        studio2 = StudioManager(data_dir=tmp / "all_running", ops=_mock_ops())
        all_run_ids = [studio2._new_job("process", f"r_{i}")["id"] for i in range(MAX_KEPT_JOBS + 5)]
        assert len(studio2.jobs) == MAX_KEPT_JOBS + 5
        assert all(jid in studio2.jobs for jid in all_run_ids)

        for jid in all_run_ids[:10]:
            studio2.jobs[jid]["status"] = "done"
        newest = studio2._new_job("fix", "r_new")["id"]
        assert len(studio2.jobs) == MAX_KEPT_JOBS
        assert newest in studio2.jobs
        for jid in all_run_ids[:6]:
            assert jid not in studio2.jobs
        for jid in all_run_ids[6:]:
            assert jid in studio2.jobs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_studio_cancel_kills_subprocess_and_releases_gpu() -> None:
    tmp = Path("/data/local/tmp/song_edit_studio_cancel_subproc_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    child_code = (
        "import os, sys, time\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
        "    f.write(str(os.getpid()))\n"
        "    f.flush()\n"
        "time.sleep(30)\n"
    )

    async def _run() -> None:
        studio = StudioManager(data_dir=tmp, ops=_mock_ops())
        assert studio.gpu_status() == {"busy": False, "holder": None, "queued": 0}

        pid_file = tmp / "child.pid"
        job1 = studio._new_job("process", "song_cancel_1")

        def blocking_fn(job: Dict[str, Any]) -> None:
            runtime.run_subprocess(
                [sys.executable, "-c", child_code, str(pid_file)],
                timeout=30.0,
            )
            job["status"] = "done"

        task1 = asyncio.create_task(studio._run_locked(job1, blocking_fn))
        job1["_task"] = task1

        # 等待子进程真实拉起并写出 PID
        child_pid = 0
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pid_file.is_file():
                raw = pid_file.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    child_pid = int(raw)
                    break
            await asyncio.sleep(0.02)

        assert child_pid > 0, "阻塞子进程未启动或未写出 PID"
        assert _pid_alive(child_pid), f"子进程应当正在运行：pid={child_pid}"
        assert studio.gpu_status()["busy"] is True
        assert studio.gpu_status()["holder"] == "process:song_cancel_1"

        # 取消运行中的任务：须在 2 秒内杀死真实子进程、收敛为 cancelled 并释放 GPU 锁
        t0 = time.monotonic()
        cancel_res = studio.cancel_job(job1["id"])
        assert cancel_res is not None and cancel_res.get("cancelled") is True
        await asyncio.wait_for(task1, timeout=2.0)
        elapsed = time.monotonic() - t0

        assert elapsed < 2.0, f"取消响应过慢：{elapsed:.3f}s"
        assert job1["status"] == "cancelled", job1
        assert studio.gpu_status() == {"busy": False, "holder": None, "queued": 0}
        assert studio._gpu_holder is None

        reap_deadline = time.monotonic() + 0.5
        while time.monotonic() < reap_deadline and _pid_alive(child_pid):
            await asyncio.sleep(0.02)
        assert not _pid_alive(child_pid), f"取消后子进程仍残留：pid={child_pid}"

        # 后续任务应能立即拿到 GPU 锁并干净完成
        seen_busy: List[Dict[str, Any]] = []
        job2 = studio._new_job("fix", "song_cancel_2")

        def quick_fn(job: Dict[str, Any]) -> None:
            seen_busy.append(studio.gpu_status())
            job["status"] = "done"
            job["progress"] = 100
            job["message"] = "ok"

        t_next = time.monotonic()
        task2 = asyncio.create_task(studio._run_locked(job2, quick_fn))
        job2["_task"] = task2
        await asyncio.wait_for(task2, timeout=1.0)
        assert (time.monotonic() - t_next) < 1.0
        assert job2["status"] == "done"
        assert seen_busy and seen_busy[0]["busy"] is True and seen_busy[0]["holder"] == "fix:song_cancel_2"
        assert studio.gpu_status() == {"busy": False, "holder": None, "queued": 0}

        # 附带验证：排队中的任务被取消不会执行、且不影响持锁任务正常完成
        gate = threading.Event()
        entered = threading.Event()
        job3 = studio._new_job("fix", "song_hold")
        job4 = studio._new_job("fix", "song_wait")
        job4_ran = False

        def hold_fn(job: Dict[str, Any]) -> None:
            entered.set()
            gate.wait(timeout=3.0)
            job["status"] = "done"

        def wait_fn(job: Dict[str, Any]) -> None:
            nonlocal job4_ran
            job4_ran = True
            job["status"] = "done"

        task3 = asyncio.create_task(studio._run_locked(job3, hold_fn))
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task4 = asyncio.create_task(studio._run_locked(job4, wait_fn))
        wait_deadline = time.monotonic() + 1.0
        while not job4.get("waiting") and time.monotonic() < wait_deadline:
            await asyncio.sleep(0.01)
        assert job4.get("waiting") is True

        c4 = studio.cancel_job(job4["id"])
        assert c4 is not None and c4["status"] == "cancelled"
        await asyncio.wait_for(task4, timeout=1.0)
        assert job4["status"] == "cancelled" and not job4_ran

        gate.set()
        await asyncio.wait_for(task3, timeout=1.0)
        assert job3["status"] == "done"
        assert studio.gpu_status() == {"busy": False, "holder": None, "queued": 0}

    try:
        asyncio.run(_run())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
