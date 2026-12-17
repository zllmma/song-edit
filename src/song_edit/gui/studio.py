"""song-edit Studio 核心状态机与异步任务调度层。

职责：
- 管理每首歌的工作目录（``<data_dir>/<song_id>/``）、元数据落盘与水合；
- 通过 ``GpuCoordinator`` 统一协调 Studio 后台线程与 CLI ``JobManager`` 的 GPU 独占；
- 通过 ``CancellationToken`` / ``bind_cancel_token`` 将任务取消穿透到所有底层推理子进程组，
  确保取消时立即杀进程、且仅在工作线程退出后释放 GPU 锁；
- 通过 ``StudioMediaMixin``、``StudioArrangeMixin``、``StudioActionsMixin`` 组合完整工作台能力，
  并向路由层与测试统一 re-export ``studio_helpers`` 的公共符号。
"""
from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import traceback
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence
import uuid

import numpy as np
import soundfile as sf

from .. import (
    beautify,
    midi_synth,
    pipeline,
)
from ..runtime import (
    REPO,
    CancellationToken,
    ProcessCancelled,
    bind_cancel_token,
)
from . import versions
from .jobs import GpuCoordinator, normalize_gpu_id
from .studio_actions import StudioActionsMixin
from .studio_arrange import StudioArrangeMixin
from .studio_helpers import (
    DEFAULT_STUDIO_DIR,
    HEAVY_KEYS,
    StudioOps,
    _JobCancelled,
    _arrange_timeline,
    _default_apply_fix,
    _default_apply_stretch,
    _default_apply_technique,
    _default_detect_issues,
    _default_edit_lyric,
    _default_edit_melody,
    _default_extract_f0_notes,
    _default_extract_lyrics,
    _default_mix_stems,
    _default_render_midi_accompaniment,
    _default_separate_stems,
    _default_transcribe_stems_midi,
    _filename_stem,
    _map_chord_times,
    _rewrite_sentences_for_lyric_edit,
    _slug_from_name,
    _word_time_mapper,
    find_demo_wav,
    parse_bpm,
    parse_multipart_form,
    parse_time_signature,
    sentences_to_timeline,
)
from .studio_media import StudioMediaMixin

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = DEFAULT_STUDIO_DIR
MAX_KEPT_JOBS = 100
_TERMINAL_JOB_STATUSES = frozenset({"done", "error", "cancelled"})

__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_STUDIO_DIR",
    "HEAVY_KEYS",
    "MAX_KEPT_JOBS",
    "REPO",
    "StudioManager",
    "StudioOps",
    "_JobCancelled",
    "_arrange_timeline",
    "_default_apply_fix",
    "_default_apply_stretch",
    "_default_apply_technique",
    "_default_detect_issues",
    "_default_edit_lyric",
    "_default_edit_melody",
    "_default_extract_f0_notes",
    "_default_extract_lyrics",
    "_default_mix_stems",
    "_default_render_midi_accompaniment",
    "_default_separate_stems",
    "_default_transcribe_stems_midi",
    "_filename_stem",
    "_map_chord_times",
    "_rewrite_sentences_for_lyric_edit",
    "_slug_from_name",
    "_word_time_mapper",
    "beautify",
    "find_demo_wav",
    "parse_bpm",
    "parse_multipart_form",
    "parse_time_signature",
    "sentences_to_timeline",
]


class StudioManager(StudioMediaMixin, StudioArrangeMixin, StudioActionsMixin):
    """歌曲持久化、版本切换与可取消异步任务调度中心。"""

    def __init__(
        self,
        *,
        data_dir: Optional[Path] = None,
        ops: Optional[StudioOps] = None,
        default_gpu: Optional[int] = None,
        gpu_coordinator: Optional[GpuCoordinator] = None,
    ) -> None:
        self.data_dir = (Path(data_dir) if data_dir is not None else DEFAULT_STUDIO_DIR).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ops = ops or StudioOps()
        self.default_gpu = default_gpu

        self.songs: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._gpu_coordinator = gpu_coordinator if gpu_coordinator is not None else GpuCoordinator()
        self._load_existing()

    @property
    def _gpu_holder(self) -> Optional[str]:
        return self._gpu_coordinator.status()["holder"]

    def gpu_status(self) -> Dict[str, Any]:
        """返回统一 GPU 协调器的当前占用与排队状态。"""
        return self._gpu_coordinator.status()

    # ------------------------------------------------------------------
    # 歌曲持久化与水合
    # ------------------------------------------------------------------
    def _meta_path(self, song_id: str) -> Path:
        return self.data_dir / f"{song_id}.meta.json"

    def _load_existing(self) -> None:
        for path in self.data_dir.glob("*.meta.json"):
            try:
                song = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(song, dict) and song.get("id"):
                self.songs[str(song["id"])] = song

    def _save_song(self, song: Dict[str, Any]) -> None:
        slim = {k: v for k, v in song.items() if k not in HEAVY_KEYS}
        self._meta_path(song["id"]).write_text(
            json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        work = Path(song["work_dir"]) if song.get("work_dir") else self.data_dir / song["id"]
        work.mkdir(parents=True, exist_ok=True)
        if any(k in song for k in ("sentences", "sentencesOrig", "notes", "issues")):
            editor = {
                "sentences": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesOrig": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesFixed": song.get("sentencesFixed") or [],
                "notes": song.get("notes") or [],
                "duration": song.get("duration"),
                "issues": song.get("issues") or [],
            }
            (work / "editor.json").write_text(json.dumps(editor, ensure_ascii=False), encoding="utf-8")

    def hydrate(self, song: Dict[str, Any]) -> Dict[str, Any]:
        work = Path(song["work_dir"]) if song.get("work_dir") else self.data_dir / song["id"]
        if not work.is_dir():
            return song
        hop = beautify.HOP_SEC
        f0_path = work / "f0_orig.npy"
        if f0_path.is_file() and "f0Orig" not in song:
            song["f0Orig"] = {"hopSec": hop, "hz": np.load(f0_path, allow_pickle=False).astype(float).tolist()}
        fixed_f0 = work / "f0_fixed.npy"
        if fixed_f0.is_file():
            song["f0Fixed"] = {"hopSec": hop, "hz": np.load(fixed_f0, allow_pickle=False).astype(float).tolist()}
        elif song.get("f0Orig") and "f0Fixed" not in song:
            song["f0Fixed"] = {"hopSec": hop, "hz": list(song["f0Orig"]["hz"])}
        wf_path = work / "waveform.npy"
        if wf_path.is_file() and "waveform" not in song:
            song["waveform"] = np.load(wf_path, allow_pickle=False).astype(float).tolist()
        ed_path = work / "editor.json"
        if ed_path.is_file():
            try:
                ed = json.loads(ed_path.read_text(encoding="utf-8"))
                song.setdefault("sentences", ed.get("sentencesOrig") or ed.get("sentences") or [])
                if ed.get("sentencesOrig"):
                    song.setdefault("sentencesOrig", ed["sentencesOrig"])
                if ed.get("sentencesFixed"):
                    song["sentencesFixed"] = ed["sentencesFixed"]
                song.setdefault("notes", ed.get("notes") or [])
                if ed.get("duration") and not song.get("duration"):
                    song["duration"] = ed["duration"]
                if ed.get("issues") and not song.get("issues"):
                    song["issues"] = ed["issues"]
            except (OSError, json.JSONDecodeError) as exc:
                logger.debug("水合 editor.json 失败（%s）：%s", ed_path, exc)
        mel_path = work / "mel_u8.json"
        if mel_path.is_file() and "mel" not in song:
            try:
                song["mel"] = json.loads(mel_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.debug("水合 mel_u8.json 失败（%s）：%s", mel_path, exc)
        return song

    def get_song(self, song_id: str) -> Optional[Dict[str, Any]]:
        song = self.songs.get(song_id)
        if song is None:
            mp = self._meta_path(song_id)
            if mp.is_file():
                try:
                    song = json.loads(mp.read_text(encoding="utf-8"))
                    self.songs[song_id] = song
                except (OSError, json.JSONDecodeError):
                    return None
        if song is None:
            return None
        return self.hydrate(song)

    def _new_song_id(self, filename: str) -> str:
        slug = _slug_from_name(_filename_stem(filename))
        for _ in range(8):
            sid = f"song_{slug}_{uuid.uuid4().hex[:6]}"
            if sid not in self.songs and not (self.data_dir / sid).exists() and not self._meta_path(sid).exists():
                return sid
        return f"song_{uuid.uuid4().hex[:10]}"

    def list_songs(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for mp in self.data_dir.glob("*.meta.json"):
            try:
                song = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(song, dict) or not song.get("id"):
                continue
            sid = str(song["id"])
            work = Path(song.get("work_dir") or (self.data_dir / sid))
            if not ((work / "f0_orig.npy").is_file() or (work / "editor.json").is_file()):
                continue
            duration = song.get("duration")
            mtime = mp.stat().st_mtime
            items.append({
                "id": sid,
                "name": song.get("name") or sid,
                "duration": duration,
                "analyzed": bool(song.get("analyzed")),
                "issue_count": len(song.get("issues") or []),
                "pipeline": song.get("pipeline") or "audio",
                "updated_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
            })
        items.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
        return items

    def create_song_bytes(
        self,
        filename: str,
        payload: bytes,
        *,
        bpm: Optional[float] = None,
        time_signature: str = "4/4",
    ) -> str:
        name = _filename_stem(filename)
        song_id = self._new_song_id(filename)
        work_dir = self.data_dir / song_id
        work_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename.replace("\\", "/").split("/")[-1]).suffix or ".wav"
        src_name = f"{_slug_from_name(name)}{suffix}"
        if src_name.lower() == "audio.wav":
            src_name = f"upload{suffix}"
        raw_path = work_dir / src_name
        raw_path.write_bytes(payload)
        song = {
            "id": song_id,
            "name": name,
            "wav_path": str(raw_path),
            "work_dir": str(work_dir),
            "bpm": bpm,
            "bpm_user_set": bpm is not None,
            "time_signature": time_signature,
            "analyzed": False,
            "issues": [],
            "stems": [],
            "sections": [],
            "pipeline": "audio",
        }
        self.songs[song_id] = song
        self._save_song(song)
        return song_id

    def create_demo_song(
        self,
        *,
        bpm: Optional[float] = None,
        time_signature: str = "4/4",
    ) -> str:
        demo_wav = find_demo_wav()
        if demo_wav is None:
            raise FileNotFoundError("未找到示例音频（可设置 SONG_EDIT_DEMO_WAV）")
        return self.create_song_bytes(
            "刻在我心底的名字（示例）.wav",
            demo_wav.read_bytes(),
            bpm=bpm,
            time_signature=time_signature,
        )

    def running_jobs_for(self, song_id: str) -> List[str]:
        return [
            jid for jid, j in self.jobs.items()
            if j.get("song_id") == song_id and j.get("status") == "running"
        ]

    def delete_song(self, song_id: str) -> bool:
        if self.running_jobs_for(song_id):
            raise RuntimeError("这首歌还在处理中，请等任务结束后再删除")
        mp = self._meta_path(song_id)
        song = self.songs.pop(song_id, None)
        if song is None and not mp.is_file():
            return False
        work = Path((song or {}).get("work_dir") or (self.data_dir / song_id))
        try:
            resolved = work.resolve()
            if resolved.exists() and (resolved == self.data_dir or self.data_dir in resolved.parents):
                shutil.rmtree(resolved, ignore_errors=True)
        except OSError as exc:
            logger.debug("清理歌曲目录失败（%s）：%s", work, exc)
        mp.unlink(missing_ok=True)
        return True

    # ------------------------------------------------------------------
    # 异步任务生命周期、淘汰策略与统一 GPU 协调
    # ------------------------------------------------------------------
    def _prune_jobs(self) -> None:
        """超出 MAX_KEPT_JOBS 时按登记先后淘汰已结束任务，永不淘汰 running 任务。"""
        if len(self.jobs) <= MAX_KEPT_JOBS:
            return
        overflow = len(self.jobs) - MAX_KEPT_JOBS
        for jid in list(self.jobs.keys()):
            if overflow <= 0:
                break
            job = self.jobs.get(jid)
            if job is not None and job.get("status") in _TERMINAL_JOB_STATUSES:
                self.jobs.pop(jid, None)
                overflow -= 1

    @staticmethod
    def _mark_job_cancelled(job: Dict[str, Any]) -> None:
        job["cancelled"] = True
        job["status"] = "cancelled"
        job["stage"] = "ready"
        job["waiting"] = False
        job["queued"] = 0
        job["message"] = "已停止"

    @staticmethod
    def _public_job_view(job: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in job.items() if not k.startswith("_") and k != "plan"}

    def _new_job(self, kind: str, song_id: str, stage: Optional[str] = None) -> Dict[str, Any]:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        job: Dict[str, Any] = {
            "id": jid,
            "song_id": song_id,
            "kind": kind,
            "status": "running",
            "stage": stage or ("align" if kind == "process" else kind),
            "progress": 5,
            "message": "",
            "error": None,
            "waiting": False,
            "queued": 0,
            "_cancel_token": CancellationToken(),
            "_lock": threading.Lock(),
            "_started": False,
        }
        self.jobs[jid] = job
        self._prune_jobs()
        return job

    def start_process(self, song_id: str) -> str:
        job = self._new_job("process", song_id, stage="align")
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_process))
        return job["id"]

    def start_analyze(self, song_id: str, detect_mode: str = "algorithm") -> str:
        job = self._new_job("analyze", song_id, stage="analyze")
        job["detect_mode"] = detect_mode
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_analyze))
        return job["id"]

    def start_fix(self, song_id: str, issue_ids: Sequence[str], *, revert: bool = False) -> str:
        job = self._new_job("fix", song_id, stage="fix")
        job["issue_ids"] = list(issue_ids)
        job["revert"] = bool(revert)
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_fix))
        return job["id"]

    def start_technique(
        self,
        song_id: str,
        *,
        start: float,
        end: float,
        technique: str,
        mode: Optional[str] = None,
        strength: float = 0.65,
        rate_hz: float = 5.4,
        semitones: float = 1.8,
    ) -> str:
        job = self._new_job("technique", song_id, stage="fix")
        job["technique_cfg"] = {
            "start": float(start),
            "end": float(end),
            "technique": str(technique),
            "mode": mode,
            "strength": float(strength),
            "rate_hz": float(rate_hz),
            "semitones": float(semitones),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_technique))
        return job["id"]

    def start_stretch(
        self,
        song_id: str,
        *,
        start: float,
        end: float,
        delta_sec: float,
        delta_beats: Optional[float] = None,
        sync_accompaniment: bool = True,
        protect_consonant: bool = True,
        word_text: Optional[str] = None,
    ) -> str:
        job = self._new_job("stretch", song_id, stage="fix")
        job["stretch_cfg"] = {
            "start": float(start),
            "end": float(end),
            "delta_sec": float(delta_sec),
            "delta_beats": float(delta_beats) if delta_beats is not None else None,
            "sync_accompaniment": bool(sync_accompaniment),
            "protect_consonant": bool(protect_consonant),
            "word_text": str(word_text or "").strip() or None,
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_stretch))
        return job["id"]

    def start_melody(
        self,
        song_id: str,
        *,
        start: float,
        end: float,
        mode: str,
        transpose: Optional[int] = None,
        notes: Optional[Sequence[int]] = None,
        backend: Optional[str] = None,
    ) -> str:
        mode_norm = str(mode).strip().lower()
        mel_cfg: Dict[str, Any] = {
            "mode": mode_norm,
            "transpose": int(transpose) if transpose is not None else None,
            "notes": [int(x) for x in notes] if notes is not None else None,
            "backend": str(backend or pipeline.default_melody_backend(mode_norm)).strip().lower(),
        }
        return self.start_agent_action(
            song_id,
            {
                "action": "melody",
                "interval": [float(start), float(end)],
                "melody": mel_cfg,
                "execute": True,
            },
        )

    def start_midi_edit(
        self,
        song_id: str,
        *,
        instrument: str = "piano",
        notes: Optional[Sequence[Mapping[str, Any]]] = None,
        pattern: Optional[str] = None,
        start: Optional[float] = None,
        end: Optional[float] = None,
        stem_id: Optional[str] = None,
        blend_mode: str = "layer",
        gain_db: float = -3.0,
        reverb: float = 0.2,
    ) -> str:
        midi_cfg: Dict[str, Any] = {
            "instrument": midi_synth.resolve_instrument(instrument, pattern=pattern),
            "pattern": str(pattern).strip().lower() if pattern else None,
            "notes": [dict(n) for n in notes] if notes is not None else None,
            "stem_id": str(stem_id).strip() if stem_id else None,
            "blend_mode": str(blend_mode or "layer").strip().lower(),
            "gain_db": float(gain_db),
            "reverb": float(reverb),
        }
        iv = (
            [float(start), float(end)]
            if (start is not None and end is not None and float(end) > float(start))
            else None
        )
        return self.start_agent_action(
            song_id,
            {
                "action": "midi",
                "interval": iv,
                "midi": midi_cfg,
                "execute": True,
            },
        )

    def start_agent_action(self, song_id: str, plan: Dict[str, Any]) -> str:
        action = str(plan.get("action") or "edit")
        job = self._new_job(action, song_id, stage="fix")
        job["plan"] = copy.deepcopy(plan)
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_agent_action))
        return job["id"]

    @staticmethod
    def _ensure_job_lock(job: Dict[str, Any]) -> threading.Lock:
        job_lock = job.get("_lock")
        if not isinstance(job_lock, type(threading.Lock())):
            job_lock = threading.Lock()
            job["_lock"] = job_lock
        return job_lock

    def _is_job_cancelled(self, job: Dict[str, Any]) -> bool:
        if job.get("_committed"):
            return False
        token = job.get("_cancel_token")
        return bool(job.get("cancelled") or (isinstance(token, CancellationToken) and token.is_cancelled))

    def _check_not_cancelled(self, job: Dict[str, Any]) -> None:
        if self._is_job_cancelled(job):
            raise _JobCancelled()

    def _begin_commit(self, job: Dict[str, Any]) -> None:
        """进入不可取消的最终提交临界区；若此时已请求取消则立刻中断并不落盘。"""
        job_lock = self._ensure_job_lock(job)
        token = job.get("_cancel_token")
        with job_lock:
            if job.get("cancelled") or (isinstance(token, CancellationToken) and token.is_cancelled):
                raise _JobCancelled()
            job["_committing"] = True

    def _finish_commit(self, job: Dict[str, Any]) -> None:
        job_lock = self._ensure_job_lock(job)
        with job_lock:
            job["_committed"] = True

    def _abort_commit(self, job: Dict[str, Any]) -> None:
        job_lock = self._ensure_job_lock(job)
        with job_lock:
            if not job.get("_committed"):
                job["_committing"] = False

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        job_lock = self._ensure_job_lock(job)
        should_cancel = False
        cancel_rejected = False
        token = job.get("_cancel_token")
        with job_lock:
            if job.get("status") == "running":
                if job.get("_committing") or job.get("_committed"):
                    cancel_rejected = True
                    job["message"] = "正在保存版本，无法取消…"
                else:
                    should_cancel = True
                    job["cancelled"] = True
                    if not job.get("_started") or job.get("waiting"):
                        self._mark_job_cancelled(job)
                    else:
                        job["message"] = "正在停止…"
            elif job.get("status") == "done":
                cancel_rejected = True
        if should_cancel:
            if isinstance(token, CancellationToken):
                token.cancel()
            self._gpu_coordinator.wakeup()
        view = self._public_job_view(job)
        if cancel_rejected:
            view["cancel_rejected"] = True
        return view

    async def _run_locked(self, job: Dict[str, Any], fn: Callable[[Dict[str, Any]], None]) -> None:
        token = job.get("_cancel_token")
        if not isinstance(token, CancellationToken):
            token = CancellationToken()
            job["_cancel_token"] = token
        job_lock = self._ensure_job_lock(job)

        if job.get("cancelled") or token.is_cancelled:
            with job_lock:
                self._mark_job_cancelled(job)
            return

        holder = f"{job['kind']}:{job['song_id']}"
        job_gpu = normalize_gpu_id(job["gpu"] if "gpu" in job else self.default_gpu)

        def _worker() -> None:
            if self._gpu_coordinator.is_busy_for(job_gpu):
                status_before = self._gpu_coordinator.status()
                with job_lock:
                    if not job.get("cancelled"):
                        job["waiting"] = True
                        job["queued"] = max(1, int(status_before.get("queued", 0)) + 1)
                        job["message"] = "等待当前任务完成…"

            acquired = self._gpu_coordinator.acquire(
                holder,
                gpu=job_gpu,
                cancel_check=lambda: bool(job.get("cancelled") or token.is_cancelled),
            )
            if not acquired:
                with job_lock:
                    job["waiting"] = False
                    job["queued"] = 0
                raise _JobCancelled()

            with job_lock:
                if job.get("cancelled") or token.is_cancelled:
                    job["waiting"] = False
                    job["queued"] = 0
                    self._gpu_coordinator.release(gpu=job_gpu, holder=holder)
                    raise _JobCancelled()
                job["waiting"] = False
                job["queued"] = 0
                job["_started"] = True
            try:
                with bind_cancel_token(token):
                    fn(job)
                with job_lock:
                    committed = bool(job.get("_committed"))
                    cancelled_now = (not committed) and bool(job.get("cancelled") or token.is_cancelled)
                if cancelled_now:
                    raise _JobCancelled()
                if job.get("stem_warning"):
                    cur_msg = str(job.get("message") or "")
                    job["message"] = (f"{cur_msg} · {job['stem_warning']}").strip(" ·")
            finally:
                with job_lock:
                    job["_started"] = False
                self._gpu_coordinator.release(gpu=job_gpu, holder=holder)

        try:
            await asyncio.to_thread(_worker)
        except asyncio.CancelledError:
            with job_lock:
                committed = bool(job.get("_committed") or job.get("_committing"))
                if not committed:
                    job["cancelled"] = True
                    if not job.get("_started"):
                        self._mark_job_cancelled(job)
            if not committed:
                token.cancel()
                self._gpu_coordinator.wakeup()
                with job_lock:
                    if not job.get("_committed"):
                        self._mark_job_cancelled(job)
        except (_JobCancelled, ProcessCancelled):
            with job_lock:
                if not job.get("_committed"):
                    self._mark_job_cancelled(job)
        except Exception as exc:
            with job_lock:
                if (not job.get("_committed")) and (job.get("cancelled") or token.is_cancelled):
                    self._mark_job_cancelled(job)
                else:
                    job["status"] = "error"
                    job["error"] = {"code": "task", "message": str(exc) or "内部错误"}
                    job["message"] = str(exc) or "任务失败"
                    job["progress"] = 0
                    traceback.print_exc()

    # ------------------------------------------------------------------
    # 版本切换、回退、删除与歌词字级时间轴微调
    # ------------------------------------------------------------------
    def activate_version(self, song_id: str, run_id: str) -> Dict[str, Any]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        manifest = versions.activate_run(work_dir, run_id)
        # 重新从磁盘水合激活后的状态（含时长，便于回退伸缩版本）
        for key in ("f0Fixed", "melFixed", "sentencesFixed", "issues", "duration"):
            song.pop(key, None)
        self.hydrate(song)
        song["repair_run_id"] = run_id
        self._save_song(song)
        return manifest

    def _reset_song_state(self, song: Dict[str, Any]) -> None:
        song.pop("repair_run_id", None)
        song.pop("sentencesFixed", None)
        song.pop("melFixed", None)
        if song.get("f0Orig"):
            song["f0Fixed"] = {
                "hopSec": song["f0Orig"].get("hopSec", beautify.HOP_SEC),
                "hz": list(song["f0Orig"].get("hz") or []),
            }
        else:
            song.pop("f0Fixed", None)
        for iss in song.get("issues") or []:
            iss["fixed"] = False
        orig_wav = Path(song.get("wav_path") or "")
        if orig_wav.is_file():
            try:
                song["duration"] = float(sf.info(str(orig_wav)).duration)
            except Exception as exc:
                logger.debug("读取原音频时长失败（%s）：%s", orig_wav, exc)
        self._save_song(song)

    def reset_to_original(self, song_id: str) -> None:
        """回退到原始未编辑状态（保留所有历史版本，随时可再次切换回去）。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        versions.deactivate_current(work_dir)
        self._reset_song_state(song)

    def delete_version(self, song_id: str, run_id: str) -> Optional[str]:
        """删除单个历史版本快照；若删的是当前激活版本，则自动回退到前一步或原始状态。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        was_current, fallback_run_id = versions.delete_run(work_dir, run_id)
        exports_dir = work_dir / "exports"
        if exports_dir.is_dir():
            for fp in list(exports_dir.iterdir()):
                if run_id in fp.name and fp.is_file():
                    fp.unlink(missing_ok=True)
        if was_current:
            if fallback_run_id:
                self.activate_version(song_id, fallback_run_id)
                return fallback_run_id
            self._reset_song_state(song)
            return None
        cur = versions.load_current(work_dir)
        return str(cur["run_id"]) if cur and cur.get("run_id") else None

    def clear_history(self, song_id: str) -> int:
        """清空全部历史版本快照与导出缓存，并回到原始未编辑状态。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        removed = versions.clear_all_runs(work_dir)
        exports_dir = work_dir / "exports"
        if exports_dir.is_dir():
            shutil.rmtree(exports_dir, ignore_errors=True)
        self._reset_song_state(song)
        return removed

    def update_word_timings(
        self,
        song_id: str,
        *,
        variant: str,
        updates: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        """微调指定版本（orig 或 fixed）的逐字起止时间并持久化到磁盘与当前版本快照。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")

        v = str(variant or "orig").strip().lower()
        if v not in ("orig", "fixed"):
            raise ValueError(f"不支持的 variant：{variant!r}（仅支持 orig / fixed）")

        use_fixed = v == "fixed" and bool(song.get("sentencesFixed"))
        raw_sents = song.get("sentencesFixed") if use_fixed else (song.get("sentencesOrig") or song.get("sentences"))
        if not raw_sents:
            raise ValueError("歌曲尚未提取歌词时间轴")

        sents: List[Dict[str, Any]] = copy.deepcopy(list(raw_sents))
        by_idx: Dict[int, int] = {}
        for pos, s in enumerate(sents):
            idx_val = s.get("index")
            if idx_val is not None:
                by_idx[int(idx_val)] = pos

        duration = float(song.get("duration") or 0.0)
        touched_positions: set[int] = set()

        for upd in updates:
            s_idx = int(upd["sentence_index"])
            w_idx = int(upd["word_index"])
            pos = by_idx.get(s_idx, s_idx)
            if not (0 <= pos < len(sents)):
                raise ValueError(f"句子下标越界：{s_idx}")
            words = sents[pos].get("words") or []
            if not (0 <= w_idx < len(words)):
                raise ValueError(f"字下标越界：sentence={s_idx}, word={w_idx}")

            ns = float(upd["start"])
            ne = float(upd["end"])
            if ns < 0:
                raise ValueError("字起点不能为负")
            if duration > 0:
                ns = min(ns, max(0.0, duration - 0.02))
                ne = min(ne, duration)
            if ne < ns + 0.02 - 1e-6:
                raise ValueError(f"字时长至少 0.02s：{ns:.3f}–{ne:.3f}s")

            words[w_idx]["start"] = round(ns, 4)
            words[w_idx]["end"] = round(ne, 4)
            touched_positions.add(pos)

        for pos in touched_positions:
            words = sents[pos].get("words") or []
            valid = [w for w in words if float(w.get("end", 0.0)) > float(w.get("start", 0.0))]
            if valid:
                sents[pos]["start"] = round(min(float(w["start"]) for w in valid), 4)
                sents[pos]["end"] = round(max(float(w["end"]) for w in valid), 4)

        if use_fixed:
            song["sentencesFixed"] = sents
            work = Path(song["work_dir"])
            try:
                cur = versions.load_current(work)
            except (OSError, json.JSONDecodeError):
                cur = None
            if cur and cur.get("run_id"):
                try:
                    ed_path = versions.artifact_path(work, str(cur["run_id"]), "result/editor.json")
                    ed = json.loads(ed_path.read_text(encoding="utf-8"))
                    ed["sentencesFixed"] = sents
                    tmp = ed_path.with_name(f".{ed_path.name}.{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(ed, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, ed_path)
                except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
                    logger.debug("同步版本 editor.json 失败：%s", exc)
        else:
            song["sentencesOrig"] = sents
            song["sentences"] = copy.deepcopy(sents)

        self._save_song(song)
        return sents
