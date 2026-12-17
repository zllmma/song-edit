"""不可变版本历史存储（兼容 VocalStudio repair-runs 接口协议）。

每次修复（beautify fix/unfix）、改词（lyric）、改旋律（melody）或混音（mix）
都会在 ``work_dir/repairs/runs/<run_id>/`` 下原子落盘一份完整版本快照，并同步
更新 ``work_dir/repairs/current.json`` 与工作目录当前生效文件。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

SCHEMA_VERSION = 1
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(_jsonable(payload), fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _safe_run_id(run_id: str) -> str:
    val = str(run_id or "")
    if not _SAFE_NAME.fullmatch(val):
        raise FileNotFoundError(f"invalid run_id: {run_id!r}")
    return val


def _selection_hash(operation: str, issue_ids: Iterable[str], extra: Any = None) -> str:
    payload = {
        "operation": operation,
        "issue_ids": sorted({str(x) for x in issue_ids if str(x)}),
        "extra": _jsonable(extra),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def artifact_path(work_dir: Path, run_id: str, relative: str) -> Path:
    """安全解析版本目录内的产物路径，拒绝路径穿越。"""
    rid = _safe_run_id(run_id)
    run_dir = (Path(work_dir) / "repairs" / "runs" / rid).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"repair run not found: {rid}")
    rel = str(relative or "").strip().lstrip("/")
    if not rel or ".." in Path(rel).parts:
        raise FileNotFoundError(f"invalid artifact path: {relative!r}")
    target = (run_dir / rel).resolve()
    if not target.is_relative_to(run_dir) or not target.is_file():
        raise FileNotFoundError(f"artifact not found: {relative!r}")
    return target


def load_manifest(work_dir: Path, run_id: str) -> Dict[str, Any]:
    path = artifact_path(work_dir, run_id, "manifest.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"corrupted manifest: {path}")
    return data


def load_current(work_dir: Path) -> Optional[Dict[str, Any]]:
    cur_path = Path(work_dir) / "repairs" / "current.json"
    if not cur_path.is_file():
        return None
    data = json.loads(cur_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def list_runs(work_dir: Path) -> List[Dict[str, Any]]:
    runs_dir = Path(work_dir) / "repairs" / "runs"
    if not runs_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for entry in runs_dir.iterdir():
        manifest_path = entry / "manifest.json"
        if not entry.is_dir() or not manifest_path.is_file():
            continue
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(m, dict) or not m.get("run_id"):
            continue
        sel = m.get("selection") or {}
        out.append({
            "run_id": str(m["run_id"]),
            "status": str(m.get("status") or "success"),
            "started_at": str(m.get("started_at") or ""),
            "finished_at": m.get("finished_at"),
            "duration_ms": m.get("duration_ms"),
            "selection_hash": str(m.get("selection_hash") or ""),
            "issue_ids": list(sel.get("issue_ids") or []),
            "type_counts": dict(sel.get("type_counts") or {}),
            "operation": str(m.get("operation") or "fix"),
            "summary": str(m.get("summary") or ""),
            "regions": list((m.get("timeline") or {}).get("regions") or []),
        })
    out.sort(key=lambda r: (r["started_at"], r["run_id"]))
    return out


def publish_version(
    work_dir: Path,
    song_id: str,
    job_id: str,
    *,
    operation: str,
    summary: str,
    audio_wav: Optional[Path] = None,
    vocals_wav: Optional[Path] = None,
    accompaniment_wav: Optional[Path] = None,
    fixed_stems_dir: Optional[Path] = None,
    f0_npy: Optional[Path] = None,
    mel_u8: Optional[Dict[str, Any]] = None,
    editor_payload: Optional[Dict[str, Any]] = None,
    issue_ids: Sequence[str] = (),
    type_counts: Optional[Mapping[str, int]] = None,
    regions: Sequence[Sequence[float]] = (),
    duration_ms: Optional[int] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """原子发布一个新版本并激活为当前版本。"""
    work_dir = Path(work_dir).resolve()
    sel_ids = sorted({str(x) for x in issue_ids if str(x)})
    sel_hash = _selection_hash(operation, sel_ids, extra_meta)
    run_id = f"{sel_hash[:12]}-{uuid.uuid4().hex[:12]}"

    repairs_dir = work_dir / "repairs"
    tmp_dir = repairs_dir / ".tmp" / run_id
    run_dir = repairs_dir / "runs" / run_id
    res_dir = tmp_dir / "result"
    res_dir.mkdir(parents=True, exist_ok=False)

    now = _now_iso()
    artifacts_map: Dict[str, str] = {}
    artifacts_list: List[Dict[str, Any]] = []

    def _record_file(key: str, src: Path, rel_name: str, kind: str) -> None:
        dst = res_dir / rel_name
        shutil.copy2(src, dst)
        rel = f"result/{rel_name}"
        artifacts_map[key] = rel
        artifacts_list.append({
            "path": rel,
            "kind": kind,
            "size_bytes": dst.stat().st_size,
        })

    try:
        src_vocals = Path(vocals_wav) if (vocals_wav is not None and Path(vocals_wav).is_file()) else None
        src_audio = Path(audio_wav) if (audio_wav is not None and Path(audio_wav).is_file()) else None
        if src_vocals is None and src_audio is None:
            raise FileNotFoundError("publish_version requires vocals_wav or audio_wav")

        # 始终保存一份人声干声（供连续编辑与前端实时双轨混音）
        _record_file("vocals", src_vocals or src_audio, "vocals.wav", "audio")
        # 仅当显式传入独立的混音成品文件时才另存 audio.wav，避免双份拷贝占空间
        if src_audio is not None and (src_vocals is None or src_audio.resolve() != src_vocals.resolve()):
            _record_file("audio", src_audio, "audio.wav", "audio")

        if accompaniment_wav is not None and Path(accompaniment_wav).is_file():
            _record_file("accompaniment", Path(accompaniment_wav), "accompaniment.wav", "audio")

        if fixed_stems_dir is not None and Path(fixed_stems_dir).is_dir():
            fs_entries = [p for p in sorted(Path(fixed_stems_dir).iterdir()) if p.is_file()]
            if fs_entries:
                fs_dst = res_dir / "fixed_stems"
                fs_dst.mkdir(parents=True, exist_ok=True)
                for fp in fs_entries:
                    shutil.copy2(fp, fs_dst / fp.name)
                artifacts_map["fixed_stems"] = "result/fixed_stems"

        if f0_npy is not None and Path(f0_npy).is_file():
            _record_file("f0", Path(f0_npy), "f0.npy", "f0")

        if mel_u8 is not None:
            mel_dst = res_dir / "mel_u8.json"
            _atomic_json(mel_dst, mel_u8)
            artifacts_map["mel_u8"] = "result/mel_u8.json"
            artifacts_list.append({
                "path": "result/mel_u8.json",
                "kind": "mel",
                "size_bytes": mel_dst.stat().st_size,
            })

        if editor_payload is not None:
            ed_dst = res_dir / "editor.json"
            _atomic_json(ed_dst, editor_payload)
            artifacts_map["editor"] = "result/editor.json"
            artifacts_list.append({
                "path": "result/editor.json",
                "kind": "editor",
                "size_bytes": ed_dst.stat().st_size,
            })

        manifest: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "song_id": str(song_id),
            "job_id": str(job_id),
            "status": "success",
            "started_at": now,
            "finished_at": now,
            "duration_ms": duration_ms if duration_ms is not None else 0,
            "operation": str(operation),
            "summary": str(summary),
            "selection_hash": sel_hash,
            "selection": {
                "mode": str(operation),
                "issue_ids": sel_ids,
                "type_counts": dict(type_counts or {}),
            },
            "timeline": {
                "warps": [],
                "regions": [[float(a), float(b)] for a, b in regions],
            },
            "stages": [
                {
                    "name": str(operation),
                    "status": "success",
                    "changed": True,
                    "regions": [[float(a), float(b)] for a, b in regions],
                    "artifacts": [a["path"] for a in artifacts_list],
                    "reason": None,
                }
            ],
            "result": {"artifacts": artifacts_map},
            "artifacts": artifacts_list,
            "extra": _jsonable(extra_meta or {}),
        }
        _atomic_json(tmp_dir / "manifest.json", manifest)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_dir, run_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return activate_run(work_dir, run_id)


def activate_run(work_dir: Path, run_id: str) -> Dict[str, Any]:
    """把指定历史版本激活为当前版本，并同步工作目录的当前产物文件。"""
    work_dir = Path(work_dir).resolve()
    manifest = load_manifest(work_dir, run_id)
    arts = (manifest.get("result") or {}).get("artifacts") or {}

    if arts.get("audio"):
        _atomic_copy(artifact_path(work_dir, run_id, arts["audio"]), work_dir / "audio_fixed.wav")
    else:
        (work_dir / "audio_fixed.wav").unlink(missing_ok=True)
    if arts.get("vocals"):
        _atomic_copy(artifact_path(work_dir, run_id, arts["vocals"]), work_dir / "vocals_fixed.wav")
    if arts.get("accompaniment"):
        _atomic_copy(artifact_path(work_dir, run_id, arts["accompaniment"]), work_dir / "accompaniment_fixed.wav")
    else:
        (work_dir / "accompaniment_fixed.wav").unlink(missing_ok=True)
    fs_live = work_dir / "fixed_stems"
    if fs_live.is_dir():
        shutil.rmtree(fs_live, ignore_errors=True)
    if arts.get("fixed_stems"):
        rid = _safe_run_id(run_id)
        fs_src = (work_dir / "repairs" / "runs" / rid / str(arts["fixed_stems"])).resolve()
        run_root = (work_dir / "repairs" / "runs" / rid).resolve()
        if fs_src.is_relative_to(run_root) and fs_src.is_dir():
            shutil.copytree(fs_src, fs_live)
    elif arts.get("accompaniment"):
        # 旧版本补算的分轨独立缓存，原始结果和 manifest 保持不变。
        cache = work_dir / "repairs" / "runs" / _safe_run_id(run_id) / "derived_stems"
        if (cache / "separation.json").is_file():
            shutil.copytree(cache, fs_live)
    if arts.get("f0"):
        _atomic_copy(artifact_path(work_dir, run_id, arts["f0"]), work_dir / "f0_fixed.npy")
    if arts.get("mel_u8"):
        _atomic_copy(artifact_path(work_dir, run_id, arts["mel_u8"]), work_dir / "mel_fixed_u8.json")
    else:
        (work_dir / "mel_fixed_u8.json").unlink(missing_ok=True)
    if arts.get("editor"):
        _atomic_copy(artifact_path(work_dir, run_id, arts["editor"]), work_dir / "editor.json")

    sel = manifest.get("selection") or {}
    current = {
        "run_id": str(manifest["run_id"]),
        "selection_hash": str(manifest.get("selection_hash") or ""),
        "issue_ids": list(sel.get("issue_ids") or []),
        "operation": str(manifest.get("operation") or "fix"),
        "summary": str(manifest.get("summary") or ""),
        "regions": list((manifest.get("timeline") or {}).get("regions") or []),
    }
    _atomic_json(work_dir / "repairs" / "current.json", current)
    return manifest


def deactivate_current(work_dir: Path) -> None:
    """回退到未编辑的原始状态（保留所有历史版本快照，仅清除当前激活产物）。"""
    work_dir = Path(work_dir).resolve()
    (work_dir / "repairs" / "current.json").unlink(missing_ok=True)
    for name in (
        "audio_fixed.wav",
        "vocals_fixed.wav",
        "accompaniment_fixed.wav",
        "f0_fixed.npy",
        "mel_fixed_u8.json",
    ):
        (work_dir / name).unlink(missing_ok=True)
    fs_live = work_dir / "fixed_stems"
    if fs_live.is_dir():
        shutil.rmtree(fs_live, ignore_errors=True)


def delete_run(work_dir: Path, run_id: str) -> tuple[bool, Optional[str]]:
    """删除单个历史版本快照。返回 (是否删掉了当前激活版本, 回退目标 run_id 或 None)。"""
    work_dir = Path(work_dir).resolve()
    rid = _safe_run_id(run_id)
    run_dir = (work_dir / "repairs" / "runs" / rid).resolve()
    runs_root = (work_dir / "repairs" / "runs").resolve()
    if not run_dir.is_relative_to(runs_root) or not run_dir.is_dir():
        raise FileNotFoundError(f"repair run not found: {rid}")

    runs_before = list_runs(work_dir)
    cur = load_current(work_dir)
    was_current = bool(cur and str(cur.get("run_id") or "") == rid)
    fallback_run_id: Optional[str] = None
    if was_current:
        ids = [str(r["run_id"]) for r in runs_before]
        if rid in ids:
            idx = ids.index(rid)
            if idx > 0:
                fallback_run_id = ids[idx - 1]
        elif ids:
            fallback_run_id = ids[-1]

    shutil.rmtree(run_dir)
    if was_current and fallback_run_id is None:
        deactivate_current(work_dir)
    return was_current, fallback_run_id


def clear_all_runs(work_dir: Path) -> int:
    """清除所有历史版本快照并恢复未编辑的原始文件状态，返回移除的版本数。"""
    work_dir = Path(work_dir).resolve()
    deactivate_current(work_dir)
    repairs_dir = work_dir / "repairs"
    runs_dir = repairs_dir / "runs"
    removed = 0
    if runs_dir.is_dir():
        for entry in list(runs_dir.iterdir()):
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
            else:
                entry.unlink(missing_ok=True)
    tmp_dir = repairs_dir / ".tmp"
    if tmp_dir.is_dir():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return removed
