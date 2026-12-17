"""Studio 媒体路径、分轨与 MIDI 管理、乐理画像、混音导出与版本发布 Mixin。"""
from __future__ import annotations

from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

import numpy as np
import soundfile as sf

from .. import (
    arrange as arrange_mod,
    audio as audio_mod,
    beautify,
    midi_synth,
    stem_midi as stem_midi_mod,
    structure,
)
from ..agent import profile as profile_mod
from ..runtime import ProcessCancelled
from . import versions
from .studio_helpers import _JobCancelled

logger = logging.getLogger(__name__)


class StudioMediaMixin:
    """分轨/MIDI 元数据、音频路径解析、乐理画像、混音导出与版本落盘。"""

    def _current_f0_path(self, work_dir: Path) -> Optional[Path]:
        cand = work_dir / "f0_fixed.npy"
        if cand.is_file():
            return cand
        orig = work_dir / "f0_orig.npy"
        return orig if orig.is_file() else None

    def stem_file(self, song_id: str, stem_id: str, *, variant: str = "orig") -> Optional[Path]:
        song = self.get_song(song_id)
        if song is None:
            return None
        v = str(variant or "orig").strip().lower()
        sid = str(stem_id or "").strip()
        if not sid or "/" in sid or "\\" in sid or ".." in sid:
            return None
        work = Path(song["work_dir"])
        if v == "fixed":
            low = sid.lower()
            if low in ("vocals", "vocal"):
                p = self.active_vocals_path(song)
                return p if p.is_file() else None
            if low == "accompaniment":
                return self.accompaniment_path(song)
            fixed_cand = work / "fixed_stems" / f"{sid}.wav"
            if fixed_cand.is_file():
                return fixed_cand
            if (fixed_cand.parent / "separation.json").is_file():
                return None  # 新伴奏是完整替换，不能从原曲补入旧轨。
        for item in song.get("stems") or []:
            if item.get("id") == sid and item.get("path"):
                p = Path(item["path"])
                if p.is_file():
                    return p
        return None

    def _midi_source(self, song_id: str, stem_id: str, variant: str) -> Optional[Tuple[Path, Path]]:
        """从同一版本选取音频和转录缓存，保留手工 MIDI 覆盖。"""
        if stem_id.lower() in ("vocals", "vocal"):
            return None
        wav = self.stem_file(song_id, stem_id, variant=variant)
        if wav is None:
            return None
        if variant.strip().lower() == "fixed":
            work = Path(self.songs[song_id]["work_dir"])
            fixed = work / "fixed_stems"
            if (wav.parent == fixed or wav == work / "accompaniment_fixed.wav"
                    or stem_midi_mod.midi_json_path(fixed, stem_id).is_file()):
                return wav, fixed
        return wav, wav.parent

    def get_stem_midi(self, song_id: str, stem_id: str, *, variant: str = "orig") -> Optional[Dict[str, Any]]:
        source = self._midi_source(song_id, stem_id, variant)
        if source is None:
            return None
        wav, directory = source
        data = stem_midi_mod.load_stem_midi(directory, stem_id)
        if data is None:
            try:
                self.ops.transcribe_stems_midi({stem_id: wav}, directory, self.default_gpu)
            except (ProcessCancelled, _JobCancelled):
                raise
            except Exception as exc:
                print(f"[studio] on-demand stem midi failed for {stem_id}: {exc}", flush=True)
                return None
            data = stem_midi_mod.load_stem_midi(directory, stem_id)
        if data is not None:
            data["midi_path"] = str(stem_midi_mod.midi_file_path(directory, stem_id))
        return data

    def stem_midi_download_path(self, song_id: str, stem_id: str, *, variant: str = "orig") -> Optional[Path]:
        source = self._midi_source(song_id, stem_id, variant)
        if source is None:
            return None
        mid = stem_midi_mod.midi_file_path(source[1], stem_id)
        if not mid.is_file():
            self.get_stem_midi(song_id, stem_id, variant=variant)
        return mid if mid.is_file() else None

    def active_vocals_path(self, song: Dict[str, Any]) -> Path:
        work = Path(song["work_dir"])
        fixed_vocals = work / "vocals_fixed.wav"
        if fixed_vocals.is_file():
            return fixed_vocals
        return self.orig_vocals_path(song)

    def orig_vocals_path(self, song: Dict[str, Any]) -> Path:
        vp = song.get("vocals_path")
        if vp and Path(vp).is_file():
            return Path(vp)
        work = Path(song["work_dir"])
        if (work / "audio.wav").is_file():
            return work / "audio.wav"
        return Path(song["wav_path"])

    def orig_accompaniment_path(self, song: Dict[str, Any]) -> Optional[Path]:
        ap = song.get("accompaniment_path")
        if ap and Path(ap).is_file():
            return Path(ap)
        return None

    def accompaniment_path(self, song: Dict[str, Any]) -> Optional[Path]:
        work = Path(song["work_dir"]) if song.get("work_dir") else None
        if work is not None:
            fixed_acc = work / "accompaniment_fixed.wav"
            if fixed_acc.is_file():
                return fixed_acc
        return self.orig_accompaniment_path(song)

    def get_mix_params(self, song: Dict[str, Any]) -> Dict[str, float]:
        mp = song.get("mix_params") or {}
        return {
            "vocal_gain": float(mp.get("vocal_gain", 0.0)),
            "accomp_gain": float(mp.get("accomp_gain", 0.0)),
        }

    def set_mix_params(self, song_id: str, vocal_gain: float, accomp_gain: float) -> Dict[str, float]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        params = {
            "vocal_gain": round(float(max(-24.0, min(24.0, vocal_gain))), 2),
            "accomp_gain": round(float(max(-24.0, min(24.0, accomp_gain))), 2),
        }
        song["mix_params"] = params
        self._save_song(song)
        return params

    def resolve_version_stems(
        self,
        song: Dict[str, Any],
        run_id: Optional[str] = None,
    ) -> Tuple[Path, Optional[Path]]:
        """解析指定版本（或当前版本）对应的人声干声与同步伴奏路径。"""
        work = Path(song["work_dir"])
        if run_id:
            try:
                voc = versions.artifact_path(work, run_id, "result/vocals.wav")
            except FileNotFoundError:
                voc = versions.artifact_path(work, run_id, "result/audio.wav")
            try:
                acc: Optional[Path] = versions.artifact_path(work, run_id, "result/accompaniment.wav")
            except FileNotFoundError:
                acc = self.orig_accompaniment_path(song)
            return voc, acc
        return self.active_vocals_path(song), self.accompaniment_path(song)

    def export_mix(
        self,
        song_id: str,
        *,
        run_id: Optional[str] = None,
        vocal_gain: Optional[float] = None,
        accomp_gain: Optional[float] = None,
    ) -> Path:
        """按需导出高质量成品 WAV（统一 stems 模式，带防削波与结果缓存）。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        work = Path(song["work_dir"])
        mp = self.get_mix_params(song)
        vg = round(float(mp["vocal_gain"] if vocal_gain is None else vocal_gain), 2)
        ag = round(float(mp["accomp_gain"] if accomp_gain is None else accomp_gain), 2)

        voc_path, acc_path = self.resolve_version_stems(song, run_id=run_id)
        if not voc_path.is_file():
            raise FileNotFoundError("vocals audio missing")

        # 无伴奏（纯人声上传）：0 dB 直接返回干声，非 0 dB 应用增益写出
        if acc_path is None or not acc_path.is_file():
            if abs(vg) < 1e-3:
                return voc_path
            exports_dir = work / "exports"
            exports_dir.mkdir(parents=True, exist_ok=True)
            v_st = voc_path.stat()
            key = f"{run_id or 'cur'}_{v_st.st_mtime_ns}_{v_st.st_size}_v{vg:+.2f}"
            out_wav = exports_dir / f"export_{uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:12]}.wav"
            if not out_wav.is_file():
                clip = audio_mod.load(voc_path)
                scaled = audio_mod.AudioClip(
                    samples=clip.samples * (10.0 ** (vg / 20.0)),
                    sr=clip.sr,
                )
                scaled, _ = audio_mod.prevent_clipping(scaled)
                audio_mod.save(out_wav, scaled)
            return out_wav

        exports_dir = work / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        v_st = voc_path.stat()
        a_st = acc_path.stat()
        cache_key = (
            f"{run_id or 'cur'}_{v_st.st_mtime_ns}_{v_st.st_size}_"
            f"{a_st.st_mtime_ns}_{a_st.st_size}_v{vg:+.2f}_a{ag:+.2f}"
        )
        out_wav = exports_dir / f"export_{uuid.uuid5(uuid.NAMESPACE_URL, cache_key).hex[:12]}.wav"
        if out_wav.is_file() and out_wav.stat().st_size > 0:
            return out_wav

        tmp_wav = out_wav.with_name(f".{out_wav.name}.{uuid.uuid4().hex[:6]}.tmp.wav")
        try:
            self.ops.mix_stems(
                self.orig_vocals_path(song),
                voc_path,
                acc_path,
                tmp_wav,
                mode="stems",
                vocal_gain=vg,
                accomp_gain=ag,
                original_mix=Path(song["wav_path"]),
            )
            os.replace(tmp_wav, out_wav)
        finally:
            tmp_wav.unlink(missing_ok=True)
        return out_wav

    def _build_stems_meta(self, song_id: str, stems_map: Dict[str, Path]) -> List[Dict[str, Any]]:
        labels = {
            "vocals": "人声",
            "drums": "鼓组",
            "bass": "贝斯",
            "guitar": "吉他",
            "piano": "钢琴",
            "other": "其他乐器",
            "accompaniment": "伴奏",
        }
        order = ["vocals", "drums", "bass", "guitar", "piano", "other", "accompaniment"]
        ordered_keys = [k for k in order if k in stems_map] + [k for k in stems_map if k not in order]
        out: List[Dict[str, Any]] = []
        for kind in ordered_keys:
            path = stems_map[kind]
            if not path.is_file():
                continue
            is_vocal = kind.lower() in ("vocals", "vocal")
            has_midi = (not is_vocal) and stem_midi_mod.midi_json_path(path.parent, kind).is_file()
            row: Dict[str, Any] = {
                "id": kind,
                "kind": kind,
                "label": labels.get(kind, kind),
                "path": str(path),
                "audio_url": f"/api/songs/{song_id}/stems/{kind}",
                "has_midi": has_midi,
            }
            if not is_vocal:
                row["midi_url"] = f"/api/songs/{song_id}/stems/{kind}/midi"
            out.append(row)
        return out

    def get_music_profile(
        self,
        song: Dict[str, Any],
        *,
        rebuild: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """获取或构建歌曲乐理画像（调性、BPM、音域、和弦进行），缓存于 work_dir/music_profile.json。"""
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        prof_path = work / "music_profile.json"
        if not rebuild:
            cached = song.get("musicProfile")
            if isinstance(cached, dict) and cached:
                return cached
            if prof_path.is_file():
                try:
                    loaded = json.loads(prof_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and loaded:
                        song["musicProfile"] = loaded
                        return loaded
                except (OSError, json.JSONDecodeError):
                    pass

        f0_orig = song.get("f0Orig") or {}
        f0_hz: List[float] = list(f0_orig.get("hz") or [])
        hop_sec = float(f0_orig.get("hopSec") or beautify.HOP_SEC)
        if not f0_hz and (work / "f0_orig.npy").is_file():
            try:
                f0_hz = np.load(work / "f0_orig.npy", allow_pickle=False).astype(float).tolist()
            except (OSError, ValueError):
                f0_hz = []

        stem_midis: Dict[str, Dict[str, Any]] = {}
        stems_dir = work / "stems"
        if stems_dir.is_dir():
            for jp in sorted(stems_dir.glob("*.midi.json")):
                stem_id = jp.name[: -len(".midi.json")]
                if stem_id.lower() in ("vocals", "vocal"):
                    continue
                data = stem_midi_mod.load_stem_midi(stems_dir, stem_id)
                if data:
                    stem_midis[stem_id] = data

        if not f0_hz and not stem_midis:
            return None

        duration_s = float(song.get("duration") or 0.0)
        if duration_s <= 0.0 and f0_hz:
            duration_s = len(f0_hz) * hop_sec

        prof = profile_mod.build_music_profile(
            f0_hz=f0_hz,
            hop_sec=hop_sec,
            bpm=song.get("bpm"),
            time_signature=song.get("time_signature") or "4/4",
            duration_s=duration_s,
            stem_midis=stem_midis,
            has_accompaniment=self.accompaniment_path(song) is not None,
        )
        song["musicProfile"] = prof
        if work.is_dir():
            try:
                tmp = prof_path.with_name(f".{prof_path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(prof, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, prof_path)
            except OSError:
                pass
        return prof

    def song_summary_payload(self, song: Dict[str, Any]) -> Dict[str, Any]:
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        stems_public = []
        for s in (song.get("stems") or []):
            sid = s.get("id")
            if not sid:
                continue
            kind = str(s.get("kind") or sid)
            is_vocal = kind.lower() in ("vocals", "vocal")
            p_raw = s.get("path")
            has_midi = bool(s.get("has_midi"))
            if not is_vocal and p_raw:
                has_midi = has_midi or stem_midi_mod.midi_json_path(Path(p_raw).parent, str(sid)).is_file()
            item: Dict[str, Any] = {
                "id": sid,
                "kind": kind,
                "label": s.get("label"),
                "audio_url": s.get("audio_url") or f"/api/songs/{song['id']}/stems/{sid}",
                "has_midi": has_midi,
            }
            if not is_vocal:
                item["midi_url"] = s.get("midi_url") or f"/api/songs/{song['id']}/stems/{sid}/midi"
            stems_public.append(item)

        has_fixed_audio = (work / "vocals_fixed.wav").is_file() or (work / "audio_fixed.wav").is_file()
        acc_ver = (
            str((work / "accompaniment_fixed.wav").stat().st_mtime_ns)
            if (work / "accompaniment_fixed.wav").is_file()
            else "orig"
        )
        voc_ver = (
            str((work / "vocals_fixed.wav").stat().st_mtime_ns)
            if (work / "vocals_fixed.wav").is_file()
            else "orig"
        )
        fixed_stems_dir = work / "fixed_stems"
        stems_fixed_public: List[Dict[str, Any]] = []
        if has_fixed_audio:
            # MIDI 叠加只覆盖部分轨。重新分离的伴奏则只列出本次实际产出的乐器。
            separated = (fixed_stems_dir / "separation.json").is_file()
            fixed_files = {p.stem: p for p in fixed_stems_dir.glob("*.wav")}
            rows = {
                str(item["id"]): item for item in stems_public
                if not separated or item["kind"].lower() in ("vocals", "vocal", "accompaniment")
            }
            if acc_ver != "orig":
                rows.setdefault("accompaniment", {"id": "accompaniment", "kind": "accompaniment", "label": "伴奏"})
            for item in self._build_stems_meta(song["id"], fixed_files):
                sid = item["id"]
                if sid in ("vocals", "vocal", "accompaniment"):
                    continue
                if item["label"] == sid:
                    item["label"] = (midi_synth.INSTRUMENTS.get(sid) or {}).get("label") or sid
                rows.setdefault(sid, item)

            for sid, item in rows.items():
                kind = str(item["kind"])
                is_vocal = kind.lower() in ("vocals", "vocal")
                if is_vocal:
                    ver_tag = voc_ver
                elif kind.lower() == "accompaniment":
                    ver_tag = acc_ver
                elif sid in fixed_files:
                    ver_tag = str(fixed_files[sid].stat().st_mtime_ns)
                else:
                    ver_tag = "orig"
                url = f"/api/songs/{song['id']}/stems/{sid}"
                row = {
                    "id": sid, "kind": kind, "label": item.get("label"),
                    "audio_url": f"{url}?variant=fixed&v={ver_tag}",
                    "has_midi": False,
                    "updated": not is_vocal and ver_tag != "orig",
                }
                if not is_vocal:
                    row["has_midi"] = stem_midi_mod.midi_json_path(fixed_stems_dir, sid).is_file() or (
                        ver_tag == "orig" and bool(item.get("has_midi"))
                    )
                    row["midi_url"] = f"{url}/midi?variant=fixed&v={ver_tag}"
                stems_fixed_public.append(row)
            stems_fixed_public.sort(key=lambda row: row["kind"] == "accompaniment")

        track = structure.read(Path(song["work_dir"])) if song.get("work_dir") else None
        return {
            "id": song["id"],
            "name": song.get("name"),
            "duration": song.get("duration"),
            "analyzed": bool(song.get("analyzed")),
            "has_audio": bool(song.get("wav_path")),
            "bpm": song.get("bpm"),
            "time_signature": song.get("time_signature") or "4/4",
            "pipeline": song.get("pipeline") or "audio",
            "sections": structure.sections(track) if track else song.get("sections") or [],
            "stems": stems_public,
            "stems_fixed": stems_fixed_public,
            "has_fixed_audio": has_fixed_audio,
            "accomp_version": acc_ver,
            "mix_params": self.get_mix_params(song),
            "musicProfile": (
                {
                    "key": prof.get("key"),
                    "bpm": prof.get("bpm"),
                    "time_signature": prof.get("time_signature"),
                    "vocal_range": prof.get("vocal_range"),
                    "chord_count": len(prof.get("chords") or []),
                }
                if (prof := self.get_music_profile(song))
                else None
            ),
        }

    def save_stem_midi(
        self,
        song_id: str,
        stem_id: str,
        notes: Sequence[Mapping[str, Any]],
        *,
        instrument: Optional[str] = None,
        variant: str = "orig",
    ) -> Dict[str, Any]:
        """校验并原子写入编辑后的分轨 `.midi.json` 与 `.mid` 文件。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        sid = str(stem_id or "").strip()
        if not sid or "/" in sid or "\\" in sid:
            raise ValueError(f"非法分轨 ID：{stem_id!r}")
        if sid.lower() in ("vocals", "vocal"):
            raise ValueError("人声轨不支持伴奏 MIDI 写入")

        work_dir = Path(song.get("work_dir") or (self.data_dir / song_id))
        v = str(variant or "orig").strip().lower()
        stems_dir = (work_dir / "fixed_stems") if v == "fixed" else (work_dir / "stems")
        kind = sid
        for s in song.get("stems") or []:
            if s.get("id") == sid:
                kind = str(s.get("kind") or sid)
                if v != "fixed" and s.get("path"):
                    stems_dir = Path(str(s["path"])).parent
                break
        stems_dir.mkdir(parents=True, exist_ok=True)

        norm_notes: List[Dict[str, Any]] = []
        for idx, row in enumerate(notes):
            ns = round(float(row["start"]), 4)
            ne = round(float(row["end"]), 4)
            if ns < 0 or ne <= ns + 1e-4:
                raise ValueError(f"第 {idx + 1} 个音符时间无效：{ns}–{ne}")
            pitch = int(round(float(row["midi"])))
            if pitch < 0 or pitch > 127:
                raise ValueError(f"第 {idx + 1} 个音符音高超出 0..127：{pitch}")
            vel = max(1, min(127, int(round(float(row.get("velocity", 84))))))
            norm_notes.append({"start": ns, "end": ne, "midi": pitch, "velocity": vel})
        norm_notes.sort(key=lambda x: (x["start"], x["midi"]))

        inst = midi_synth.resolve_instrument(instrument or kind)
        inst_meta = midi_synth.INSTRUMENTS[inst]
        is_drum = bool(inst_meta["is_drum"])
        bpm = float(song.get("bpm") or 120.0)
        mid_path = stem_midi_mod.midi_file_path(stems_dir, sid)
        midi_synth.write_midi_file(
            norm_notes,
            mid_path,
            bpm=bpm,
            program=int(inst_meta["program"]),
            is_drum=is_drum,
        )
        mids = [n["midi"] for n in norm_notes]
        payload: Dict[str, Any] = {
            "stem_id": sid,
            "kind": kind,
            "is_drum": is_drum,
            "engine": "manual_edit",
            "notes": norm_notes,
            "midi_range": [min(mids), max(mids)] if mids else [60, 72],
            "note_count": len(norm_notes),
            "midi_path": str(mid_path),
        }
        jp = stem_midi_mod.midi_json_path(stems_dir, sid)
        tmp = jp.with_name(f".{jp.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, jp)
        return payload

    def _split_backing(self, job: Dict[str, Any], backing: Path, output: Path) -> None:
        """只从最终伴奏提取乐器和总轨 MIDI，永不覆盖用户的人声或原始分轨。"""
        job.update(progress=87, message="正在分离新伴奏的鼓组、贝斯、吉他、钢琴和其他乐器…")
        gpu = arrange_mod.pick_best_gpu(self.default_gpu)
        instruments: Dict[str, Path] = {}
        try:
            result = self.ops.separate_instruments(backing, output, gpu=gpu)
            ref = sf.info(backing)
            for sid in ("drums", "bass", "guitar", "piano", "other"):
                path = output / f"{sid}.wav"
                if sid in result and path.is_file():
                    info = sf.info(path)
                    if info.frames == ref.frames and info.samplerate == ref.samplerate:
                        instruments[sid] = path
        except (ProcessCancelled, _JobCancelled):
            raise
        except Exception as exc:
            print(f"[studio] 伴奏分轨失败：{exc}", flush=True)
        # 即使分离失败也保留伴奏总轨，禁止用原始音频冒充新分轨。
        for path in output.glob("*.wav"):
            if path.stem not in instruments:
                path.unlink()
        (output / "separation.json").write_text(
            json.dumps({"instruments": list(instruments)}), encoding="utf-8",
        )
        if job.get("cancelled"):
            raise _JobCancelled()
        job.update(progress=94, message="正在转录新伴奏及乐器分轨 MIDI…")
        try:
            self.ops.transcribe_stems_midi({**instruments, "accompaniment": backing}, output, gpu)
        except (ProcessCancelled, _JobCancelled):
            raise
        except Exception as exc:
            print(f"[studio] 新伴奏 MIDI 转录失败：{exc}", flush=True)
        if len(instruments) < 5:
            job["stem_warning"] = "部分乐器分轨未能生成，已保留伴奏总轨"
        if job.get("cancelled"):
            raise _JobCancelled()
        job.update(progress=98, message="保存伴奏和乐器分轨…")

    def _finalize_version(
        self,
        song: Dict[str, Any],
        job: Dict[str, Any],
        *,
        operation: str,
        summary: str,
        edited_vocals: Path,
        accompaniment_wav: Optional[Path] = None,
        fixed_stems_dir: Optional[Path] = None,
        f0_fixed_path: Optional[Path] = None,
        sentences_fixed: Optional[List[Dict[str, Any]]] = None,
        regions: Sequence[Sequence[float]] = (),
        issue_ids: Sequence[str] = (),
        type_counts: Optional[Dict[str, int]] = None,
        audio_override: Optional[Path] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
        pending_issues: Optional[List[Dict[str, Any]]] = None,
        pending_duration: Optional[float] = None,
        on_commit: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        self._check_not_cancelled(job)
        work_dir = Path(song["work_dir"])
        t0 = time.perf_counter()

        # 解耦编辑与混音：编辑阶段只保存人声干声（及同步伴奏），
        # 前端通过 Web Audio 实时双轨混听，点击「导出」时再按需一次性高质量混音。
        snapshot_accomp: Optional[Path] = None
        if accompaniment_wav is not None and accompaniment_wav.is_file():
            snapshot_accomp = accompaniment_wav
        elif (work_dir / "accompaniment_fixed.wav").is_file():
            snapshot_accomp = work_dir / "accompaniment_fixed.wav"

        with ExitStack() as stack:
            snapshot_fixed_stems: Optional[Path] = None
            if fixed_stems_dir is not None and fixed_stems_dir.is_dir():
                snapshot_fixed_stems = fixed_stems_dir
            elif accompaniment_wav is not None and snapshot_accomp is not None:
                snapshot_fixed_stems = Path(stack.enter_context(
                    tempfile.TemporaryDirectory(prefix=".split-", dir=work_dir)
                ))
                self._split_backing(job, snapshot_accomp, snapshot_fixed_stems)
                self._check_not_cancelled(job)
                if job.get("stem_warning"):
                    summary += " · " + job["stem_warning"]
            elif (work_dir / "fixed_stems").is_dir():
                snapshot_fixed_stems = work_dir / "fixed_stems"

            # 在隔离临时目录重算展示 Mel，取消时不污染当前生效的 mel_fixed.npy / mel_fixed_u8.json
            mel_fixed: Optional[Dict[str, Any]] = None
            mel_stage_npy: Optional[Path] = None
            if regions:
                mel_stage_dir = Path(stack.enter_context(
                    tempfile.TemporaryDirectory(prefix=".mel-", dir=work_dir)
                ))
                mel_fixed = beautify.write_fixed_mel(mel_stage_dir, edited_vocals, regions)
                self._check_not_cancelled(job)
                cand_mel_npy = mel_stage_dir / "mel_fixed.npy"
                if cand_mel_npy.is_file():
                    mel_stage_npy = cand_mel_npy

            # 预加载 F0 与构造 editor 快照到局部变量，提交门控通过前绝不修改 song 或 work_dir
            hop = float((song.get("f0Orig") or {}).get("hopSec") or beautify.HOP_SEC)
            f0_hz_list: Optional[List[float]] = None
            if f0_fixed_path is not None and f0_fixed_path.is_file():
                f0_hz_list = np.load(f0_fixed_path, allow_pickle=False).astype(float).tolist()

            effective_sents_fixed = (
                sentences_fixed if sentences_fixed else (song.get("sentencesFixed") or [])
            )
            effective_duration = (
                pending_duration if pending_duration is not None else song.get("duration")
            )
            effective_issues = (
                pending_issues if pending_issues is not None else (song.get("issues") or [])
            )
            editor_payload = {
                "sentences": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesOrig": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesFixed": effective_sents_fixed,
                "notes": song.get("notes") or [],
                "duration": effective_duration,
                "issues": effective_issues,
            }

            # 原子提交门控：此前取消全部安全回滚且零污染；通过后进入不可取消的最终落盘阶段
            self._begin_commit(job)
            try:
                manifest = versions.publish_version(
                    work_dir,
                    song["id"],
                    job["id"],
                    operation=operation,
                    summary=summary,
                    audio_wav=audio_override,
                    vocals_wav=edited_vocals,
                    accompaniment_wav=snapshot_accomp,
                    fixed_stems_dir=snapshot_fixed_stems,
                    f0_npy=f0_fixed_path,
                    mel_u8=mel_fixed,
                    editor_payload=editor_payload,
                    issue_ids=issue_ids,
                    type_counts=type_counts,
                    regions=regions,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                    extra_meta=extra_meta,
                )
                if mel_stage_npy is not None and mel_stage_npy.is_file():
                    versions._atomic_copy(mel_stage_npy, work_dir / "mel_fixed.npy")
                if on_commit is not None:
                    on_commit()
                if pending_issues is not None:
                    song["issues"] = pending_issues
                if pending_duration is not None:
                    song["duration"] = pending_duration
                if f0_hz_list is not None:
                    song["f0Fixed"] = {"hopSec": hop, "hz": f0_hz_list}
                if mel_fixed is not None:
                    song["melFixed"] = mel_fixed
                if sentences_fixed:
                    song["sentencesFixed"] = sentences_fixed
                song["repair_run_id"] = manifest["run_id"]
                self._save_song(song)
                job["repair_run_id"] = manifest["run_id"]
                self._finish_commit(job)
            except BaseException:
                self._abort_commit(job)
                raise
        return manifest

    def _write_fixed_stem_midi(
        self,
        out_dir: Path,
        stem_id: str,
        notes: Sequence[Mapping[str, Any]],
        instrument: str,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        norm: List[Dict[str, Any]] = []
        for n in notes:
            s = round(float(n.get("start", 0.0)), 4)
            e = round(float(n.get("end", 0.0)), 4)
            if e <= s:
                continue
            norm.append({
                "start": s,
                "end": e,
                "midi": max(0, min(127, int(n.get("midi", 60)))),
                "velocity": max(1, min(127, int(n.get("velocity", 84)))),
            })
        norm.sort(key=lambda x: (x["start"], x["midi"]))
        inst_key = midi_synth.resolve_instrument(instrument or stem_id)
        inst_meta = midi_synth.INSTRUMENTS[inst_key]
        is_drum = bool(inst_meta["is_drum"])
        pitches = [n["midi"] for n in norm]
        payload = {
            "stem_id": stem_id,
            "kind": stem_id,
            "instrument": inst_key,
            "is_drum": is_drum,
            "note_count": len(norm),
            "midi_range": [min(pitches), max(pitches)] if pitches else [],
            "notes": norm,
        }
        jp = stem_midi_mod.midi_json_path(out_dir, stem_id)
        jp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            midi_synth.write_midi_file(
                norm,
                stem_midi_mod.midi_file_path(out_dir, stem_id),
                program=int(inst_meta["program"]),
                is_drum=is_drum,
            )
        except Exception as exc:
            logger.debug("写入修复分轨 MIDI 失败（%s）：%s", stem_id, exc)

    def _update_fixed_stems_after_midi(
        self,
        song: Dict[str, Any],
        *,
        cur_fixed_stems: Optional[Path],
        out_dir: Path,
        synth_wav: Path,
        inst: str,
        notes: Sequence[Mapping[str, Any]],
        blend_mode: str,
        region: Optional[Sequence[float]],
        replaced_stem_id: Optional[str],
    ) -> Optional[Path]:
        if not synth_wav.is_file():
            return cur_fixed_stems
        out_dir.mkdir(parents=True, exist_ok=True)
        if cur_fixed_stems is not None and cur_fixed_stems.is_dir():
            for fp in cur_fixed_stems.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, out_dir / fp.name)

        orig_stems_by_id: Dict[str, Path] = {}
        for s in song.get("stems") or []:
            sid = str(s.get("id") or "")
            p_str = s.get("path")
            if sid and p_str and Path(p_str).is_file():
                orig_stems_by_id[sid] = Path(p_str)

        def _src_wav(sid: str) -> Optional[Path]:
            cand = out_dir / f"{sid}.wav"
            if cand.is_file():
                return cand
            return orig_stems_by_id.get(sid)

        def _src_notes(sid: str) -> List[Dict[str, Any]]:
            d = stem_midi_mod.load_stem_midi(out_dir, sid)
            if d is not None:
                return list(d.get("notes") or [])
            orig_p = orig_stems_by_id.get(sid)
            if orig_p is not None:
                od = stem_midi_mod.load_stem_midi(orig_p.parent, sid)
                if od is not None:
                    return list(od.get("notes") or [])
            return []

        all_sub_ids: List[str] = []
        for sid in list(orig_stems_by_id.keys()) + [wp.stem for wp in out_dir.glob("*.wav")]:
            if sid.lower() in ("vocals", "vocal", "accompaniment"):
                continue
            if sid not in all_sub_ids:
                all_sub_ids.append(sid)

        def _outside_region(ns: Sequence[Mapping[str, Any]], rs: float, re_t: float) -> List[Dict[str, Any]]:
            return [
                dict(n)
                for n in ns
                if not (float(n.get("end", 0.0)) > rs and float(n.get("start", 0.0)) < re_t)
            ]

        if blend_mode == "replace_region":
            if region and len(region) == 2:
                rs, re_t = float(region[0]), float(region[1])
            else:
                rs, re_t = 0.0, float(song.get("duration") or sf.info(str(synth_wav)).duration)
            active_new = [
                dict(n)
                for n in notes
                if float(n.get("end", 0.0)) > rs and float(n.get("start", 0.0)) < re_t
            ]
            to_mask = [replaced_stem_id] if replaced_stem_id else list(all_sub_ids)
            for sid in to_mask:
                sw = _src_wav(sid)
                if sw is not None:
                    midi_synth.mask_wav_region(sw, out_dir / f"{sid}.wav", [rs, re_t])
                sn = _src_notes(sid)
                if sn or stem_midi_mod.midi_json_path(out_dir, sid).is_file():
                    self._write_fixed_stem_midi(out_dir, sid, _outside_region(sn, rs, re_t), sid)
            midi_synth.mix_wav_tracks(_src_wav(inst), synth_wav, out_dir / f"{inst}.wav")
            self._write_fixed_stem_midi(out_dir, inst, _src_notes(inst) + active_new, inst)
            acc_base_notes = _src_notes("accompaniment")
            acc_next = (
                _outside_region(acc_base_notes, rs, re_t) + active_new
                if replaced_stem_id is None
                else acc_base_notes + active_new
            )
            self._write_fixed_stem_midi(out_dir, "accompaniment", acc_next, "piano")

        elif blend_mode == "replace_stem":
            to_zero = (
                [replaced_stem_id]
                if (replaced_stem_id and replaced_stem_id != inst)
                else [sid for sid in all_sub_ids if sid != inst]
            )
            for sid in to_zero:
                sw = _src_wav(sid)
                if sw is not None:
                    midi_synth.write_silence_like(sw, out_dir / f"{sid}.wav")
                if _src_notes(sid) or stem_midi_mod.midi_json_path(out_dir, sid).is_file():
                    self._write_fixed_stem_midi(out_dir, sid, [], sid)
            shutil.copy2(synth_wav, out_dir / f"{inst}.wav")
            self._write_fixed_stem_midi(out_dir, inst, notes, inst)
            if replaced_stem_id is None:
                self._write_fixed_stem_midi(out_dir, "accompaniment", notes, inst)

        else:  # layer
            midi_synth.mix_wav_tracks(_src_wav(inst), synth_wav, out_dir / f"{inst}.wav")
            self._write_fixed_stem_midi(out_dir, inst, _src_notes(inst) + list(notes), inst)
            self._write_fixed_stem_midi(
                out_dir, "accompaniment", _src_notes("accompaniment") + list(notes), "piano"
            )

        return out_dir

    def _run_midi_step(
        self,
        song: Dict[str, Any],
        *,
        step_dir: Path,
        cur_accomp: Path,
        cur_fixed_stems: Optional[Path] = None,
        midi_cfg: Dict[str, Any],
        interval: Optional[Sequence[float]],
    ) -> Tuple[Path, Dict[str, Any], List[Dict[str, Any]], Optional[Path]]:
        """在临时目录中渲染 MIDI 音符（或按和弦生成织体）并与当前伴奏融合。"""
        inst = midi_synth.resolve_instrument(midi_cfg.get("instrument"), pattern=midi_cfg.get("pattern"))
        pattern = midi_cfg.get("pattern")
        blend_mode = str(midi_cfg.get("blend_mode") or "layer").strip().lower()
        gain_db = float(midi_cfg.get("gain_db", -3.0))
        reverb = float(midi_cfg.get("reverb", 0.2))
        stem_id = str(midi_cfg.get("stem_id") or "").strip() or None

        raw_notes = midi_cfg.get("notes")
        if raw_notes:
            notes = [
                {
                    "start": float(n["start"]),
                    "end": float(n["end"]),
                    "midi": int(n["midi"]),
                    "velocity": int(n.get("velocity", 84)),
                }
                for n in raw_notes
            ]
        elif pattern:
            prof = self.get_music_profile(song) or {}
            dur = float(song.get("duration") or sf.info(str(cur_accomp)).duration)
            rs = float(interval[0]) if interval and len(interval) == 2 else 0.0
            re_t = float(interval[1]) if interval and len(interval) == 2 else dur
            notes = midi_synth.generate_arrangement_notes(
                prof.get("chords") or [],
                start=rs,
                end=re_t,
                bpm=float(song.get("bpm") or prof.get("bpm") or 120.0),
                time_signature=str(song.get("time_signature") or prof.get("time_signature") or "4/4"),
                pattern=str(pattern),
                key=prof.get("key"),
            )
        else:
            raise RuntimeError("请提供伴奏音符或选择自动编配织体")

        if not notes:
            raise RuntimeError("选区内未生成任何 MIDI 音符")

        orig_stem_wav: Optional[Path] = None
        replaced_stem_id: Optional[str] = None
        if blend_mode in ("replace_region", "replace_stem"):
            # 仅当显式指定非伴奏单轨（如 piano/drums/bass）时才只扣减该单轨；
            # 未指定 stem_id 或 stem_id="accompaniment" 表示替换选区/整曲的全部原伴奏
            if stem_id and stem_id.lower() != "accompaniment":
                replaced_stem_id = stem_id
                if cur_fixed_stems is not None and (cur_fixed_stems / f"{stem_id}.wav").is_file():
                    orig_stem_wav = cur_fixed_stems / f"{stem_id}.wav"
                else:
                    for s in song.get("stems") or []:
                        if s.get("id") == stem_id or str(s.get("kind") or "").lower() == stem_id.lower():
                            p_str = s.get("path")
                            if p_str and Path(p_str).is_file():
                                orig_stem_wav = Path(p_str)
                                break

        out_wav = step_dir / "accompaniment_fixed.wav"
        synth_wav = step_dir / f"synth_{inst}.wav"
        meta = self.ops.render_midi_accompaniment(
            cur_accomp,
            out_wav,
            notes=notes,
            instrument=inst,
            blend_mode=blend_mode,
            gain_db=gain_db,
            reverb=reverb,
            region=interval,
            orig_stem_wav=orig_stem_wav,
            synth_out_wav=synth_wav,
        )
        next_fixed_stems = self._update_fixed_stems_after_midi(
            song,
            cur_fixed_stems=cur_fixed_stems,
            out_dir=step_dir / "fixed_stems",
            synth_wav=synth_wav,
            inst=inst,
            notes=notes,
            blend_mode=blend_mode,
            region=interval,
            replaced_stem_id=replaced_stem_id,
        )
        return Path(meta.get("accompaniment_fixed") or out_wav), meta, notes, next_fixed_stems

    def _do_midi_edit(self, job: Dict[str, Any], song: Dict[str, Any], plan: Dict[str, Any]) -> None:
        song_id = song["id"]
        work_dir = Path(song["work_dir"])
        cur_accomp = self.accompaniment_path(song)
        if cur_accomp is None:
            raise RuntimeError("当前歌曲没有伴奏分轨，请先分离人声和伴奏")

        midi_cfg = dict(plan.get("midi") or {})
        interval = plan.get("interval")
        tmp_dir = work_dir / f".midi_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            job["stage"] = "fix"
            job["progress"] = 28
            job["message"] = "合成 MIDI 乐器并与伴奏融合…"
            cur_fixed_stems = (work_dir / "fixed_stems") if (work_dir / "fixed_stems").is_dir() else None
            new_accomp, meta, resolved_notes, next_fixed_stems = self._run_midi_step(
                song,
                step_dir=tmp_dir,
                cur_accomp=cur_accomp,
                cur_fixed_stems=cur_fixed_stems,
                midi_cfg=midi_cfg,
                interval=interval,
            )
            def _persist_midi_on_commit() -> None:
                if not midi_cfg.get("stem_id"):
                    return
                try:
                    self.save_stem_midi(
                        song_id, str(midi_cfg["stem_id"]), resolved_notes, instrument=meta["instrument"]
                    )
                except Exception as exc:
                    print(f"[studio] save stem midi skipped: {exc}", flush=True)

            inst_label = midi_synth.INSTRUMENTS.get(meta["instrument"], {}).get("label", meta["instrument"])
            pat = midi_cfg.get("pattern")
            pat_label = midi_synth.PATTERNS.get(str(pat or ""), {}).get("label") if pat else None
            mode_tag = {"layer": "叠加", "replace_region": "局部替换", "replace_stem": "整轨替换"}.get(
                meta["blend_mode"], meta["blend_mode"]
            )
            desc = f"{inst_label}·{pat_label}" if pat_label else f"{inst_label} ({len(resolved_notes)} 音符)"
            span_tag = f"{float(interval[0]):.1f}–{float(interval[1]):.1f}s · " if (interval and len(interval) == 2) else ""
            summary = f"伴奏 MIDI：{desc}（{span_tag}{mode_tag}）"

            f0_cand = self._current_f0_path(work_dir)

            job["progress"] = 85
            job["message"] = "保存伴奏编辑版本快照…"
            self._finalize_version(
                song,
                job,
                operation="midi",
                summary=summary,
                edited_vocals=self.active_vocals_path(song),
                accompaniment_wav=new_accomp,
                fixed_stems_dir=next_fixed_stems,
                f0_fixed_path=f0_cand,
                sentences_fixed=song.get("sentencesFixed"),
                regions=[interval] if (interval and len(interval) == 2) else (),
                type_counts={"伴奏 MIDI": 1},
                on_commit=_persist_midi_on_commit,
                extra_meta={
                    "interval": interval,
                    "instrument": meta["instrument"],
                    "pattern": pat,
                    "blend_mode": meta["blend_mode"],
                    "gain_db": meta["gain_db"],
                    "engine": meta["engine"],
                    "fx_engine": meta["fx_engine"],
                    "note_count": len(resolved_notes),
                    "stem_id": midi_cfg.get("stem_id"),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

