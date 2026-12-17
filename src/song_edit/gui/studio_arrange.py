"""Studio 编曲与结构分析 Mixin：拍点网格、和弦编辑、配和弦、MIDI-SAG 重编与 SA3 润色。"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence
import uuid

import soundfile as sf

from .. import arrange as arrange_mod, structure
from .studio_helpers import (
    _JobCancelled,
    _arrange_timeline,
    _map_chord_times,
    _word_time_mapper,
)

logger = logging.getLogger(__name__)


class StudioArrangeMixin:
    """歌曲结构、拍点网格、和弦轨与伴奏重编/润色任务。"""

    def _ensure_beat_grid(
        self,
        song: Dict[str, Any],
        job: Dict[str, Any],
        *,
        progress: int,
        message: str,
    ) -> Path:
        work = Path(song["work_dir"])
        bg_path = work / "beat_grid.json"
        if not bg_path.is_file():
            job["progress"] = progress
            job["message"] = message
            orig_mix = work / "audio.wav"
            src = orig_mix if (self.orig_accompaniment_path(song) and orig_mix.is_file()) else self.orig_vocals_path(song)
            arrange_mod.detect_beats(
                src,
                bg_path,
                input_kind="mix" if src.name == "audio.wav" else "vocals",
                gpu=self.default_gpu,
            )
        return bg_path

    @staticmethod
    def _arrange_preset_label(prompt: Any) -> str:
        return next(
            (p["label"] for p in arrange_mod.ARRANGE_STYLE_PRESETS if p["id"] == prompt),
            str(prompt or "")[:24],
        )

    def _load_beat_grid(self, song: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        p = work / "beat_grid.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _load_or_init_chords(self, song: Dict[str, Any]) -> Dict[str, Any]:
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        p = work / "chords.json"
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("segments"), list):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        dur = float(song.get("duration") or 0.0)
        if dur <= 0.0:
            v = self.active_vocals_path(song)
            if v.is_file():
                dur = float(sf.info(str(v)).duration)
        prof = self.get_music_profile(song)
        bg = self._load_beat_grid(song)
        chords = arrange_mod.init_chords_from_profile(prof, bg, max(dur, 1.0))
        if work.is_dir():
            tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(chords, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, p)
        return chords

    def get_arrange_state(self, song_id: str) -> Dict[str, Any]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        bg = self._load_beat_grid(song)
        chords = self._load_or_init_chords(song)
        for seg in chords.get("segments") or []:
            seg["display"] = arrange_mod.display_chord_label(str(seg.get("chord") or "N"))
        return {
            "beatGrid": bg,
            "structure": structure.read(Path(song["work_dir"])),
            "chords": chords,
            "hasAccompaniment": arrange_mod.has_usable_backing(
                self.accompaniment_path(song), self.active_vocals_path(song)
            ),
            "stylePresets": arrange_mod.ARRANGE_STYLE_PRESETS,
            "chordStylePresets": arrange_mod.CHORD_STYLE_PRESETS,
        }

    def _apply_partial_chord_edits(
        self,
        song_id: str,
        edits: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """将局部 [{start, end, chord}] 覆盖合并进现有 chords.json 并落盘。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        existing = self._load_or_init_chords(song)
        base_segs = [dict(s) for s in (existing.get("segments") or [])]
        if not edits:
            return existing
        for ed in edits:
            es = float(ed.get("start", 0.0))
            ee = float(ed.get("end", es))
            if ee <= es + 1e-3:
                continue
            btc = arrange_mod.normalize_chord_label(str(ed.get("chord") or "N"))
            matched = False
            for seg in base_segs:
                ss = float(seg.get("start", 0.0))
                se = float(seg.get("end", ss))
                ov = min(se, ee) - max(ss, es)
                dur = max(1e-6, se - ss)
                if ov >= 0.45 * dur or (es <= (ss + se) * 0.5 <= ee):
                    seg["chord"] = btc
                    seg["display"] = arrange_mod.display_chord_label(btc)
                    matched = True
            if not matched:
                base_segs.append({
                    "bar": len(base_segs) + 1,
                    "start": round(es, 4),
                    "end": round(ee, 4),
                    "chord": btc,
                    "display": arrange_mod.display_chord_label(btc),
                })
        return self.save_arrange_chords(song_id, base_segs)

    def save_arrange_chords(
        self,
        song_id: str,
        segments: Sequence[Mapping[str, Any]],
        *,
        key: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        work = Path(song["work_dir"])
        existing = self._load_or_init_chords(song)
        cleaned = []
        for idx, s in enumerate(segments):
            a = max(0.0, float(s.get("start", 0.0)))
            b = max(a, float(s.get("end", a)))
            if b <= a + 1e-3:
                continue
            btc = arrange_mod.normalize_chord_label(str(s.get("chord") or "N"))
            cleaned.append({
                "bar": int(s.get("bar", idx + 1)),
                "start": round(a, 4),
                "end": round(b, 4),
                "chord": btc,
                "display": arrange_mod.display_chord_label(btc),
            })
        cleaned.sort(key=lambda x: x["start"])
        payload = {
            "key": key or existing.get("key") or "C",
            "mode": mode or existing.get("mode") or "major",
            "source": "user_edited",
            "segments": cleaned,
        }
        p = work / "chords.json"
        tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return payload

    def start_structure(self, song_id: str, revision: Optional[str], audio_only: bool) -> str:
        job = self._new_job("arrange_structure", song_id, stage="analyze")
        job.update(revision=revision, audio_only=audio_only)
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_structure))
        return job["id"]

    def _do_structure(self, job):
        song = self.get_song(job["song_id"])
        if not song:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        if (structure.read(work) or {}).get("revision") != job["revision"]:
            raise structure.RevisionConflict("结构已更新，请重新加载")
        audio = work / "audio.wav"
        if not audio.is_file():
            audio = self.orig_vocals_path(song)
        job.update(progress=25, message="SongFormer 全曲分析与乐句融合…")
        track = structure.analyze(song, audio, self._load_beat_grid(song), self.default_gpu,
                                  audio_only=job["audio_only"])
        if job.get("cancelled"):
            raise _JobCancelled()
        structure.commit(work, track, job["revision"])
        mode = "乐句融合" if track["mode"] == "fusion" else "仅音频，请确认段落标签"
        job.update(status="done", stage="ready", progress=100,
                   message=f"已识别 {len(track['segments'])} 段（{mode}）")

    def start_arrange_beats(self, song_id: str, *, input_kind: str = "auto") -> str:
        job = self._new_job("arrange_beats", song_id, stage="analyze")
        job["arrange_cfg"] = {"input_kind": input_kind}
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_beats))
        return job["id"]

    def _do_arrange_beats(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        kind = str((job.get("arrange_cfg") or {}).get("input_kind") or "auto")
        orig_mix = work / "audio.wav"
        # beat_grid.json 与检测、画布均使用原始时间轴，不能对已伸缩的人声二次映射。
        vocals = self.orig_vocals_path(song)
        if kind == "vocals" or not (self.orig_accompaniment_path(song) and orig_mix.is_file()):
            src, actual_kind = vocals, "vocals"
        else:
            src, actual_kind = orig_mix, "mix"

        job["progress"] = 30
        job["message"] = "运行 Beat This! (DBN) 提取拍点与强拍…"
        bg_path = work / "beat_grid.json"
        bg = arrange_mod.detect_beats(src, bg_path, input_kind=actual_kind, gpu=self.default_gpu)
        if bg.get("bpm") and not song.get("bpm_user_set"):
            song["bpm"] = float(bg["bpm"])
        prof = self.get_music_profile(song, rebuild=True)

        track = structure.read(work)
        if track and not track["manual"] and not job.get("cancelled"):
            structure.align(track["segments"], track["duration"], bg)
            try:
                structure.commit(work, track, track["revision"])
            except structure.RevisionConflict:
                pass  # A simultaneous manual edit takes priority.

        # If user hasn't manually edited chords yet, re-align initial chords to new downbeats
        chords_path = work / "chords.json"
        existing_src = ""
        if chords_path.is_file():
            try:
                existing_src = str(json.loads(chords_path.read_text(encoding="utf-8")).get("source") or "")
            except Exception as exc:
                logger.debug("读取现有 chords.json 失败：%s", exc)
        if existing_src != "user_edited":
            dur = float(song.get("duration") or bg.get("duration_s") or 1.0)
            init_chords = arrange_mod.init_chords_from_profile(prof, bg, dur)
            chords_path.write_text(json.dumps(init_chords, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        self._save_song(song)
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = f"已识别 {bg.get('bpm')} BPM · {len(bg.get('downbeats') or [])} 个小节强拍"

    def start_arrange_harmonize(
        self,
        song_id: str,
        *,
        chord_style: str = "POP_STANDARD",
        key: str = "auto",
        mode: str = "major",
        chords_per_bar: int = 1,
    ) -> str:
        job = self._new_job("arrange_harmonize", song_id, stage="analyze")
        job["arrange_cfg"] = {
            "chord_style": chord_style,
            "key": key,
            "mode": mode,
            "chords_per_bar": int(chords_per_bar),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_harmonize))
        return job["id"]

    def _do_arrange_harmonize(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        cfg = job.get("arrange_cfg") or {}
        vocals = self.active_vocals_path(song)
        bg_path = self._ensure_beat_grid(song, job, progress=18, message="先运行 Beat This! 提取拍点…")

        key_val = str(cfg.get("key") or "auto")
        mode_val = str(cfg.get("mode") or "major")
        if key_val == "auto":
            prof = self.get_music_profile(song) or {}
            k_obj = prof.get("key") or {}
            if k_obj.get("tonic"):
                key_val = str(k_obj["tonic"])
                mode_val = str(k_obj.get("mode") or "major")

        job["progress"] = 45
        job["message"] = f"运行 GAME + AccoMontage2 生成和弦（{cfg.get('chord_style')}）…"
        chords_path = work / "chords.json"
        with tempfile.TemporaryDirectory(dir=work, prefix=".harm_") as td:
            mapped_grid, _ = _arrange_timeline(song, Path(td), bg_path)
            result_path = Path(td) / "chords.json"
            res = arrange_mod.harmonize_chords(
                vocals,
                mapped_grid,
                result_path,
                key=key_val,
                mode=mode_val,
                chord_style=str(cfg.get("chord_style") or "POP_STANDARD"),
                chords_per_bar=int(cfg.get("chords_per_bar") or 1),
                gpu=self.default_gpu,
            )
            if mapped_grid != bg_path:
                inverse = _word_time_mapper(song, song["sentencesFixed"], inverse=True)
                _map_chord_times(res, inverse)
                result_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            result_path.replace(chords_path)
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = f"已生成 {len(res.get('segments') or [])} 段新和弦进行"

    def start_arrange_generate(
        self,
        song_id: str,
        *,
        prompt: str = "pop_ballad",
        start: Optional[float] = None,
        end: Optional[float] = None,
        use_prefix_context: bool = True,
        structure_revision: Optional[str] = None,
        snap_to_bars: bool = True,
        steps: int = 50,
        seed: int = 42,
    ) -> str:
        job = self._new_job("arrange_generate", song_id, stage="fix")
        job["arrange_cfg"] = {
            "prompt": prompt,
            "start": start,
            "end": end,
            "use_prefix_context": bool(use_prefix_context),
            "structure_revision": structure_revision,
            "snap_to_bars": bool(snap_to_bars),
            "steps": int(steps),
            "seed": int(seed),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_generate))
        return job["id"]

    def _generate_backing(
        self, song: Dict[str, Any], job: Dict[str, Any], cfg: Dict[str, Any],
        tmp_dir: Path, out_wav: Path,
    ) -> arrange_mod.ArrangeResult:
        """只生成临时伴奏，调用方在全部处理完成后发布一个版本。"""
        work = Path(song["work_dir"])
        vocals = self.active_vocals_path(song)
        cur_accomp = self.accompaniment_path(song)
        bg_path = self._ensure_beat_grid(song, job, progress=15, message="自动提取 Beat This! 拍点网格…")

        self._load_or_init_chords(song)
        chords_path = work / "chords.json"

        job["progress"] = 32
        job["message"] = "运行 MIDI-SAG 生成高保真伴奏…"
        bg_path, chords_path = _arrange_timeline(song, tmp_dir, bg_path, chords_path)
        if cfg.get("structure_revision"):
            track = structure.read(work)
            if not track or track["revision"] != cfg["structure_revision"]:
                raise RuntimeError("歌曲结构已更新，请重新加载后再生成")
            # Project only the reviewed music cuts into the temporary worker input.
            mapped = _word_time_mapper(song, song.get("sentencesFixed") or [])
            chords = json.loads(chords_path.read_text(encoding="utf-8"))
            chords["sections"] = [
                {"start": max(0.0, mapped(r["editStart"])) if i else 0.0, "label": r["label"]}
                for i, r in enumerate(track["segments"])
            ]
            chords_path = tmp_dir / "guided_chords.json"
            chords_path.write_text(json.dumps(chords), encoding="utf-8")
        return arrange_mod.generate_accompaniment_sag(
            vocals,
            bg_path,
            chords_path,
            out_wav,
            prompt=str(cfg.get("prompt") or "pop_ballad"),
            base_accomp_path=cur_accomp,
            start_s=cfg.get("start"),
            end_s=cfg.get("end"),
            use_prefix_context=bool(cfg.get("use_prefix_context", True)),
            snap_to_bars=bool(cfg.get("snap_to_bars", True)),
            steps=int(cfg.get("steps") or 50),
            seed=int(cfg.get("seed") or 42),
            gpu=self.default_gpu,
        )

    def _do_arrange_generate(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        cfg = job.get("arrange_cfg") or {}
        vocals = self.active_vocals_path(song)

        tmp_dir = work / f".arr_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            out_wav = tmp_dir / "accompaniment_fixed.wav"
            res = self._generate_backing(song, job, cfg, tmp_dir, out_wav)

            preset_label = self._arrange_preset_label(cfg.get("prompt"))
            is_region = cfg.get("start") is not None and cfg.get("end") is not None
            span_tag = f"{res.start_s:.1f}–{res.end_s:.1f}s" if is_region else "整曲"
            summary = f"智能重编（MIDI-SAG）：{preset_label}（{span_tag}）"

            f0_cand = self._current_f0_path(work)

            job["progress"] = 86
            job["message"] = "保存伴奏版本快照…"
            self._finalize_version(
                song,
                job,
                operation="arrange",
                summary=summary,
                edited_vocals=vocals,
                accompaniment_wav=res.output_wav,
                f0_fixed_path=f0_cand,
                sentences_fixed=song.get("sentencesFixed"),
                regions=[[res.start_s, res.end_s]] if is_region else (),
                type_counts={"智能重编": 1},
                extra_meta={
                    "engine": res.engine,
                    "prompt": cfg.get("prompt"),
                    "interval": [res.start_s, res.end_s],
                    "elapsed_s": res.elapsed_s,
                    "seed": cfg.get("seed"),
                    "use_prefix_context": cfg.get("use_prefix_context"),
                    "structure_revision": cfg.get("structure_revision"),
                    "sections": res.receipt.get("sections", []),
                    "windows": res.receipt.get("windows", []),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def start_arrange_restyle(
        self,
        song_id: str,
        *,
        prompt: str = "cinematic_strings",
        model: str = "medium",
        noise_level: float = 0.45,
        start: Optional[float] = None,
        end: Optional[float] = None,
        snap_to_bars: bool = True,
        seed: int = 42,
    ) -> str:
        job = self._new_job("arrange_restyle", song_id, stage="fix")
        job["arrange_cfg"] = {
            "prompt": prompt,
            "model": model,
            "noise_level": float(noise_level),
            "start": start,
            "end": end,
            "snap_to_bars": bool(snap_to_bars),
            "seed": int(seed),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_restyle))
        return job["id"]

    def _do_arrange_restyle(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        cfg = job.get("arrange_cfg") or {}
        cur_accomp = self.accompaniment_path(song)
        vocals = self.active_vocals_path(song)
        start, end = cfg.get("start"), cfg.get("end")
        snap = bool(cfg.get("snap_to_bars", True))
        tmp_dir = work / f".sa3_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            model_tag = str(cfg.get("model") or "medium")
            out_wav = tmp_dir / "accompaniment_fixed.wav"
            bg_path, _ = _arrange_timeline(song, tmp_dir, work / "beat_grid.json")
            beats = []
            if snap and bg_path.is_file():
                beats = json.loads(bg_path.read_text(encoding="utf-8")).get("downbeats", [])
            generated = not arrange_mod.has_usable_backing(
                cur_accomp, vocals, start=start, end=end, downbeats=beats,
            )
            if generated:
                cur_accomp = tmp_dir / "initial.wav"
                initial = self._generate_backing(
                    song, job, {**cfg, "use_prefix_context": False}, tmp_dir, cur_accomp,
                )
                if job.get("cancelled"):
                    raise _JobCancelled()
                if start is not None:
                    start, end = initial.start_s, initial.end_s
                snap = False  # 两步必须处理同一段，避免重复吸附。
            job["progress"] = 63 if generated else 30
            job["message"] = f"运行 Stable Audio 3 ({model_tag}) 伴奏风格润色…"
            res = arrange_mod.restyle_accompaniment_sa3(
                cur_accomp,
                out_wav,
                prompt=str(cfg.get("prompt") or "cinematic_strings"),
                model=model_tag,
                noise_level=float(cfg.get("noise_level", 0.45)),
                start_s=start,
                end_s=end,
                beat_grid_path=bg_path if bg_path.is_file() else None,
                snap_to_bars=snap,
                seed=int(cfg.get("seed") or 42),
                gpu=self.default_gpu,
            )

            if generated:
                res.elapsed_s += initial.elapsed_s
                res.engine = f"{initial.engine}+{res.engine}"
            preset_label = self._arrange_preset_label(cfg.get("prompt"))
            is_region = cfg.get("start") is not None and cfg.get("end") is not None
            span_tag = f"{res.start_s:.1f}–{res.end_s:.1f}s" if is_region else "整曲"
            summary = f"音色润色（SA3-{model_tag}）：{preset_label}（{span_tag} · 强度 {cfg.get('noise_level', 0.45):.2f}）"

            if generated:
                summary = "MIDI-SAG 配伴奏 + " + summary
            f0_cand = self._current_f0_path(work)

            job["progress"] = 86
            job["message"] = "保存伴奏版本快照…"
            self._finalize_version(
                song,
                job,
                operation="restyle",
                summary=summary,
                edited_vocals=vocals,
                accompaniment_wav=res.output_wav,
                f0_fixed_path=f0_cand,
                sentences_fixed=song.get("sentencesFixed"),
                regions=[[res.start_s, res.end_s]] if is_region else (),
                type_counts={"音色润色": 1},
                extra_meta={
                    "engine": res.engine,
                    "prompt": cfg.get("prompt"),
                    "noise_level": cfg.get("noise_level"),
                    "interval": [res.start_s, res.end_s],
                    "elapsed_s": res.elapsed_s,
                    "seed": cfg.get("seed"),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

