"""Studio 单步执行动作与多步复合计划 Mixin。"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
import soundfile as sf

from .. import (
    arrange as arrange_mod,
    beautify,
    pipeline,
    structure,
)
from ..runtime import ProcessCancelled
from .studio_helpers import (
    _JobCancelled,
    _default_extract_f0_notes,
    _rewrite_sentences_for_lyric_edit,
    _word_time_mapper,
)

logger = logging.getLogger(__name__)


class StudioActionsMixin:
    """处理、检测、美化修复、技巧、节拍伸缩、Agent 单步与多步复合计划执行。"""

    # ------------------------------------------------------------------
    # 单步 / 多步共用 step helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _select_beautify_issue_ids(
        issues: Sequence[Dict[str, Any]],
        cfg: Dict[str, Any],
        interval: Optional[Sequence[float]],
        *,
        filter_missing: bool = False,
    ) -> Tuple[List[str], bool]:
        cat = str(cfg.get("category") or "all")
        revert = bool(cfg.get("revert"))
        explicit_ids = cfg.get("issue_ids")
        if explicit_ids:
            if filter_missing:
                known = {str(x["id"]) for x in issues}
                target_ids = [str(iid) for iid in explicit_ids if str(iid) in known]
            else:
                target_ids = list(explicit_ids)
        else:
            target_ids = []
            for iss in issues:
                if cat != "all" and str(iss.get("category") or "") != cat:
                    continue
                if interval is not None:
                    a, b = float(interval[0]), float(interval[1])
                    if float(iss.get("end", 0.0)) < a or float(iss.get("start", 0.0)) > b:
                        continue
                if revert and not iss.get("fixed"):
                    continue
                if (not revert) and iss.get("fixed"):
                    continue
                target_ids.append(str(iss["id"]))
        if not target_ids:
            raise RuntimeError("没有符合条件的可修复问题")
        return target_ids, revert

    @staticmethod
    def _resolve_stretch_delta_sec(
        song: Dict[str, Any],
        st_cfg: Dict[str, Any],
    ) -> Tuple[float, Optional[float]]:
        bpm = float(song.get("bpm") or 120.0)
        delta_beats = st_cfg.get("delta_beats")
        delta_sec = st_cfg.get("delta_sec")
        if delta_sec is None and delta_beats is not None:
            delta_sec = float(delta_beats) * (60.0 / max(30.0, bpm))
        if delta_sec is None:
            raise RuntimeError("缺少节拍伸缩变化量（delta_beats 或 delta_sec）")
        return float(delta_sec), (float(delta_beats) if delta_beats is not None else None)

    def _refresh_f0_after_vocal_edit(
        self,
        edited_vocals: Path,
        work_dir: Path,
        *,
        mel_meta: Optional[Dict[str, Any]] = None,
        target_f0_path: Optional[Path] = None,
        fallback_orig: Optional[Path] = None,
        log_tag: str = "f0 refresh",
    ) -> Optional[Path]:
        """优先复用已产出的精确 f0_fixed.npy，否则重提 RMVPE F0。"""
        if mel_meta:
            cand_f0 = mel_meta.get("f0_fixed")
            if cand_f0 and Path(cand_f0).is_file():
                cand_path = Path(cand_f0)
                if target_f0_path is not None:
                    if cand_path.resolve() != target_f0_path.resolve():
                        shutil.copy2(cand_path, target_f0_path)
                    return target_f0_path
                return cand_path

        out_path = target_f0_path or (work_dir / "f0_re.npy")
        try:
            f0_res = self.ops.extract_f0_notes(edited_vocals, work_dir / "f0_re", self.default_gpu)
            if f0_res.get("f0"):
                np.save(out_path, np.asarray(f0_res["f0"], dtype=np.float32))
                return out_path
        except (ProcessCancelled, _JobCancelled):
            raise
        except Exception as exc:
            print(f"[studio] {log_tag} skipped: {exc}", flush=True)
            if target_f0_path is not None and not target_f0_path.is_file():
                if fallback_orig is not None and fallback_orig.is_file():
                    shutil.copy2(fallback_orig, target_f0_path)
        return out_path if out_path.is_file() else None

    def _step_apply_technique(
        self,
        *,
        vocals_wav: Path,
        work_dir: Path,
        start: float,
        end: float,
        cfg: Dict[str, Any],
        f0_path: Optional[Path],
    ) -> Tuple[Dict[str, Any], str]:
        tech = str(cfg["technique"]).strip().lower()
        mode = cfg.get("mode")
        label = beautify.technique_label(tech, mode)
        res = self.ops.apply_technique(
            vocals_wav,
            work_dir,
            start=start,
            end=end,
            technique=tech,
            mode=mode,
            strength=float(cfg.get("strength", 0.65)),
            rate_hz=float(cfg.get("rate_hz", 5.4)),
            semitones=float(cfg.get("semitones", 1.8)),
            f0_path=f0_path if (f0_path is not None and f0_path.is_file()) else None,
            gpu=self.default_gpu,
        )
        return res, label

    def _step_apply_stretch(
        self,
        *,
        vocals_wav: Path,
        work_dir: Path,
        start: float,
        end: float,
        delta_sec: float,
        accompaniment_wav: Optional[Path],
        sync_accompaniment: bool,
        protect_consonant: bool,
        f0_path: Optional[Path],
        sentences: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return self.ops.apply_stretch(
            vocals_wav,
            work_dir,
            start=start,
            end=end,
            delta_sec=delta_sec,
            accompaniment_wav=accompaniment_wav,
            sync_accompaniment=sync_accompaniment,
            protect_consonant=protect_consonant,
            f0_path=f0_path if (f0_path is not None and f0_path.is_file()) else None,
            sentences=sentences,
        )

    def _step_apply_lyric(
        self,
        *,
        vocals_wav: Path,
        work_dir: Path,
        start: float,
        end: float,
        ref_lines: Sequence[str],
        gen_lines: Sequence[str],
        base_sents: Sequence[Dict[str, Any]],
        target_f0_path: Optional[Path] = None,
        fallback_orig: Optional[Path] = None,
        log_tag: str = "lyric f0 refresh",
    ) -> Tuple[Path, List[Dict[str, Any]], Optional[Path]]:
        edited_vocals = self.ops.edit_lyric(
            vocals_wav, start, end, list(ref_lines), list(gen_lines), work_dir, self.default_gpu
        )
        sentences_fixed = _rewrite_sentences_for_lyric_edit(base_sents, start, end, gen_lines)
        next_f0 = self._refresh_f0_after_vocal_edit(
            edited_vocals,
            work_dir,
            target_f0_path=target_f0_path,
            fallback_orig=fallback_orig,
            log_tag=log_tag,
        )
        return edited_vocals, sentences_fixed, next_f0

    def _step_apply_melody(
        self,
        *,
        vocals_wav: Path,
        work_dir: Path,
        start: float,
        end: float,
        mel_cfg: Dict[str, Any],
        f0_path: Optional[Path],
        target_f0_path: Optional[Path] = None,
        fallback_orig: Optional[Path] = None,
        log_tag: str = "melody f0 refresh",
    ) -> Tuple[Path, Dict[str, Any], Optional[Path]]:
        mel_call_cfg = dict(mel_cfg)
        if f0_path is not None and f0_path.is_file():
            mel_call_cfg["_f0_path"] = str(f0_path)
        edited_vocals = self.ops.edit_melody(
            vocals_wav, start, end, mel_call_cfg, work_dir, self.default_gpu
        )
        mel_meta: Dict[str, Any] = {}
        meta_file = work_dir / "melody_meta.json"
        if meta_file.is_file():
            try:
                mel_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (ProcessCancelled, _JobCancelled):
                raise
            except Exception as exc:
                logger.debug("读取 melody_meta.json 失败：%s", exc)
                mel_meta = {}
        next_f0 = self._refresh_f0_after_vocal_edit(
            edited_vocals,
            work_dir,
            mel_meta=mel_meta,
            target_f0_path=target_f0_path,
            fallback_orig=fallback_orig,
            log_tag=log_tag,
        )
        return edited_vocals, mel_meta, next_f0

    def _step_apply_beautify_fix(
        self,
        song: Dict[str, Any],
        *,
        vocals_wav: Path,
        work_dir: Path,
        issues: List[Dict[str, Any]],
        newly_selected: Sequence[str],
        revert: bool,
        base_sents: Sequence[Dict[str, Any]],
        incremental: bool,
    ) -> Dict[str, Any]:
        if incremental and (not revert):
            new_set = set(newly_selected)
            issues_for_worker = [dict(x, fixed=(str(x["id"]) in new_set)) for x in issues]
        else:
            issues_for_worker = issues
        issues_for_worker = self._prepare_rhythm_fixes(song, issues_for_worker, base_sents)
        return self.ops.apply_fix(vocals_wav, work_dir, issues_for_worker, base_sents, self.default_gpu)

    def _do_process(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在或已被删除")
        work_dir = Path(song["work_dir"])
        raw_path = Path(song["wav_path"])
        canon_wav = work_dir / "audio.wav"

        job["stage"] = "align"
        job["progress"] = 10
        job["message"] = "转码为 44.1 kHz 规范音频…"
        _, _, duration = beautify.normalize_wav_44k(raw_path, canon_wav)
        song["wav_path"] = str(canon_wav)
        song["duration"] = duration

        # 1. 混合多轨分离（MelBandRoformer 人声 + Demucs htdemucs_6s 乐器分轨）
        job["progress"] = 20
        job["message"] = "多轨分离（人声 + 鼓/贝斯/吉他/钢琴/其他）…"
        stems_dir = work_dir / "stems"
        stems_map: Dict[str, Path] = {}
        try:
            stems_map = self.ops.separate_stems(canon_wav, stems_dir, self.default_gpu)
        except (ProcessCancelled, _JobCancelled):
            raise
        except Exception as exc:
            print(f"[studio] separate skipped: {exc}", flush=True)
            stems_map = {}

        if "vocals" in stems_map and stems_map["vocals"].is_file():
            vocals_wav = stems_map["vocals"]
            song["vocals_path"] = str(vocals_wav)
            if "accompaniment" in stems_map and stems_map["accompaniment"].is_file():
                song["accompaniment_path"] = str(stems_map["accompaniment"])
            # 1b. 预处理阶段一次性转录全部非人声轨 MIDI
            non_vocal = {k: p for k, p in stems_map.items() if k.lower() not in ("vocals", "vocal")}
            if non_vocal:
                job["progress"] = 34
                job["message"] = f"提取 {len(non_vocal)} 条非人声分轨 MIDI…"
                try:
                    self.ops.transcribe_stems_midi(non_vocal, stems_dir, self.default_gpu)
                except (ProcessCancelled, _JobCancelled):
                    raise
                except Exception as exc:
                    print(f"[studio] stem midi skipped: {exc}", flush=True)
            song["stems"] = self._build_stems_meta(song_id, stems_map)
        else:
            vocals_wav = canon_wav
            song["vocals_path"] = str(canon_wav)
            song["stems"] = []

        # 2. 提取字级歌词时间轴（envs/asr FireRedASR2S）
        job["progress"] = 42
        job["message"] = "识别歌词与字级时间轴…"
        sentences = self.ops.extract_lyrics(vocals_wav, duration, self.default_gpu)

        # 3. 提取 RMVPE F0 + 音符块（libs/huawei_beautify_project）
        job["stage"] = "detect"
        job["progress"] = 66
        job["message"] = f"已对齐 {len(sentences)} 句歌词，提取 F0 音高与音符…"
        f0_info = self.ops.extract_f0_notes(vocals_wav, work_dir, self.default_gpu)
        f0_hz = [float(x) for x in (f0_info.get("f0") or [])]
        hop_sec = float(f0_info.get("hop_sec") or beautify.HOP_SEC)
        notes = list(f0_info.get("notes") or [])
        if not (work_dir / "f0_orig.npy").is_file() and f0_hz:
            np.save(work_dir / "f0_orig.npy", np.asarray(f0_hz, dtype=np.float32))

        # 4. 计算展示用波形包络 & Mel（基于人声轨，与 F0 / 歌词严格对齐）
        job["progress"] = 86
        job["message"] = "计算波形与 Mel 频谱…"
        vocals_audio, vocals_sr = sf.read(str(vocals_wav), dtype="float32", always_2d=False)
        if vocals_audio.ndim == 2:
            vocals_audio = np.mean(vocals_audio, axis=1, dtype=np.float32)
        waveform, mel_payload = beautify.compute_waveform_and_mel(vocals_audio, int(vocals_sr), work_dir)

        # 5. 自动运行一次 Beat This! DBN 拍点与强拍网格（约 0.5–1.5s，校准 BPM 并初始化可编辑和弦轨）
        job["progress"] = 92
        job["message"] = "提取精准拍点与强拍网格（Beat This!）…"
        beat_grid_path = work_dir / "beat_grid.json"
        has_accomp = bool(song.get("accompaniment_path")) and Path(str(song["accompaniment_path"])).is_file()
        if self.ops.extract_f0_notes is _default_extract_f0_notes:
            try:
                beat_src = canon_wav if (has_accomp and canon_wav.is_file()) else vocals_wav
                beat_kind = "mix" if (has_accomp and canon_wav.is_file()) else "vocals"
                bg = arrange_mod.detect_beats(beat_src, beat_grid_path, input_kind=beat_kind, gpu=self.default_gpu)
                if not song.get("bpm_user_set") and bg.get("bpm"):
                    song["bpm"] = float(bg["bpm"])
            except (ProcessCancelled, _JobCancelled):
                raise
            except Exception as exc:
                print(f"[studio] beat_this auto-detect skipped: {exc}", flush=True)

        song.update({
            "duration": max(duration, len(waveform) * hop_sec),
            "sentences": sentences,
            "sentencesOrig": copy.deepcopy(sentences),
            "notes": notes,
            "f0Orig": {"hopSec": hop_sec, "hz": f0_hz},
            "f0Fixed": {"hopSec": hop_sec, "hz": list(f0_hz)},
            "waveform": waveform,
            "mel": mel_payload,
            "analyzed": False,
            "issues": [],
            "pipeline": "audio",
        })
        song.pop("sentencesFixed", None)
        song.pop("melFixed", None)
        try:
            prof = self.get_music_profile(song, rebuild=True)
            chords_path = work_dir / "chords.json"
            if not chords_path.is_file():
                bg_loaded = json.loads(beat_grid_path.read_text(encoding="utf-8")) if beat_grid_path.is_file() else None
                init_chords = arrange_mod.init_chords_from_profile(prof, bg_loaded, float(song["duration"]))
                chords_path.write_text(json.dumps(init_chords, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except (ProcessCancelled, _JobCancelled):
            raise
        except Exception as exc:
            print(f"[studio] music_profile / chords init skipped: {exc}", flush=True)
        self._save_song(song)

        status = "特征提取完成"
        if self.ops.extract_f0_notes is _default_extract_f0_notes and not (work_dir / "structure.json").exists():
            job.update(progress=96, message="识别歌曲结构与伴奏切点…")
            try:
                track = structure.analyze(song, canon_wav, self._load_beat_grid(song), self.default_gpu)
                if not job.get("cancelled"):
                    structure.commit(work_dir, track, None)
            except (ProcessCancelled, _JobCancelled):
                raise
            except Exception as exc:
                print(f"[studio] structure skipped: {exc}", flush=True)
                status += "，结构识别未完成，可在伴奏编辑中重试"
        if job.get("cancelled"):
            raise _JobCancelled()
        job.update(status="done", stage="ready", progress=100, message=status)

    def _do_analyze(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        vocals_wav = self.orig_vocals_path(song)
        detect_mode = str(job.get("detect_mode") or "algorithm")

        job["stage"] = "analyze"
        job["progress"] = 35
        job["message"] = "检测音高、节奏、技巧与音质标注…"
        bpm_in = song.get("bpm") if song.get("bpm_user_set") else None
        issues, bpm_used = self.ops.detect_issues(
            vocals_wav,
            work_dir,
            song.get("sentencesOrig") or song.get("sentences") or [],
            bpm_in,
            detect_mode,
            self.default_gpu,
        )
        song["issues"] = issues
        song["analyzed"] = True
        if not song.get("bpm_user_set") and bpm_used:
            song["bpm"] = bpm_used
        try:
            self.get_music_profile(song, rebuild=True)
        except (ProcessCancelled, _JobCancelled):
            raise
        except Exception as exc:
            print(f"[studio] music_profile rebuild on analyze skipped: {exc}", flush=True)
        self._save_song(song)

        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = f"检出 {len(issues)} 处标注"

    def _prepare_rhythm_fixes(self, song, issues, current_sentences):
        """验证检测时的拍点，并将选中起音和目标一起映射到当前音频时间轴。"""
        selected = [i for i, x in enumerate(issues) if x.get("fixed")
                    and (x.get("meta") or {}).get("rhythm_source") == "beat_this_dbn"]
        if not selected:
            return issues
        beats = (self._load_beat_grid(song) or {}).get("beats") or []
        mapped = _word_time_mapper(song, current_sentences)
        result = list(issues)
        for idx in selected:
            issue = issues[idx]
            meta = issue["meta"]
            k = meta["beat_index"]
            if beats[k:k+2] != meta["beat_interval"]:
                raise RuntimeError("节拍网格已变化，请重新检测后再修复抢拍或拖拍")
            result[idx] = dict(issue, start=mapped(issue["start"]), end=mapped(issue["end"]),
                               meta=dict(meta, target_start=mapped(meta["target_start"]),
                                         target_end=mapped(meta["target_end"])))
        return result

    def _do_fix(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        issue_ids = list(job.get("issue_ids") or [])
        revert = bool(job.get("revert"))
        if not issue_ids:
            raise RuntimeError("没有指定要修复的问题")

        issues = copy.deepcopy(song.get("issues") or [])
        by_id = {str(x["id"]): x for x in issues}
        missing = [iid for iid in issue_ids if iid not in by_id]
        if missing:
            raise RuntimeError(f"找不到问题：{', '.join(missing)}")
        newly_selected: List[str] = []
        for iid in issue_ids:
            was_fixed = bool(by_id[iid].get("fixed"))
            if not revert and not was_fixed:
                newly_selected.append(iid)
            by_id[iid]["fixed"] = not revert

        job["stage"] = "fix"
        job["progress"] = 35
        job["message"] = "撤销所选修复…" if revert else "执行歌声美化修复…"
        has_active_edit = (work_dir / "vocals_fixed.wav").is_file()
        incremental = (not revert) and has_active_edit and bool(newly_selected)
        if incremental:
            # 增量修复：基于当前激活干声，仅施加本次新勾选的问题，避免覆盖之前的改词/旋律/技巧/伸缩
            vocals_wav = self.active_vocals_path(song)
            base_sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []
        else:
            vocals_wav = self.orig_vocals_path(song)
            base_sents = song.get("sentencesOrig") or song.get("sentences") or []
        res = self._step_apply_beautify_fix(
            song,
            vocals_wav=vocals_wav,
            work_dir=work_dir,
            issues=issues,
            newly_selected=newly_selected,
            revert=revert,
            base_sents=base_sents,
            incremental=incremental,
        )

        song["issues"] = issues
        fixed_ids = sorted(str(x["id"]) for x in issues if x.get("fixed"))
        type_counts: Dict[str, int] = {}
        for x in issues:
            if x.get("fixed"):
                t = str(x.get("type") or x.get("category") or "unknown")
                type_counts[t] = type_counts.get(t, 0) + 1

        fix_regions = res.get("regions") or []
        span_tag = ""
        if fix_regions:
            lo = min(float(r[0]) for r in fix_regions)
            hi = max(float(r[1]) for r in fix_regions)
            span_tag = f"{lo:.1f}–{hi:.1f}s"
        if revert:
            summary = f"撤销修复（剩 {len(fixed_ids)} 处{f' · {span_tag}' if span_tag else ''}）"
        else:
            summary = f"歌声美化修复 {len(fixed_ids)} 处{f'（{span_tag}）' if span_tag else ''}"
        job["progress"] = 82
        job["message"] = "保存版本快照…"
        self._finalize_version(
            song,
            job,
            operation="unfix" if revert else "fix",
            summary=summary,
            edited_vocals=Path(res["audio_fixed"]),
            f0_fixed_path=Path(res["f0_fixed"]) if res.get("f0_fixed") else None,
            sentences_fixed=res.get("sentences_fixed"),
            regions=fix_regions,
            issue_ids=fixed_ids,
            type_counts=type_counts,
        )

        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = summary

    def _do_technique(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        cfg = dict(job.get("technique_cfg") or {})
        start = float(cfg["start"])
        end = float(cfg["end"])
        technique = str(cfg["technique"]).strip().lower()
        mode = cfg.get("mode")
        strength = float(cfg.get("strength", 0.65))
        rate_hz = float(cfg.get("rate_hz", 5.4))
        semitones = float(cfg.get("semitones", 1.8))
        label = beautify.technique_label(technique, mode)

        # 基于当前激活人声轨做增量叠加，保留此前编辑/美化结果
        active_vocals = self.active_vocals_path(song)
        f0_cand = self._current_f0_path(work_dir)

        job["stage"] = "fix"
        job["progress"] = 25
        job["message"] = f"正在对 {start:.2f}–{end:.2f}s 执行「{label}」…"

        res, label = self._step_apply_technique(
            vocals_wav=active_vocals,
            work_dir=work_dir,
            start=start,
            end=end,
            cfg=cfg,
            f0_path=f0_cand,
        )
        edited_vocals = Path(res["audio_fixed"])
        f0_fixed_path = Path(res["f0_fixed"])
        regions = res.get("regions") or [[round(start, 4), round(end, 4)]]
        summary = f"技巧：{label}（{start:.1f}–{end:.1f}s · {int(round(strength * 100))}%）"

        job["progress"] = 85
        job["message"] = "混音并保存新版本…"
        self._finalize_version(
            song,
            job,
            operation="technique",
            summary=summary,
            edited_vocals=edited_vocals,
            f0_fixed_path=f0_fixed_path if f0_fixed_path.is_file() else None,
            sentences_fixed=song.get("sentencesFixed"),
            regions=regions,
            type_counts={label: 1},
            extra_meta={
                "interval": [round(start, 4), round(end, 4)],
                "technique": technique,
                "mode": res.get("mode") or mode,
                "strength": round(strength, 3),
                "rate_hz": round(rate_hz, 2),
                "semitones": round(semitones, 2),
            },
        )
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = summary

    def _do_stretch(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        cfg = dict(job.get("stretch_cfg") or {})
        start = float(cfg["start"])
        end = float(cfg["end"])
        delta_sec = float(cfg["delta_sec"])
        delta_beats = cfg.get("delta_beats")
        sync_accompaniment = bool(cfg.get("sync_accompaniment", True))
        protect_consonant = bool(cfg.get("protect_consonant", True))
        word_text = cfg.get("word_text")

        active_vocals = self.active_vocals_path(song)
        active_accomp = self.accompaniment_path(song) if sync_accompaniment else None
        f0_cand = self._current_f0_path(work_dir)
        base_sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []

        target_label = f"「{word_text}」" if word_text else f"{start:.2f}–{end:.2f}s"
        beats_label = f"{float(delta_beats):+.2g} 拍" if delta_beats is not None else f"{delta_sec:+.2f}s"
        job["stage"] = "fix"
        job["progress"] = 30
        job["message"] = f"正在对 {target_label} 执行 WSOLA 节拍伸缩（{beats_label}）…"

        res = self._step_apply_stretch(
            vocals_wav=active_vocals,
            work_dir=work_dir,
            start=start,
            end=end,
            delta_sec=delta_sec,
            accompaniment_wav=active_accomp,
            sync_accompaniment=sync_accompaniment,
            protect_consonant=protect_consonant,
            f0_path=f0_cand,
            sentences=base_sents,
        )
        edited_vocals = Path(res["audio_fixed"])
        stretched_accomp = Path(res["accompaniment_fixed"]) if res.get("accompaniment_fixed") else None
        f0_fixed_path = Path(res["f0_fixed"]) if res.get("f0_fixed") else None
        regions = res.get("regions") or [[round(start, 4), round(end + delta_sec, 4)]]
        sentences_fixed = res.get("sentences_fixed") or song.get("sentencesFixed")
        if res.get("duration"):
            song["duration"] = float(res["duration"])

        acc_tag = "含伴奏同步" if stretched_accomp is not None else "仅人声"
        word_prefix = f"「{word_text}」" if word_text else ""
        summary = f"节拍伸缩：{word_prefix}{beats_label}（{start:.1f}–{end:.1f}s · {delta_sec:+.2f}s · {acc_tag}）"

        job["progress"] = 82
        job["message"] = "混音并保存新版本…"
        self._finalize_version(
            song,
            job,
            operation="stretch",
            summary=summary,
            edited_vocals=edited_vocals,
            accompaniment_wav=stretched_accomp,
            f0_fixed_path=f0_fixed_path if (f0_fixed_path and f0_fixed_path.is_file()) else None,
            sentences_fixed=sentences_fixed,
            regions=regions,
            type_counts={"节拍伸缩": 1},
            extra_meta={
                "interval": [round(start, 4), round(end, 4)],
                "delta_sec": round(delta_sec, 4),
                "delta_beats": delta_beats,
                "sync_accompaniment": bool(stretched_accomp is not None),
                "protect_consonant": protect_consonant,
                "word_text": word_text,
            },
        )
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = summary

    def _do_agent_action(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        plan = job["plan"]
        action = str(plan.get("action") or "")

        if action in ("recipe", "multi"):
            self._do_multi_plan(job, song, plan)
            return

        if action == "beautify":
            cfg = plan.get("beautify") or {}
            cat = str(cfg.get("category") or "all")
            revert = bool(cfg.get("revert"))
            explicit_ids = cfg.get("issue_ids")
            interval = plan.get("interval")
            issues = song.get("issues") or []
            if explicit_ids:
                target_ids = list(explicit_ids)
            else:
                target_ids = []
                for iss in issues:
                    if cat != "all" and str(iss.get("category") or "") != cat:
                        continue
                    if interval is not None:
                        a, b = float(interval[0]), float(interval[1])
                        if float(iss.get("end", 0.0)) < a or float(iss.get("start", 0.0)) > b:
                            continue
                    if revert and not iss.get("fixed"):
                        continue
                    if (not revert) and iss.get("fixed"):
                        continue
                    target_ids.append(str(iss["id"]))
            if not target_ids:
                raise RuntimeError("没有符合条件的可修复问题")
            job["issue_ids"] = target_ids
            job["revert"] = revert
            self._do_fix(job)
            return

        if action == "technique":
            tech_cfg = dict(plan.get("technique") or {})
            interval = plan.get("interval")
            if not interval or len(interval) != 2:
                raise RuntimeError("缺少技巧处理区间 [start, end]")
            job["technique_cfg"] = {
                "start": float(interval[0]),
                "end": float(interval[1]),
                "technique": str(tech_cfg.get("technique") or "vibrato"),
                "mode": tech_cfg.get("mode"),
                "strength": float(tech_cfg.get("strength", 0.65)),
                "rate_hz": float(tech_cfg.get("rate_hz", 5.4)),
                "semitones": float(tech_cfg.get("semitones", 1.8)),
            }
            self._do_technique(job)
            return

        if action == "stretch":
            st_cfg = dict(plan.get("stretch") or {})
            interval = plan.get("interval")
            if not interval or len(interval) != 2:
                raise RuntimeError("缺少节拍伸缩区间 [start, end]")
            bpm = float(song.get("bpm") or 120.0)
            delta_beats = st_cfg.get("delta_beats")
            delta_sec = st_cfg.get("delta_sec")
            if delta_sec is None and delta_beats is not None:
                delta_sec = float(delta_beats) * (60.0 / max(30.0, bpm))
            if delta_sec is None:
                raise RuntimeError("缺少节拍伸缩变化量（delta_beats 或 delta_sec）")
            job["stretch_cfg"] = {
                "start": float(interval[0]),
                "end": float(interval[1]),
                "delta_sec": float(delta_sec),
                "delta_beats": float(delta_beats) if delta_beats is not None else None,
                "sync_accompaniment": bool(st_cfg.get("sync_accompaniment", True)),
                "protect_consonant": bool(st_cfg.get("protect_consonant", True)),
                "word_text": st_cfg.get("word_text"),
            }
            self._do_stretch(job)
            return

        if action == "separate":
            job["stage"] = "align"
            job["progress"] = 28
            job["message"] = "多轨分离（人声 + 鼓/贝斯/吉他/钢琴/其他）…"
            stems_dir = work_dir / "stems"
            stems_map = self.ops.separate_stems(Path(song["wav_path"]), stems_dir, self.default_gpu)
            if not stems_map:
                raise RuntimeError("分离环境未就绪或未生成分轨文件")
            if "vocals" in stems_map:
                song["vocals_path"] = str(stems_map["vocals"])
            if "accompaniment" in stems_map:
                song["accompaniment_path"] = str(stems_map["accompaniment"])
            non_vocal = {k: p for k, p in stems_map.items() if k.lower() not in ("vocals", "vocal")}
            if non_vocal:
                job["progress"] = 68
                job["message"] = f"提取 {len(non_vocal)} 条非人声分轨 MIDI…"
                try:
                    self.ops.transcribe_stems_midi(non_vocal, stems_dir, self.default_gpu)
                except (ProcessCancelled, _JobCancelled):
                    raise
                except Exception as exc:
                    print(f"[studio] agent separate stem midi skipped: {exc}", flush=True)
            song["stems"] = self._build_stems_meta(song_id, stems_map)
            try:
                self.get_music_profile(song, rebuild=True)
            except (ProcessCancelled, _JobCancelled):
                raise
            except Exception as exc:
                print(f"[studio] music_profile rebuild on separate skipped: {exc}", flush=True)
            self._save_song(song)
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = f"多轨分离与 MIDI 提取完成（{len(song['stems'])} 条音轨）"
            return

        if action == "mix":
            mix_cfg = plan.get("mix") or {}
            accomp = self.accompaniment_path(song)
            if accomp is None:
                raise RuntimeError("当前歌曲没有伴奏分轨，无法混音（可先说「分离人声和伴奏」）")
            vg = float(mix_cfg.get("vocal_gain") or 0.0)
            ag = float(mix_cfg.get("accomp_gain") or 0.0)
            self.set_mix_params(song_id, vg, ag)
            job["stage"] = "fix"
            job["progress"] = 45
            job["message"] = f"按人声 {vg:+.1f}dB / 伴奏 {ag:+.1f}dB 导出混音…"
            exported = self.export_mix(song_id, vocal_gain=vg, accomp_gain=ag)
            summary = f"混音（人声 {vg:+.1f}dB / 伴奏 {ag:+.1f}dB）"
            self._finalize_version(
                song,
                job,
                operation="mix",
                summary=summary,
                edited_vocals=self.active_vocals_path(song),
                f0_fixed_path=(work_dir / "f0_fixed.npy") if (work_dir / "f0_fixed.npy").is_file() else (work_dir / "f0_orig.npy"),
                audio_override=exported,
                extra_meta={"mode": "stems", "vocal_gain": vg, "accomp_gain": ag},
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
            return

        if action == "midi":
            self._do_midi_edit(job, song, plan)
            return

        if action == "arrange_chords":
            cfg = dict(plan.get("arrange_chords") or {})
            mode = str(cfg.get("mode") or "harmonize")
            if mode == "edit":
                edits = list(cfg.get("segments") or [])
                saved = self._apply_partial_chord_edits(song_id, edits)
                job["status"] = "done"
                job["stage"] = "ready"
                job["progress"] = 100
                job["message"] = f"已更新和弦轨（修改 {len(edits)} 段，共 {len(saved.get('segments') or [])} 段）"
                return
            job["arrange_cfg"] = {
                "chord_style": str(cfg.get("chord_style") or "POP_STANDARD"),
                "chords_per_bar": int(cfg.get("chords_per_bar") or 1),
                "key": "auto",
                "mode": "major",
            }
            self._do_arrange_harmonize(job)
            return

        if action == "arrange_generate":
            cfg = dict(plan.get("arrange_generate") or {})
            chord_edits = list(cfg.get("chord_edits") or [])
            if chord_edits:
                self._apply_partial_chord_edits(song_id, chord_edits)
            interval = plan.get("interval")
            job["arrange_cfg"] = {
                "prompt": str(cfg.get("prompt") or cfg.get("preset") or "pop_ballad"),
                "start": float(interval[0]) if interval and len(interval) == 2 else None,
                "end": float(interval[1]) if interval and len(interval) == 2 else None,
                "use_prefix_context": bool(cfg.get("use_prefix", True)),
                "snap_to_bars": bool(cfg.get("snap_to_bars", True)),
                "seed": int(cfg.get("seed") or 42),
            }
            self._do_arrange_generate(job)
            return

        if action == "arrange_restyle":
            cfg = dict(plan.get("arrange_restyle") or {})
            interval = plan.get("interval")
            job["arrange_cfg"] = {
                "prompt": str(cfg.get("prompt") or cfg.get("preset") or "cinematic_strings"),
                "model": str(cfg.get("model") or "medium"),
                "noise_level": float(cfg.get("noise_level", 0.45)),
                "start": float(interval[0]) if interval and len(interval) == 2 else None,
                "end": float(interval[1]) if interval and len(interval) == 2 else None,
                "snap_to_bars": bool(cfg.get("snap_to_bars", True)),
                "seed": int(cfg.get("seed") or 42),
            }
            self._do_arrange_restyle(job)
            return

        if action in ("lyric", "melody"):
            interval = plan.get("interval")
            if not interval or len(interval) != 2:
                raise RuntimeError("缺少编辑区间 [start, end]")
            start, end = float(interval[0]), float(interval[1])
            active_vocals = self.active_vocals_path(song)
            tmp_dir = work_dir / f".edit_{uuid.uuid4().hex[:8]}"

            try:
                job["stage"] = "fix"
                job["progress"] = 30
                if action == "lyric":
                    lyr = plan["lyric"]
                    gen_lines = list(lyr["gen"])
                    ref_lines = list(lyr["ref"])
                    job["message"] = f"改词合成（{start:.2f}–{end:.2f}s）…"
                    edited_vocals = self.ops.edit_lyric(
                        active_vocals, start, end, ref_lines, gen_lines, tmp_dir, self.default_gpu
                    )
                    preview = " / ".join(gen_lines)
                    summary = f"改词：{preview[:22]}{'…' if len(preview) > 22 else ''}（{start:.1f}–{end:.1f}s）"
                    base_sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []
                    sentences_fixed = _rewrite_sentences_for_lyric_edit(base_sents, start, end, gen_lines)
                    extra_meta = {"interval": [start, end], "ref": ref_lines, "gen": gen_lines}
                else:
                    mel_cfg = dict(plan["melody"] or {})
                    mode = str(mel_cfg["mode"])
                    req_backend = str(mel_cfg.get("backend") or pipeline.default_melody_backend(mode)).strip().lower()
                    f0_cand = work_dir / "f0_fixed.npy"
                    if not f0_cand.is_file():
                        f0_cand = work_dir / "f0_orig.npy"
                    mel_call_cfg = dict(mel_cfg)
                    if f0_cand.is_file():
                        mel_call_cfg["_f0_path"] = str(f0_cand)
                    job["message"] = f"改旋律合成（{mode} · {start:.2f}–{end:.2f}s）…"
                    edited_vocals = self.ops.edit_melody(
                        active_vocals, start, end, mel_call_cfg, tmp_dir, self.default_gpu
                    )
                    mel_meta: Dict[str, Any] = {}
                    meta_file = tmp_dir / "melody_meta.json"
                    if meta_file.is_file():
                        try:
                            mel_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        except Exception:
                            mel_meta = {}
                    used_backend = str(mel_meta.get("backend") or req_backend)
                    span_str = f"（{start:.1f}–{end:.1f}s）"
                    if mode == "transpose":
                        summary = f"改旋律：移调 {int(mel_cfg['transpose']):+d} 半音{span_str}"
                    elif mode == "invert":
                        summary = f"改旋律：轮廓反转{span_str}"
                    elif mode == "retrograde":
                        summary = f"改旋律：音高倒序{span_str}"
                    else:
                        summary = f"改旋律：指定 {len(mel_cfg.get('notes') or [])} 个音符{span_str}"
                    sentences_fixed = song.get("sentencesFixed")
                    extra_meta = {
                        "interval": [start, end],
                        "melody": mel_cfg,
                        "backend": used_backend,
                    }

                # 若 HiFiGAN 已经产出了精确的 f0_fixed.npy 直接复用，省去整曲 RMVPE 重提
                job["progress"] = 72
                job["message"] = "更新修改后 F0 与频谱…"
                f0_fixed_path = work_dir / "f0_fixed.npy"
                reused_f0 = False
                if action == "melody":
                    cand_f0 = mel_meta.get("f0_fixed")
                    if cand_f0 and Path(cand_f0).is_file():
                        shutil.copy2(Path(cand_f0), f0_fixed_path)
                        reused_f0 = True
                if not reused_f0:
                    try:
                        f0_tmp_dir = tmp_dir / "f0_re"
                        f0_res = self.ops.extract_f0_notes(edited_vocals, f0_tmp_dir, self.default_gpu)
                        if f0_res.get("f0"):
                            np.save(f0_fixed_path, np.asarray(f0_res["f0"], dtype=np.float32))
                    except (ProcessCancelled, _JobCancelled):
                        raise
                    except Exception as exc:
                        print(f"[studio] f0 refresh fallback: {exc}", flush=True)
                        if not f0_fixed_path.is_file() and (work_dir / "f0_orig.npy").is_file():
                            shutil.copy2(work_dir / "f0_orig.npy", f0_fixed_path)

                job["progress"] = 88
                job["message"] = "混音并保存新版本…"
                self._finalize_version(
                    song,
                    job,
                    operation=action,
                    summary=summary,
                    edited_vocals=edited_vocals,
                    f0_fixed_path=f0_fixed_path if f0_fixed_path.is_file() else None,
                    sentences_fixed=sentences_fixed,
                    regions=[[start, end]],
                    extra_meta=extra_meta,
                )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
            return

        raise RuntimeError(f"不支持的后台执行动作：{action!r}")

    def _do_multi_plan(self, job: Dict[str, Any], song: Dict[str, Any], plan: Dict[str, Any]) -> None:
        """在独立临时沙箱里串行执行多步计划（或配方展开步骤），全成功后一次性发布版本快照。"""
        song_id = song["id"]
        work_dir = Path(song["work_dir"])
        action = str(plan.get("action") or "multi")
        steps = list(plan.get("steps") or [])
        if not steps:
            raise RuntimeError("复合计划没有任何可执行步骤")

        stage_dir = work_dir / f".multi_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)

        cur_vocals = self.active_vocals_path(song)
        cur_accomp = self.accompaniment_path(song)
        f0_cand = work_dir / "f0_fixed.npy"
        if not f0_cand.is_file():
            f0_cand = work_dir / "f0_orig.npy"
        cur_f0: Optional[Path] = f0_cand if f0_cand.is_file() else None
        cur_sents: Optional[List[Dict[str, Any]]] = copy.deepcopy(
            song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences")
        )
        sents_changed = False
        cur_issues = copy.deepcopy(song.get("issues") or [])
        issues_changed = False
        cur_duration = float(song.get("duration") or 0.0)
        duration_changed = False
        accomp_changed = False
        cur_fixed_stems: Optional[Path] = (work_dir / "fixed_stems") if (work_dir / "fixed_stems").is_dir() else None
        fixed_stems_changed = False

        all_regions: List[Sequence[float]] = []
        step_summaries: List[str] = []
        type_counts: Dict[str, int] = {}
        mix_override: Optional[Tuple[float, float]] = None
        pending_stem_midis: List[Tuple[str, List[Dict[str, Any]], str]] = []

        try:
            n_steps = len(steps)
            for idx, step in enumerate(steps):
                if job.get("cancelled"):
                    raise _JobCancelled()
                act = str(step.get("action") or "")
                label = str(step.get("label") or act or f"步骤 {idx + 1}")
                job["stage"] = "fix"
                job["progress"] = 10 + int(75 * idx / max(1, n_steps))
                job["message"] = f"执行第 {idx + 1}/{n_steps} 步：{label}…"

                step_dir = stage_dir / f"step_{idx:02d}"
                step_dir.mkdir(parents=True, exist_ok=True)

                if act == "technique":
                    cfg = dict(step.get("technique") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    tech = str(cfg["technique"]).strip().lower()
                    mode = cfg.get("mode")
                    res = self.ops.apply_technique(
                        cur_vocals,
                        step_dir,
                        start=s,
                        end=e,
                        technique=tech,
                        mode=mode,
                        strength=float(cfg.get("strength", 0.65)),
                        rate_hz=float(cfg.get("rate_hz", 5.4)),
                        semitones=float(cfg.get("semitones", 1.8)),
                        f0_path=cur_f0 if (cur_f0 and cur_f0.is_file()) else None,
                        gpu=self.default_gpu,
                    )
                    cur_vocals = Path(res["audio_fixed"])
                    if res.get("f0_fixed") and Path(res["f0_fixed"]).is_file():
                        cur_f0 = Path(res["f0_fixed"])
                    all_regions.extend(res.get("regions") or [[round(s, 4), round(e, 4)]])
                    t_label = beautify.technique_label(tech, mode)
                    type_counts[t_label] = type_counts.get(t_label, 0) + 1
                    step_summaries.append(label)

                elif act == "melody":
                    mel_cfg = dict(step.get("melody") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    if cur_f0 is not None and cur_f0.is_file():
                        mel_cfg["_f0_path"] = str(cur_f0)
                    cur_vocals = self.ops.edit_melody(
                        cur_vocals, s, e, mel_cfg, step_dir, self.default_gpu
                    )
                    reused = False
                    meta_file = step_dir / "melody_meta.json"
                    if meta_file.is_file():
                        try:
                            mel_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                            cand_f0 = mel_meta.get("f0_fixed")
                            if cand_f0 and Path(cand_f0).is_file():
                                cur_f0 = Path(cand_f0)
                                reused = True
                        except Exception as exc:
                            logger.debug("读取多步 melody_meta.json 失败：%s", exc)
                    if not reused:
                        try:
                            f0_res = self.ops.extract_f0_notes(cur_vocals, step_dir / "f0_re", self.default_gpu)
                            if f0_res.get("f0"):
                                next_f0 = step_dir / "f0_re.npy"
                                np.save(next_f0, np.asarray(f0_res["f0"], dtype=np.float32))
                                cur_f0 = next_f0
                        except (ProcessCancelled, _JobCancelled):
                            raise
                        except Exception as exc:
                            print(f"[studio] multi melody f0 refresh skipped: {exc}", flush=True)
                    all_regions.append([round(s, 4), round(e, 4)])
                    type_counts["改旋律"] = type_counts.get("改旋律", 0) + 1
                    step_summaries.append(label)

                elif act == "lyric":
                    lyr = dict(step.get("lyric") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    gen_lines = list(lyr["gen"])
                    ref_lines = list(lyr["ref"])
                    cur_vocals = self.ops.edit_lyric(
                        cur_vocals, s, e, ref_lines, gen_lines, step_dir, self.default_gpu
                    )
                    cur_sents = _rewrite_sentences_for_lyric_edit(cur_sents or [], s, e, gen_lines)
                    sents_changed = True
                    try:
                        f0_res = self.ops.extract_f0_notes(cur_vocals, step_dir / "f0_re", self.default_gpu)
                        if f0_res.get("f0"):
                            next_f0 = step_dir / "f0_re.npy"
                            np.save(next_f0, np.asarray(f0_res["f0"], dtype=np.float32))
                            cur_f0 = next_f0
                    except (ProcessCancelled, _JobCancelled):
                        raise
                    except Exception as exc:
                        print(f"[studio] multi lyric f0 refresh skipped: {exc}", flush=True)
                    all_regions.append([round(s, 4), round(e, 4)])
                    type_counts["改词"] = type_counts.get("改词", 0) + 1
                    step_summaries.append(label)

                elif act == "stretch":
                    st_cfg = dict(step.get("stretch") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    bpm = float(song.get("bpm") or 120.0)
                    delta_beats = st_cfg.get("delta_beats")
                    delta_sec = st_cfg.get("delta_sec")
                    if delta_sec is None and delta_beats is not None:
                        delta_sec = float(delta_beats) * (60.0 / max(30.0, bpm))
                    if delta_sec is None:
                        raise RuntimeError("缺少节拍伸缩变化量（delta_beats 或 delta_sec）")
                    res = self.ops.apply_stretch(
                        cur_vocals,
                        step_dir,
                        start=s,
                        end=e,
                        delta_sec=float(delta_sec),
                        accompaniment_wav=cur_accomp,
                        sync_accompaniment=bool(st_cfg.get("sync_accompaniment", True)),
                        protect_consonant=bool(st_cfg.get("protect_consonant", True)),
                        f0_path=cur_f0 if (cur_f0 and cur_f0.is_file()) else None,
                        sentences=cur_sents or [],
                    )
                    cur_vocals = Path(res["audio_fixed"])
                    if res.get("accompaniment_fixed"):
                        cur_accomp = Path(res["accompaniment_fixed"])
                        accomp_changed = True
                    if res.get("f0_fixed") and Path(res["f0_fixed"]).is_file():
                        cur_f0 = Path(res["f0_fixed"])
                    if res.get("sentences_fixed"):
                        cur_sents = res["sentences_fixed"]
                        sents_changed = True
                    if res.get("duration"):
                        cur_duration = float(res["duration"])
                        duration_changed = True
                    all_regions.extend(res.get("regions") or [[round(s, 4), round(e + float(delta_sec), 4)]])
                    type_counts["节拍伸缩"] = type_counts.get("节拍伸缩", 0) + 1
                    step_summaries.append(label)

                elif act == "beautify":
                    b_cfg = dict(step.get("beautify") or {})
                    cat = str(b_cfg.get("category") or "all")
                    revert = bool(b_cfg.get("revert"))
                    explicit_ids = b_cfg.get("issue_ids")
                    iv = step.get("interval")
                    by_id = {str(x["id"]): x for x in cur_issues}
                    if explicit_ids:
                        target_ids = [str(iid) for iid in explicit_ids if str(iid) in by_id]
                    else:
                        target_ids = []
                        for iss in cur_issues:
                            if cat != "all" and str(iss.get("category") or "") != cat:
                                continue
                            if iv is not None:
                                a, b = float(iv[0]), float(iv[1])
                                if float(iss.get("end", 0.0)) < a or float(iss.get("start", 0.0)) > b:
                                    continue
                            if revert and not iss.get("fixed"):
                                continue
                            if (not revert) and iss.get("fixed"):
                                continue
                            target_ids.append(str(iss["id"]))
                    if not target_ids:
                        raise RuntimeError("没有符合条件的可修复问题")

                    newly_selected: List[str] = []
                    for iid in target_ids:
                        was_fixed = bool(by_id[iid].get("fixed"))
                        if (not revert) and (not was_fixed):
                            newly_selected.append(iid)
                        by_id[iid]["fixed"] = not revert
                    if not revert and not newly_selected:
                        raise RuntimeError("选中范围内的问题均已修复")

                    if cur_f0 is not None and cur_f0.is_file():
                        shutil.copy2(cur_f0, step_dir / "f0_orig.npy")
                    if (work_dir / "detect_cache.json").is_file():
                        shutil.copy2(work_dir / "detect_cache.json", step_dir / "detect_cache.json")

                    if not revert:
                        new_set = set(newly_selected)
                        issues_for_worker = [dict(x, fixed=(str(x["id"]) in new_set)) for x in cur_issues]
                    else:
                        issues_for_worker = cur_issues

                    issues_for_worker = self._prepare_rhythm_fixes(song, issues_for_worker, cur_sents or [])
                    res = self.ops.apply_fix(
                        cur_vocals, step_dir, issues_for_worker, cur_sents or [], self.default_gpu
                    )
                    cur_vocals = Path(res["audio_fixed"])
                    if res.get("f0_fixed") and Path(res["f0_fixed"]).is_file():
                        cur_f0 = Path(res["f0_fixed"])
                    if res.get("sentences_fixed"):
                        cur_sents = res["sentences_fixed"]
                        sents_changed = True
                    issues_changed = True
                    all_regions.extend(res.get("regions") or [])
                    type_counts["美化修复"] = type_counts.get("美化修复", 0) + len(target_ids)
                    step_summaries.append(label)

                elif act == "mix":
                    mx = dict(step.get("mix") or {})
                    if cur_accomp is None:
                        raise RuntimeError("当前歌曲没有伴奏分轨，无法混音")
                    vg = float(mx.get("vocal_gain") or 0.0)
                    ag = float(mx.get("accomp_gain") or 0.0)
                    mix_override = (vg, ag)
                    type_counts["混音"] = type_counts.get("混音", 0) + 1
                    step_summaries.append(label)

                elif act == "midi":
                    midi_cfg = dict(step.get("midi") or {})
                    if cur_accomp is None:
                        raise RuntimeError("当前歌曲没有伴奏分轨，无法编辑伴奏 MIDI")
                    new_acc, midi_meta, resolved_notes, next_fixed_stems = self._run_midi_step(
                        song,
                        step_dir=step_dir,
                        cur_accomp=cur_accomp,
                        cur_fixed_stems=cur_fixed_stems,
                        midi_cfg=midi_cfg,
                        interval=step.get("interval"),
                    )
                    cur_accomp = new_acc
                    accomp_changed = True
                    if next_fixed_stems is not None:
                        cur_fixed_stems = next_fixed_stems
                        fixed_stems_changed = True
                    iv = step.get("interval")
                    if iv and len(iv) == 2:
                        all_regions.append([round(float(iv[0]), 4), round(float(iv[1]), 4)])
                    if midi_cfg.get("stem_id"):
                        pending_stem_midis.append(
                            (str(midi_cfg["stem_id"]), resolved_notes, midi_meta["instrument"])
                        )
                    type_counts["伴奏 MIDI"] = type_counts.get("伴奏 MIDI", 0) + 1
                    step_summaries.append(label)

                else:
                    raise RuntimeError(f"复合计划不支持的步骤类型：{act!r}")

            if job.get("cancelled"):
                raise _JobCancelled()

            job["progress"] = 88
            job["message"] = "混音并保存原子操作快照…"

            f0_commit = work_dir / "f0_fixed.npy"
            if cur_f0 is not None and cur_f0.is_file() and cur_f0.resolve() != f0_commit.resolve():
                shutil.copy2(cur_f0, f0_commit)

            audio_override: Optional[Path] = None
            if mix_override is not None and cur_accomp is not None:
                vg, ag = mix_override
                self.set_mix_params(song_id, vg, ag)
                audio_override = stage_dir / "mixed_override.wav"
                orig_mix = Path(song["wav_path"]) if song.get("wav_path") and Path(song["wav_path"]).is_file() else None
                self.ops.mix_stems(
                    self.orig_vocals_path(song),
                    cur_vocals,
                    cur_accomp,
                    audio_override,
                    mode="stems",
                    vocal_gain=vg,
                    accomp_gain=ag,
                    original_mix=orig_mix,
                )

            if issues_changed:
                song["issues"] = cur_issues
            if duration_changed:
                song["duration"] = cur_duration
            for sid_p, notes_p, inst_p in pending_stem_midis:
                try:
                    self.save_stem_midi(song_id, sid_p, notes_p, instrument=inst_p)
                except Exception as exc:
                    print(f"[studio] pending stem midi persist skipped: {exc}", flush=True)

            if action == "recipe" and plan.get("recipe"):
                rec = plan["recipe"]
                iv = plan.get("interval") or [0.0, 0.0]
                summary = f"配方：{rec['label']}（{float(iv[0]):.1f}–{float(iv[1]):.1f}s）"
            else:
                joined = " → ".join(step_summaries)
                span_tag = ""
                if all_regions:
                    lo = min(float(r[0]) for r in all_regions)
                    hi = max(float(r[1]) for r in all_regions)
                    span_tag = f" · {lo:.1f}–{hi:.1f}s"
                summary = f"复合编辑（{len(steps)} 步{span_tag}）：{joined[:56]}{'…' if len(joined) > 56 else ''}"

            fixed_ids = sorted(str(x["id"]) for x in (song.get("issues") or []) if x.get("fixed"))
            self._finalize_version(
                song,
                job,
                operation=action,
                summary=summary,
                edited_vocals=cur_vocals,
                accompaniment_wav=cur_accomp if accomp_changed else None,
                fixed_stems_dir=cur_fixed_stems if fixed_stems_changed else None,
                f0_fixed_path=f0_commit if f0_commit.is_file() else None,
                sentences_fixed=cur_sents if sents_changed else song.get("sentencesFixed"),
                regions=all_regions,
                issue_ids=fixed_ids,
                type_counts=type_counts,
                audio_override=audio_override,
                extra_meta={
                    "steps": steps,
                    "step_summaries": step_summaries,
                    "recipe": plan.get("recipe"),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

