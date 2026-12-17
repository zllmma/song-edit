"""Beat This! 拍点检测、起音建议与 WSOLA 锚点回归，纯 CPU。"""
import json
import sys
import os
import subprocess
import soundfile as sf
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers.rhythm_grid import beat_targets, load_beats
from workers.beautify_worker import _beat_anchors
from song_edit.gui.studio import StudioManager, _arrange_timeline, _word_time_mapper, _map_chord_times


def _targets(starts, beats):
    notes = [dict(start_sec=t, end_sec=t + 0.19) for t in starts]
    return beat_targets(notes, np.array(beats))


def test_local_tempo():
    beats = [0.48, 1.4, 2.32, 3.12, 4.0]
    rows = _targets([0.1, .94, 1.1842, 1.6834, 2.32, 2.67, 3.12, 4.15], beats)
    assert [x["index"] for x in rows] == [1, 2, 3, 4, 5, 6]
    np.testing.assert_allclose([x["target"] for x in rows], [.94, 1.17, 1.63, 2.32, 2.72, 3.12])
    assert rows[2]["meta"]["beat_interval"] == [1.4, 2.32]


def test_triplets_and_free_time():
    beats = [.2, 1.1, 2, 2.9, 3.8]
    triplets = _targets([.2, .5, .8, 1.1, 1.4, 1.7], beats)
    assert len(triplets) == 6 and all(x["meta"]["subdivision"] == 3 for x in triplets)
    assert all(abs(x["target"] - x["start"]) < 1e-7 for x in triplets)
    assert not _targets([.39, 3.31], beats)
    assert not _targets([.30, .75, 1.2, 1.65], beats)
    assert not _targets([1.3, 1.7, 2.2], [0., .5, 1., 2.6, 3.1, 3.6])


def test_invalid_grid():
    with TemporaryDirectory() as d:
        path = Path(d) / "beat_grid.json"
        assert load_beats(path.parent, 4) is None
        for beats in [[], [1, 2], [2, 1, 3], [0, 1, 5], [0, 1, 1], [0, 1, None]]:
            path.write_text(json.dumps(dict(source="beat_this_dbn", beats=beats)))
            assert load_beats(path.parent, 4) is None
        path.write_text('{"source":"beat_this_dbn","beats":[0,1,2],"duration_s":4}')
        assert load_beats(path.parent, 5) is None
        assert load_beats(path.parent, 4).tolist() == [0, 1, 2]


def test_anchors():
    issues = [dict(start=1.25, meta={"target_start":1.2}),
              dict(start=1.5, meta={"target_start":1.55}),
              dict(start=4.45, meta={"target_start":4.5})]
    src, dst = _beat_anchors(issues, 5.0)
    assert all(np.diff(src) > 0) and all(np.diff(dst) > 0)
    np.testing.assert_allclose(np.interp([0, 1.25, 1.5, 3, 4.45, 5], src, dst),
                               [0, 1.2, 1.55, 3, 4.5, 5])


def test_stretch_and_stale():
    with TemporaryDirectory() as d:
        studio = StudioManager(data_dir=Path(d))
        grid = Path(d) / "beat_grid.json"
        grid.write_text('{"beats":[0,1,2]}')
        old = [{"words":[{"start":1., "end":2.}]}]
        new = [{"words":[{"start":1., "end":3.}]}]
        song = dict(work_dir=d, sentencesOrig=old)
        meta = dict(beat_index=1, beat_interval=[1,2], rhythm_source="beat_this_dbn",
                    target_start=1.25, target_end=1.6)
        issue = dict(fixed=True, start=1.3, end=1.6, meta=meta)
        out = studio._prepare_rhythm_fixes(song, [issue], new)[0]
        assert out["start"] == 1.6 and out["meta"]["target_start"] == 1.5
        assert issue["meta"]["target_start"] == 1.25
        tmp = Path(d) / "job"
        tmp.mkdir()
        chords = Path(d) / "chords.json"
        chords.write_text('{"segments":[{"start":1.25,"end":2.0}]}')
        song["sentencesFixed"] = new
        bg, ch = _arrange_timeline(song, tmp, grid, chords)
        assert json.loads(bg.read_text())["beats"] == [0, 1, 3]
        changed = json.loads(ch.read_text())
        assert changed["segments"][0] == {"start":1.5, "end":3.0}
        _map_chord_times(changed, _word_time_mapper(song, new, inverse=True))
        assert changed == json.loads(chords.read_text())
        assert json.loads(grid.read_text())["beats"] == [0, 1, 2]
        grid.write_text('{"beats":[0,1,2.2]}')
        try:
            studio._prepare_rhythm_fixes(song, [issue], new)
        except RuntimeError as exc:
            assert "重新检测" in str(exc)
        else:
            raise AssertionError("拍点已发生变化，旧标记不应继续用于修复")


def test_local_repair_audio():
    root = Path(__file__).resolve().parents[1]
    library = root / "libs/huawei_beautify_project"
    if not (library / "rhythm_wsola_core.py").is_file():
        print("未安装 WSOLA，跳过真实音频验证")
        return
    with TemporaryDirectory() as directory:
        work = Path(directory)
        sr = 44100
        wave = np.sin(np.arange(sr * 3) * 440 * 2 * np.pi / sr) * 0.15
        sf.write(work / "input.wav", np.column_stack([wave, -wave / 2]), sr, subtype="PCM_24")
        np.save(work / "f0_orig.npy", np.full(260, 440.0))
        rows = [dict(fixed=True, layer="time", category="rhythm", start=t, end=t+0.25,
                     meta=dict(rhythm_source="beat_this_dbn", target_start=t-0.05))
                for t in (0.55, 2.55)]
        (work / "issues.json").write_text(json.dumps(rows))
        (work / "sentences.json").write_text('[{"start":0.55,"end":2.8,"words":[]}]')
        subprocess.run([sys.executable, str(root / "workers/beautify_worker.py"), "fix",
                        "--wav", "input.wav", "--work-dir", ".", "--issues-json", "issues.json",
                        "--sentences-json", "sentences.json", "--out-json", "result.json"],
                       cwd=work, check=True, env={**os.environ, "HUAWEI_BEAUTIFY_ROOT":str(library)})
        result = json.loads((work / "result.json").read_text())
        assert len(result["regions"]) == 2
        assert result["sentences_fixed"][0]["start"] == 0.5
        before, _ = sf.read(work / "input.wav")
        after, _ = sf.read(work / "audio_fixed.wav")
        assert before.shape == after.shape
        assert np.array_equal(before[sr:2*sr], after[sr:2*sr])
        assert not np.array_equal(before, after)


TESTS = [(f.__name__, f) for f in (test_local_tempo, test_triplets_and_free_time, test_invalid_grid,
                                   test_anchors, test_stretch_and_stale, test_local_repair_audio)]

if __name__ == "__main__":
    for name, test in TESTS:
        test()
        print("✔", name)
