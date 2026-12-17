"""工作台清唱配伴奏与 SA3 润色。仅替换 GPU 进程，运行实际的音频读写与发布。"""

import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from song_edit import arrange
from song_edit.gui.studio import StudioManager


def _run(directory, kind, region=True, bad_output=False):
    work = Path(directory) / "song"
    work.mkdir()
    sr = arrange.SR
    sr4 = sr * 4
    voice = np.sin(440 * 2 * np.pi * np.arange(sr4) / sr) * 0.1
    backing = np.column_stack([voice, -voice])
    if kind == "residual":
        backing *= 0.018
    if kind == "gap":
        backing[sr : sr * 3] = 0
    if kind == "instrumental":
        voice[:] = 0
    sf.write(work / "audio.wav", voice, sr, subtype="FLOAT")
    (work / "beat_grid.json").write_text('{"downbeats":[0,1,2,3,4]}')
    (work / "chords.json").write_text('{"segments":[]}')
    manager = StudioManager(data_dir=directory, default_gpu=0)

    song = {"id": "song", "work_dir": str(work), "duration": 4.0, "stems": []}
    manager.songs["song"] = song
    if kind != "absent":
        sf.write(work / "backing.wav", backing, sr, subtype="DOUBLE")
        song["accompaniment_path"] = str(work / "backing.wav")
    assert manager.get_arrange_state("song")["hasAccompaniment"] == (
        kind not in ("residual", "absent")
    )
    calls = []

    def worker(python, cmd, **kwargs):
        def arg(k):
            return cmd[cmd.index(k) + 1]

        assert "jazz" in arg("--prompt").lower()
        if python == arrange.ARRANGE_ENV_PYTHON:
            calls.append("generate")
            assert "--prefix-audio" not in cmd
            n = round((float(arg("--end")) - float(arg("--start"))) * sr)
            audio = np.full((n, 2), 0.1)
        else:
            calls.append("restyle")
            samples, _ = sf.read(arg("--input-wav"))
            assert len(samples) == (sr * 2 if region else sr4)
            assert arrange._rms(samples) > 0.025
            audio = np.full_like(samples, 0.0 if bad_output else 0.05)
        sf.write(arg("--out-wav"), audio, sr, subtype="FLOAT")
        return {}

    cfg = {"prompt": "jazz_lounge", "model": "medium"}
    if region:
        cfg.update(start=1.1, end=2.9, snap_to_bars=True)
    job = {"id": "demo", "song_id": "song", "arrange_cfg": cfg}
    with (
        patch.object(arrange, "_run_worker", worker),
        patch("song_edit.gui.studio.beautify.write_fixed_mel", return_value=None),
    ):
        manager._do_arrange_restyle(job)

    assert calls == (
        ["restyle"] if kind in ("normal", "instrumental") else ["generate", "restyle"]
    )
    assert job["status"] == "done"
    assert len(list((work / "repairs/runs").iterdir())) == 1
    out, _ = sf.read(work / "accompaniment_fixed.wav")
    assert out.shape == backing.shape and arrange._rms(out[sr : 3 * sr]) > 0.03
    if region:
        expected = backing if kind != "absent" else np.zeros_like(backing)
        assert np.array_equal(out[:sr], expected[:sr])
        assert np.array_equal(out[3 * sr :], expected[3 * sr :])
    assert manager.get_arrange_state("song")["hasAccompaniment"]


def test_route():
    for kind in ("absent", "residual", "gap", "normal", "instrumental"):
        with tempfile.TemporaryDirectory() as tmp:
            _run(tmp, kind)
    with tempfile.TemporaryDirectory() as tmp:
        _run(tmp, "residual", region=False)


def test_silent_result():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _run(tmp, "residual", bad_output=True)
        except arrange.ArrangeError as exc:
            assert "静音" in str(exc)
        else:
            raise AssertionError("SA3 返回静音时不应发布版本")
        assert not (Path(tmp) / "song/accompaniment_fixed.wav").exists()
        assert not list((Path(tmp) / "song/repairs/runs").glob("*"))


TESTS = [
    ("清唱、残音与局部空白先配器，已有伴奏直接润色", test_route),
    ("润色失败不发布中间版本", test_silent_result),
]

if __name__ == "__main__":
    for name, test in TESTS:
        test()
        print("✔", name)
