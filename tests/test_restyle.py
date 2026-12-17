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

    def split(source, folder, *, gpu):
        assert source.name == "accompaniment_fixed.wav"
        files = {}
        for inst in ("drums", "bass", "guitar", "piano", "other"):
            files[inst] = folder / f"{inst}.wav"
            shutil.copy2(source, files[inst])
        return files

    def transcribe(files, folder, gpu):
        assert set(files) == {
            "bass",
            "drums",
            "guitar",
            "piano",
            "other",
            "accompaniment",
        }
        for inst in files:
            (folder / f"{inst}.mid").write_bytes(b"new-midi")
            (folder / f"{inst}.midi.json").write_text(
                json.dumps({"stem_id": inst, "notes": []})
            )

    manager.ops.separate_instruments = split
    manager.ops.transcribe_stems_midi = transcribe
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
    rows = manager.song_summary_payload(song)["stems_fixed"]
    assert [s["kind"] for s in rows] == [
        "drums",
        "bass",
        "guitar",
        "piano",
        "other",
        "accompaniment",
    ]
    assert all(s["has_midi"] and s["updated"] for s in rows)
    for sid in ("piano", "accompaniment"):
        assert manager.get_stem_midi("song", sid, variant="fixed")["stem_id"] == sid
        assert (
            manager.stem_midi_download_path("song", sid, variant="fixed").read_bytes()
            == b"new-midi"
        )
    assert (
        manager.stem_file("song", "guitar", variant="fixed").read_bytes()
        == (work / "accompaniment_fixed.wav").read_bytes()
    )
    manager.reset_to_original("song")
    assert not (work / "fixed_stems").exists()
    manager.activate_version("song", job["repair_run_id"])
    assert manager.stem_file("song", "piano", variant="fixed").is_file()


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


def test_fixed_stem_history():
    with tempfile.TemporaryDirectory() as tmp:
        manager = StudioManager(data_dir=tmp, default_gpu=0)
        work = Path(tmp) / "case"
        orig = work / "stems"
        orig.mkdir(parents=True)
        for sid in ("vocals", "guitar", "accompaniment"):
            sf.write(orig / f"{sid}.wav", np.full(44100, 0.01), 44100)
            (orig / f"{sid}.midi.json").write_text('{"source":"original"}')
            (orig / f"{sid}.mid").write_bytes(b"original")
        song = {
            "id": "case",
            "work_dir": str(work),
            "duration": 1.0,
            "vocals_path": str(orig / "vocals.wav"),
            "accompaniment_path": str(orig / "accompaniment.wav"),
            "stems": manager._build_stems_meta(
                "case", {p.stem: p for p in orig.glob("*.wav")}
            ),
        }
        manager.songs["case"] = song
        backing = work / "new.wav"
        sf.write(backing, np.full(44100, 0.15), 44100)

        def publish(name):
            return manager._finalize_version(
                song,
                {"id": name},
                operation="arrange",
                summary=name,
                edited_vocals=orig / "vocals.wav",
                accompaniment_wav=backing,
            )["run_id"]

        def split(source, output, *, gpu):
            shutil.copy2(source, output / "guitar.wav")
            return {"guitar": output / "guitar.wav"}

        manager.ops.separate_instruments = split
        manager.ops.transcribe_stems_midi = lambda *args: {}
        first = publish("first")
        assert manager.get_stem_midi("case", "guitar", variant="fixed") is None
        assert (
            manager.stem_midi_download_path("case", "accompaniment", variant="fixed")
            is None
        )
        assert manager.get_stem_midi("case", "guitar")["source"] == "original"
        assert (
            manager.stem_file("case", "guitar", variant="fixed").read_bytes()
            == backing.read_bytes()
        )
        manager.ops.separate_instruments = lambda *args, **kwargs: {}
        second = publish("second")
        assert manager.stem_file("case", "guitar", variant="fixed") is None
        assert [
            item["id"] for item in manager.song_summary_payload(song)["stems_fixed"]
        ] == ["vocals", "accompaniment"]
        assert (
            manager.stem_file("case", "accompaniment", variant="fixed").read_bytes()
            == backing.read_bytes()
        )
        manager.activate_version("case", first)
        assert (
            manager.stem_file("case", "guitar", variant="fixed").read_bytes()
            == backing.read_bytes()
        )
        manager.activate_version("case", second)
        assert manager.stem_file("case", "guitar", variant="fixed") is None
        assert (
            manager.stem_file("case", "guitar", variant="orig") == orig / "guitar.wav"
        )


TESTS = [
    ("修复版本切换与分轨失败时不回退原曲 MIDI 或乐器轨", test_fixed_stem_history),
    ("清唱、残音与局部空白先配器，已有伴奏直接润色", test_route),
    ("润色失败不发布中间版本", test_silent_result),
]

if __name__ == "__main__":
    for name, test in TESTS:
        test()
        print("✔", name)
