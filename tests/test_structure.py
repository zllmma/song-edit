"""CPU regression tests for E, the two timelines and guided continuation."""

import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from song_edit import structure
from song_edit.structure_rules import light, partition

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers.arrange_sag import WIN_SEC, structure_ids, structure_window


def test_fusion():
    a = [{"start": t, "label": "verse"} for t in (0, 12, 25, 38)]
    b = [
        {
            "start": 0,
            "label": "verse",
            "median": 60,
            "partner": 25.4,
            "similarity": 0.42,
        }
    ]
    assert [r["start"] for r in light(a, b, 50)] == [0, 25.4]
    assert [r["start"] for r in light(a, [], 50)] == [0, 38]
    assert partition([], np.ones(20), 10) == []
    assert partition([{"start": 0, "end": 5}], np.full(20, np.nan), 10) == []
    b.append(
        {
            "start": 25.4,
            "label": "verse",
            "median": 61,
            "partner": 0,
            "similarity": 0.42,
        }
    )
    a[0]["label"] = a[1]["label"] = "chorus"
    first = light(a, b, 50)[0]
    assert first["label"] == "verse" and first["confidence"] == "低"


def test_cut_points():
    rows = [
        {"start": 0},
        {"start": 10, "cue": 12.2},
        {"start": 20, "cue": 20.05},
        {"start": 25},
    ]
    structure.align(rows, 30, {"beats": [12.2, 20.1], "downbeats": [12.35, 21]})
    assert [r["editStart"] for r in rows] == [0, 12.35, 20.1, 25]
    assert [r["start"] for r in rows] == [0, 10, 20, 25]
    structure.align(rows, 30, None)
    assert [r["editStart"] for r in rows] == [0, 12.2, 20.05, 25]
    rows[1]["cue"] = 19
    structure.align(rows, 30, {"downbeats": [19]})
    assert rows[1]["editStart"] == 10


def test_guided_windows():
    parts = [
        {"start": 0, "label": "verse"},
        {"start": 30, "label": "chorus"},
        {"start": 55, "label": "inst"},
    ]
    assert structure_window([], 1, 40, 90) == 40
    assert structure_window(parts, 1, 40, 90) == 29
    assert structure_window(parts, 30, 36, 66) == 36
    ids = structure_ids(parts, 20)
    positions = 20 + np.arange(1024) * WIN_SEC / 1024
    assert (ids[positions < 30] == 6).all()
    assert (ids[(positions >= 30) & (positions < 55)] == 7).all()
    assert (ids[positions >= 55] == 4).all()
    assert not structure_ids([], 0).any()


def test_api():
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return
    from song_edit.gui.app import create_app

    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "example"
        work.mkdir()
        wav = work / "audio.wav"
        sf.write(wav, np.zeros(160000), 8000)
        app = create_app(data_dir=tmp)
        studio = app.state.studio
        studio.songs["example"] = {
            "id": "example",
            "work_dir": str(work),
            "wav_path": str(wav),
            "duration": 20,
        }
        url = "/api/songs/example/arrange/structure"
        raw = {
            "segments": [
                {"start": 0, "label": "verse"},
                {"start": 10, "label": "chorus"},
            ]
        }
        with (
            TestClient(app) as client,
            patch.object(structure.arrange, "_run_worker", return_value=raw),
        ):
            jid = client.post(url, json={}).json()["job_id"]
            for _ in range(100):
                if studio.jobs[jid]["status"] != "running":
                    break
                time.sleep(0.01)
            assert studio.jobs[jid]["status"] == "done"
            track = structure.read(work)
            assert track["mode"] == "audio"
            assert track["segments"][1]["confidence"] == "低"
            revision = track["revision"]
            edits = {"segments": track["segments"], "revision": revision}
            for start in (-1, 0, 20, 21):
                edits["segments"][1]["editStart"] = start
                assert client.put(url, json=edits).status_code in (400, 422)
                assert structure.read(work)["revision"] == revision
            edits["segments"][1].update(editStart=11, label="bridge")
            saved = client.put(url, json=edits)
            assert saved.status_code == 200, saved.text
            assert saved.json()["manual"]
            assert client.put(url, json=edits).status_code == 409
            assert structure.read(work)["segments"][1]["editStart"] == 11
            assert client.get("/api/songs/example").json()["sections"][1] == {
                "start": 10,
                "end": 20,
                "label": "bridge",
            }


def test_stretched_generation():
    from song_edit.gui.studio import StudioManager

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        studio = StudioManager(data_dir=work)
        studio.songs["s"] = {
            "id": "s",
            "work_dir": tmp,
            "wav_path": str(work / "orig.wav"),
            "sentencesOrig": [{"words": [{"start": 0, "end": 20}]}],
            "sentencesFixed": [{"words": [{"start": 0, "end": 22}]}],
        }
        (work / "beat_grid.json").write_text('{"beats":[]}')
        (work / "chords.json").write_text('{"segments":[]}')
        track = structure.commit(
            work,
            {
                "duration": 20,
                "segments": [
                    {"label": "verse", "start": 0, "editStart": 0},
                    {"label": "chorus", "start": 10, "editStart": 11},
                ],
            },
            None,
        )

        def fake_generate(vocal, grid, chords, out, **kwargs):
            sections = json.loads(chords.read_text())["sections"]
            assert len(sections) == 2 and abs(sections[1]["start"] - 12.1) < 1e-6
            assert kwargs["start_s"] == 12.1 and not kwargs["snap_to_bars"]
            return structure.arrange.ArrangeResult(out, "midi_sag", 22, 12.1, 20, 1)

        with (
            patch.object(
                structure.arrange, "generate_accompaniment_sag", fake_generate
            ),
            patch.object(studio, "_finalize_version"),
        ):
            studio._do_arrange_generate(
                {
                    "song_id": "s",
                    "arrange_cfg": {
                        "start": 12.1,
                        "end": 20,
                        "snap_to_bars": False,
                        "structure_revision": track["revision"],
                    },
                }
            )
        assert structure.read(work) == track
        assert "sections" not in json.loads((work / "chords.json").read_text())


TESTS = [
    ("stretch", test_stretched_generation),
    ("fusion", test_fusion),
    ("cuts", test_cut_points),
    ("windows", test_guided_windows),
    ("api", test_api),
]

if __name__ == "__main__":
    for _, test in TESTS:
        test()
