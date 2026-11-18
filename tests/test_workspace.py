"""workspace.py 的单测：title 推断、run id 生成、缓存键、索引往返。

全部在临时目录里做，不碰真实的 outputs/。

    .venv/bin/python tests/test_workspace.py
"""
from __future__ import annotations

import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from song_edit import workspace as ws  # noqa: E402

TMP = Path("/data/local/tmp/song_edit_ws_test")


class sandbox:
    """把 workspace 的根目录临时指到 TMP。"""

    def __enter__(self):
        shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True, exist_ok=True)
        self._old = (ws.OUTPUTS, ws.INDEX)
        ws.OUTPUTS = TMP
        ws.INDEX = TMP / "index.jsonl"
        return TMP

    def __exit__(self, *exc):
        ws.OUTPUTS, ws.INDEX = self._old
        return False


# --------------------------------------------------------------------------
def test_title_has_stem_and_hash() -> None:
    with sandbox() as root:
        src = root / "song.wav"
        src.write_bytes(b"x" * 64)
        title = ws.title_for(src)
        stem, digest = title.rsplit("_", 1)
        assert stem == "song", title
        assert len(digest) == 8 and digest.isalnum(), title


def test_title_is_stable_for_same_content() -> None:
    """同名同内容 -> 同一个 title；内容不同 -> 必须分开。"""
    with sandbox() as root:
        (root / "p").mkdir()
        (root / "q").mkdir()
        a = root / "p" / "song.wav"
        a.write_bytes(b"same")
        b = root / "q" / "song.wav"
        b.write_bytes(b"same")
        assert ws.title_for(a) == ws.title_for(b)

        b.write_bytes(b"different")
        assert ws.title_for(b) != ws.title_for(a)


def test_detect_title_only_under_known_buckets() -> None:
    with sandbox() as root:
        assert ws.detect_title(root / "song_x" / "stems" / "vocals.wav") == "song_x"
        assert ws.detect_title(root / "song_x" / "edits" / "r" / "a.wav") == "song_x"
        assert ws.detect_title(root / "song_x" / "mixes" / "r" / "m.wav") == "song_x"
        # 旧布局和别的目录不能被误判
        assert ws.detect_title(root / "audio" / "separated" / "v.wav") is None
        assert ws.detect_title(root / "uploads" / "a.wav") is None
        assert ws.detect_title("/tmp/elsewhere.wav") is None


def test_run_id_shape() -> None:
    rid = ws.new_run_id(
        "melody", (69.66, 83.18),
        {"plan": {"kind": "transpose", "value": 2}},
        now=datetime(2026, 11, 18, 8, 15, 2),
    )
    assert rid.startswith("20261118-081502_69.66-83.18_transpose2_"), rid
    assert len(rid.rsplit("_", 1)[-1]) == 4, rid


def test_run_id_reflects_params() -> None:
    span = (10.0, 20.0)
    a = ws.new_run_id("edit", span, {"seed": 1, "gen_text": "甲"})
    b = ws.new_run_id("edit", span, {"seed": 2, "gen_text": "甲"})
    c = ws.new_run_id("edit", span, {"seed": 1, "gen_text": "乙"})
    assert len({a.rsplit("_", 1)[-1], b.rsplit("_", 1)[-1], c.rsplit("_", 1)[-1]}) == 3


def test_run_id_for_full_song() -> None:
    rid = ws.new_run_id("mix", None, {"mode": "delta"}, now=datetime(2026, 11, 18, 9, 0, 45))
    assert "_full_mix_" in rid, rid


def test_melody_labels() -> None:
    def label(plan: dict) -> str:
        return ws.new_run_id("melody", (1, 2), {"plan": plan}).split("_")[2]

    assert label({"kind": "transpose", "value": 2}) == "transpose2"
    assert label({"kind": "transpose", "value": -3}) == "transpose-3"
    assert label({"kind": "invert"}) == "invert"
    assert label({"kind": "notes", "value": list(range(29))}) == "notes29"


def test_cache_dir_is_content_addressed() -> None:
    with sandbox() as root:
        a = root / "a.wav"
        a.write_bytes(b"same bytes")
        b = root / "b.wav"
        b.write_bytes(b"same bytes")
        c = root / "c.wav"
        c.write_bytes(b"different")

        assert ws.cache_dir("pre", a) == ws.cache_dir("pre", b)
        assert ws.cache_dir("pre", a) != ws.cache_dir("pre", c)
        assert ws.cache_dir("pre", a).parent.name == "pre"


def test_ensure_title_writes_meta_once() -> None:
    with sandbox() as root:
        src = root / "song.wav"
        src.write_bytes(b"x")
        title = ws.title_for(src)

        path = ws.ensure_title(title, source=src)
        meta = path / "title.json"
        assert meta.is_file()
        first = meta.read_text(encoding="utf-8")

        # 再调一次不该覆盖已有记录
        ws.ensure_title(title, source=src)
        assert meta.read_text(encoding="utf-8") == first


def test_index_roundtrip() -> None:
    with sandbox():
        ws.append_index({"run": "r1", "kind": "melody"})
        ws.append_index({"run": "r2", "kind": "edit"})
        rows = ws.read_index()
        assert [r["run"] for r in rows] == ["r1", "r2"]
        assert all("created_at" in r for r in rows)


def test_index_tolerates_broken_lines() -> None:
    with sandbox():
        ws.append_index({"run": "ok"})
        with ws.INDEX.open("a", encoding="utf-8") as fh:
            fh.write("{ 这不是 json\n")
        ws.append_index({"run": "ok2"})
        assert [r["run"] for r in ws.read_index()] == ["ok", "ok2"]


def test_rebuild_index_from_manifests() -> None:
    with sandbox() as root:
        run = root / "song_x" / "edits" / "r1"
        run.mkdir(parents=True)
        (run / "manifest.json").write_text(
            '{"index": {"run": "r1", "kind": "melody"}}', encoding="utf-8"
        )
        assert ws.rebuild_index() == 1
        assert ws.read_index()[0]["run"] == "r1"


# --------------------------------------------------------------------------
TESTS = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]


def main() -> int:
    passed = failed = 0
    for name, fn in TESTS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ✖  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"  ✔  {name}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
