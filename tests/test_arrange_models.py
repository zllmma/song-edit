"""Offline checks for accompaniment model deployment."""
import hashlib
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import arrange_models as models


def test_manifest():
    groups = json.loads(models.LOCK.read_text())
    assert set(groups) == {"beat", "arrange", "sa3"}
    for entries in groups.values():
        for group in entries:
            if "drive" in group:
                assert group["drive"].keys() == group["sha256"].keys()
            if "repo" in group:
                assert len(bytes.fromhex(group["revision"])) == 20
            for name, digest in group["sha256"].items():
                path = Path(group["path"]) / name
                assert not path.is_absolute() and ".." not in path.parts
                assert path.parts[0] in {"pretrained", "libs"}
                assert len(bytes.fromhex(digest)) == 32


def test_check_and_download():
    digest = hashlib.sha256(b"valid").hexdigest()
    group = {"path": "models", "sha256": {"a": digest, "b": digest}}
    with TemporaryDirectory() as d, patch.object(models, "ROOT", Path(d)), \
            patch.object(models, "fetch") as fetch, redirect_stderr(StringIO()), redirect_stdout(StringIO()):
        directory = Path(d) / "models"
        assert not models.ensure(group, False)
        assert not directory.exists()
        directory.mkdir()
        (directory / "a").write_bytes(b"corrupt")
        assert not models.ensure(group, True)
        assert (directory / "a").read_bytes() == b"corrupt"
        fetch.assert_not_called()

        (directory / "a").write_bytes(b"valid")
        fetch.side_effect = lambda group, missing, stage: (stage / "b").write_bytes(b"valid")
        assert models.ensure(group, True)
        assert fetch.call_args.args[1] == ["b"]
        assert models.ensure(group, True)
        fetch.assert_called_once()


def test_bad_download():
    digest = hashlib.sha256(b"valid").hexdigest()
    group = {"path": "models", "sha256": {"a": digest, "b": digest}}

    def incomplete(group, missing, stage):
        (stage / "a").write_bytes(b"valid")
        (stage / "b").write_bytes(b"bad")

    with TemporaryDirectory() as d, patch.object(models, "ROOT", Path(d)), \
            patch.object(models, "fetch", incomplete):
        try:
            models.ensure(group, True)
        except RuntimeError as exc:
            assert "校验失败" in str(exc)
        else:
            raise AssertionError("accepted an invalid download")
        assert not list((Path(d) / "models").iterdir())


TESTS = [
    ("伴奏模型清单", test_manifest),
    ("离线检查与按需下载", test_check_and_download),
    ("拒绝损坏的下载", test_bad_download),
]

if __name__ == "__main__":
    for name, test in TESTS:
        test()
        print("✔", name)
