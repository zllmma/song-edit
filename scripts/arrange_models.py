#!/usr/bin/env python3
"""Download or verify only the assets required by the accompaniment workers."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "arrange-models.lock.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(group: dict, missing: list[str], stage: Path) -> None:
    if "repo" in group:
        subprocess.run([
            "hf", "download", group["repo"], *missing, "--revision", group["revision"],
            "--local-dir", str(stage),
        ], check=True)
    elif "drive" in group:
        for name in missing:
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "uvx", "--from", "gdown==6.5.2", "gdown", "--no-cookies",
                group["drive"][name], "-O", str(dest),
            ], check=True)
    else:
        target = stage / ("weights.zip" if "zip_dir" in group else missing[0])
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(target), group["url"]], check=True)
        if "zip_dir" in group:
            with zipfile.ZipFile(target) as archive:
                for name in missing:
                    with archive.open(group["zip_dir"] + "/" + name) as src, (stage / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)


def ensure(group: dict, download: bool) -> bool:
    directory = ROOT / group["path"]
    files = group["sha256"]
    missing = []
    bad = []
    for name, digest in files.items():
        path = directory / name
        if not path.is_file():
            missing.append(name)
        elif sha256(path) != digest:
            bad.append(name)
    if bad:
        print(f"{directory}: SHA-256 不符，保留原文件 " + ", ".join(bad), file=sys.stderr)
        return False
    if missing:
        if not download:
            print(f"{directory}: 缺少 " + ", ".join(missing), file=sys.stderr)
            return False
        if group.get("zip_dir") and not (ROOT / "libs/MIDI-SAG/GAME/infer.py").is_file():
            raise RuntimeError("请先运行 python3 scripts/libs.py sync MIDI-SAG --write")
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp)
            fetch(group, missing, stage)
            for name in missing:
                if sha256(stage / name) != files[name]:
                    raise RuntimeError(f"下载文件校验失败 {name}")
            for name in missing:
                dest = directory / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                (stage / name).replace(dest)
    print(f"通过 {group['path']} ({len(files)} 个文件)", flush=True)
    return True


def main() -> int:
    groups = json.loads(LOCK.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "download"])
    parser.add_argument("names", nargs="*", help="可选模块 beat arrange sa3，默认全部")
    args = parser.parse_args()
    unknown = set(args.names) - groups.keys()
    if unknown:
        parser.error("未知模块 " + ", ".join(sorted(unknown)))
    ok = True
    for name in args.names or groups:
        for group in groups[name]:
            try:
                if not ensure(group, args.action == "download"):
                    ok = False
            except (OSError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile, KeyError) as exc:
                print(f"{group['path']} 失败 {exc}", file=sys.stderr)
                ok = False
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main())
