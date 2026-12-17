#!/usr/bin/env python3
"""第三方源码库管理：检查 / 还原 libs/ 下的 git 仓库。

为什么需要：`libs/.gitignore` 是 `*`，源码不进本仓库（避免 16M~229M 的上游代码
污染提交历史），但版本必须可复现——所以用 `libs.lock.json` 钉住 url + commit。

    scripts/libs.py status        # 每个库：是否就位、commit 是否与锁一致
    scripts/libs.py sync          # 打印还原命令（默认不动手）
    scripts/libs.py sync --write  # 真的执行 clone / checkout
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCK = REPO / "libs.lock.json"

_G = sys.stdout.isatty()


def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _G else s


OK, NO, WARN = c("32", "✅"), c("31", "❌"), c("33", "⚠️ ")


def load() -> dict:
    if not LOCK.is_file():
        sys.exit(f"找不到 {LOCK}")
    return json.loads(LOCK.read_text(encoding="utf-8"))


def git(path: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return None


def inspect(name: str, meta: dict) -> dict:
    path = REPO / meta["path"]
    state = {
        "name": name, "meta": meta, "path": path,
        "exists": path.is_dir(), "is_git": (path / ".git").exists(),
        "head": None, "url": None, "dirty": False,
    }
    if state["is_git"]:
        state["head"] = git(path, "rev-parse", "HEAD")
        state["url"] = git(path, "remote", "get-url", "origin")
        status = git(path, "status", "--porcelain")
        state["dirty"] = bool(status)
    return state


def selected(args) -> list[dict]:
    libs = load()["libs"]
    unknown = set(args.names) - libs.keys()
    if unknown:
        sys.exit("未知源码库: " + ", ".join(sorted(unknown)))
    return [inspect(name, libs[name]) for name in args.names or libs]


def cmd_status(args) -> int:
    print()
    rows = selected(args)
    bad = 0
    for r in rows:
        want = r["meta"]["commit"]
        if not r["exists"]:
            mark, note = NO, "未下载"
            bad += 1
        elif not r["is_git"]:
            mark, note = WARN, "不是 git 仓库"
            bad += 1
        elif r["head"] != want:
            mark, note = WARN, f"commit 不符（当前 {str(r['head'])[:7]}，锁 {want[:7]}）"
            bad += 1
        else:
            mark, note = OK, "一致"
        flag = c("33", " 有本地改动") if r["dirty"] else ""
        print(f"{mark}  {r['name']:24s} {r['meta']['purpose']:28s} {note}{flag}")
    print()
    if bad:
        print(f"{WARN} {bad} 个库与锁不一致，跑 {c('1', 'scripts/libs.py sync')} 看还原命令。")
    else:
        print(f"{OK} 全部与锁一致。")
    return int(bool(bad))


def cmd_sync(args) -> int:
    rows = selected(args)
    todo = [r for r in rows if not r["exists"] or r["head"] != r["meta"]["commit"]]
    if not todo:
        print(f"{OK} 无需操作。")
        return 0

    cmds: list[list[str]] = []
    for r in todo:
        meta, path = r["meta"], r["path"]
        if not r["exists"]:
            cmds.append(["git", "clone", meta["url"], meta["path"]])
            cmds.append(["git", "-C", meta["path"], "checkout", meta["commit"]])
        else:
            cmds.append(["git", "-C", meta["path"], "fetch", "origin"])
            cmds.append(["git", "-C", meta["path"], "checkout", meta["commit"]])

    for cmd in cmds:
        print("  " + " ".join(cmd))
        if args.write:
            rc = subprocess.run(cmd, cwd=REPO).returncode
            if rc != 0:
                print(f"{NO} 失败：{' '.join(cmd)}", file=sys.stderr)
                return 1
    if not args.write:
        print(f"\n（只打印，不动手；加 {c('1', '--write')} 才执行）")
    else:
        print(f"\n{OK} 完成，跑 scripts/libs.py status 复查。")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="libs/ 第三方源码库管理")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="检查每个库是否就位、commit 是否与锁一致")
    s.add_argument("names", nargs="*", help="只检查指定的库")
    s.set_defaults(func=cmd_status)
    s = sub.add_parser("sync", help="按锁还原缺失或版本不符的库")
    s.add_argument("names", nargs="*", help="只还原指定的库")
    s.add_argument("--write", action="store_true", help="真的执行（默认只打印）")
    s.set_defaults(func=cmd_sync)
    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
