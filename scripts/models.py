#!/usr/bin/env python3
"""模型权重管理：清单 / 体检 / 下载 / 软链。

设计原则
--------
1. 字节永远放在全局 store（默认 /data/local/models/<名字>），**不进仓库**。
   仓库被删、被重置都不该影响权重。
2. 仓库里只保留 `models.lock.json`（几 KB 的元数据）和一堆软链。
3. 脚本只做「检查 + 给出可复制粘贴的命令 + 建立软链」；
   需要 sudo 的目录创建**只打印不执行**，避免脚本偷偷提权。

用法
----
    scripts/models.py                # 等同 status
    scripts/models.py status         # 每个模型：是否就位 / 大小 / 软链状态
    scripts/models.py plan           # 输出「照抄就能跑」的命令清单
    scripts/models.py download yue2-3b yue2-vae
                                     # 真正下载（目录不可写时会拒绝并提示）
    scripts/models.py link           # 按清单建立软链（可重复执行）
    scripts/models.py unlink         # 只删指向 store 的软链，不碰真实目录
    scripts/models.py doctor         # 环境体检：权限 / 余量 / 悬空软链
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCK_PATH = REPO / "models.lock.json"

_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


OK = c("32", "✅")
NO = c("31", "❌")
WARN = c("33", "⚠️ ")


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def load_lock() -> dict:
    if not LOCK_PATH.is_file():
        sys.exit(f"找不到清单: {LOCK_PATH}")
    try:
        return json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"清单 JSON 解析失败: {e}")


def find_hf() -> str | None:
    found = shutil.which("hf")
    if found:
        return found
    for cand in (Path.home() / ".local/bin/hf", "/usr/local/bin/hf"):
        if cand.is_file():
            return str(cand)
    return None


def human(n: int) -> str:
    step = 1024.0
    for unit in ("B", "K", "M", "G", "T"):
        if n < step or unit == "T":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= step
    return f"{n:.1f}T"


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def disp_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def pad(s: str, n: int) -> str:
    return s + " " * max(0, n - disp_width(s))


def writable_dir(path: Path) -> bool:
    """path 本身或其最近的存在祖先可写。"""
    p = path
    while True:
        if p.exists():
            return os.access(p, os.W_OK)
        if p.parent == p:
            return False
        p = p.parent


def resolve(p: str) -> Path:
    """清单里的路径：绝对路径照用，相对路径按仓库根解析。"""
    q = Path(p)
    return q if q.is_absolute() else REPO / q


def link_specs(m: dict):
    """links 条目支持 "相对路径" 或 "相对路径:模型内子目录"。"""
    for spec in m.get("links", []):
        rel, sep, sub = spec.partition(":")
        yield rel, (sub if sep else "")


# --------------------------------------------------------------------------
# 状态计算
# --------------------------------------------------------------------------
def inspect(name: str, m: dict) -> dict:
    path = resolve(m["path"])
    exists = path.is_dir() and any(path.iterdir())
    missing = [f for f in m.get("required", []) if not (path / f).exists()]
    links = []
    for rel, sub in link_specs(m):
        lp = REPO / rel
        target = (path / sub) if sub else path
        if lp.is_symlink():
            try:
                good = lp.resolve() == target.resolve()
            except OSError:
                good = False
            links.append((rel, "ok" if good else "wrong"))
        elif lp.exists():
            links.append((rel, "real"))          # 真实目录/文件，占位冲突
        else:
            links.append((rel, "missing"))
    return {
        "name": name,
        "meta": m,
        "path": path,
        "exists": exists,
        "size": dir_size(path) if exists else 0,
        "missing_files": missing,
        "links": links,
        "ready": exists and not missing,
    }


def all_models(lock: dict) -> list[dict]:
    return [inspect(k, v) for k, v in lock["models"].items()]


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------
def cmd_status(lock: dict, _args) -> int:
    rows = all_models(lock)
    store = lock.get("store", "(未设置)")
    print(f"\n模型清单  store = {c('1', store)}   （{len(rows)} 个）\n")

    head = f"{pad('状态', 6)}{pad('名称', 26)}{pad('大小', 9)}{pad('软链', 7)}用途"
    print(c("2", head))
    print(c("2", "─" * (disp_width(head) + 10)))

    bad = 0
    for r in rows:
        mark = OK if r["ready"] else NO
        if not r["ready"]:
            bad += 1
        size = human(r["size"]) if r["exists"] else "—"
        nlink = sum(1 for _r, s in r["links"] if s == "ok")
        link = f"{nlink}/{len(r['links'])}" if r["links"] else "—"
        if r["links"] and nlink != len(r["links"]):
            link = c("33", link)
        title = r["meta"].get("title", "")
        print(f"{pad(mark, 6)}{pad(r['name'], 26)}{pad(size, 9)}{pad(link, 7)}{title}")
        if r["exists"] and r["missing_files"]:
            print(f"      {c('31', '缺文件')}: {', '.join(r['missing_files'])}")

    print()
    if bad:
        print(f"{WARN} {bad} 个模型未就位。跑 {c('1', 'scripts/models.py plan')} 看具体命令。")
    else:
        print(f"{OK} 全部就位。")
    return 0


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
def cmd_plan(lock: dict, args) -> int:
    rows = all_models(lock)
    todo = [r for r in rows if not r["ready"]]
    links_todo = [r for r in rows if r["ready"] and any(s != "ok" for _l, s in r["links"])]

    if not todo and not links_todo:
        print(f"\n{OK} 无需操作：所有模型都已就位，软链也正常。\n")
        return 0

    hf = find_hf()
    print()
    print(c("1", "=" * 72))
    print(c("1", "  照下面顺序执行即可。sudo 那几行请手动跑（脚本不提权）。"))
    print(c("1", "=" * 72))

    if todo:
        print(f"\n{c('1', '① 建目录并授权')}（一次性，之后下载不需要 sudo）\n")
        for r in todo:
            p = r["path"]
            print(f"   # {r['name']}")
            print(f"   sudo mkdir -p {p}")
            print(f"   sudo chown -R {os.getenv('USER', 'zll')}:{os.getenv('USER', 'zll')} {p}")
            print()

        print(f"{c('1', '② 下载权重')}\n")
        if not hf:
            print(f"   {WARN} 没找到 hf 命令，先装：pip install -U huggingface_hub")
        for r in todo:
            repo = r["meta"]["repo"]
            rev = r["meta"].get("rev", "main")
            print(f"   # {r['name']}  →  {r['meta'].get('title', '')}")
            print(f"   hf download {repo} --revision {rev} --local-dir {r['path']}")
            print()
        print("   也可以让脚本代跑（目录可写时）：")
        print(f"   scripts/models.py download {' '.join(r['name'] for r in todo)}")

    if links_todo:
        print(f"\n{c('1', '③ 建立软链')}（让上游那些相对路径照旧能用）\n")
        print("   scripts/models.py link")
        for r in links_todo:
            for rel, st in r["links"]:
                if st != "ok":
                    hint = {"missing": "待创建", "wrong": "指向别处", "real": "被真实目录占用"}[st]
                    print(f"     {r['name']:22s} {rel:56s} [{hint}]")

    print()
    return 0


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------
def cmd_download(lock: dict, args) -> int:
    names = args.models or [k for k, v in lock["models"].items()]
    hf = find_hf()
    if not hf:
        sys.exit("没找到 hf 命令，先装 huggingface_hub")

    rc = 0
    for name in names:
        m = lock["models"].get(name)
        if not m:
            print(f"{NO} 清单里没有 {name}")
            rc = 2
            continue
        path = resolve(m["path"])
        r = inspect(name, m)
        if r["ready"]:
            print(f"{OK} {name} 已就位（{human(r['size'])}），跳过")
            continue
        if not m.get("repo"):
            print(f"{NO} {name}: 无单一 HF 仓库，需按 sources 逐个下载到\n     {path}")
            for s in m.get("sources", []):
                print(f"       hf download {s} --local-dir {path}/<子目录名>")
            rc = 2
            continue
        cmd = [hf, "download", m["repo"], "--revision", m.get("rev", "main"),
               "--local-dir", str(path)]
        if args.dry_run:
            print("$", " ".join(cmd))
            continue
        if not writable_dir(path):
            print(f"{NO} {name}: {path} 不可写。先执行：")
            print(f"   sudo mkdir -p {path}")
            print(f"   sudo chown -R {os.getenv('USER', 'zll')}:{os.getenv('USER', 'zll')} {path}")
            rc = 2
            continue
        print(f"\n==> {name}: {m.get('title', '')}")
        print("    $", " ".join(cmd))
        if subprocess.run(cmd).returncode != 0:
            print(f"{NO} {name} 下载失败")
            rc = 1

    if not args.dry_run and rc == 0:
        print(f"\n下一步：{c('1', 'scripts/models.py link')}  然后用 "
              f"{c('1', 'scripts/models.py status')} 复查")
    return rc


# --------------------------------------------------------------------------
# link / unlink
# --------------------------------------------------------------------------
def cmd_link(lock: dict, args) -> int:
    created = skipped = 0
    for name, m in lock["models"].items():
        path = resolve(m["path"])
        links = list(link_specs(m))
        if not links:
            continue
        if not path.is_dir():
            print(f"{WARN} {name}: 权重不存在，跳过软链（{path}）")
            skipped += 1
            continue
        for rel, sub in links:
            lp = REPO / rel
            target = (path / sub) if sub else path
            if lp.is_symlink():
                if lp.resolve() == target.resolve():
                    continue
                lp.unlink()
            elif lp.exists():
                print(f"{WARN} {rel} 已被真实文件/目录占用，不覆盖")
                skipped += 1
                continue
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.symlink_to(target, target_is_directory=True)
            print(f"  🔗 {rel}  ->  {target}")
            created += 1

    print(f"\n完成：新建 {created} 个软链，跳过 {skipped} 个。")
    return 0


def cmd_unlink(lock: dict, _args) -> int:
    store = resolve(lock.get("store", "/data/local/models"))
    removed = 0
    for m in lock["models"].values():
        for rel, _sub in link_specs(m):
            lp = REPO / rel
            if not lp.is_symlink():
                continue
            try:
                ok = lp.resolve().is_relative_to(store)
            except OSError:
                ok = False
            if ok:
                lp.unlink()
                print(f"  ✂️  {rel}")
                removed += 1
            else:
                print(f"{WARN} {rel} 不指向 {store}，保留")
    print(f"\n完成：移除 {removed} 个软链（真实权重未受影响）。")
    return 0


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------
def cmd_doctor(lock: dict, _args) -> int:
    store = resolve(lock.get("store", "/data/local/models"))
    print("\n== 环境体检 ==\n")

    print(f"  store          {store}")
    if store.exists():
        can = os.access(store, os.W_OK)
        print(f"  可写           {OK if can else NO} "
              f"{'' if can else '（新建子目录需要 sudo）'}")
        usage = shutil.disk_usage(store)
        pct = usage.used / usage.total * 100
        flag = OK if usage.free > 50 * 2**30 else WARN
        print(f"  磁盘余量       {flag} {human(usage.free)} 空闲 / {human(usage.total)}"
              f"（已用 {pct:.0f}%）")
    else:
        print(f"  可写           {NO} 目录不存在")

    hf = find_hf()
    print(f"  hf 命令        {OK + ' ' + hf if hf else NO + ' 未找到'}")

    rows = all_models(lock)
    ready = sum(1 for r in rows if r["ready"])
    total = sum(r["size"] for r in rows)
    print(f"  模型就位       {ready}/{len(rows)}，已占用 {human(total)}")

    dangling = []
    pending = 0
    for r in rows:
        if not r["ready"]:
            pending += 1
            continue
        for rel, st in r["links"]:
            if st in ("missing", "wrong"):
                dangling.append(f"{rel} [{st}]")
    state = OK if not dangling else WARN + " " + str(len(dangling)) + " 处"
    print(f"  软链异常       {state}"
          f"{'' if pending == 0 else f'（另有 {pending} 个模型尚未下载，软链待建）'}")
    for d in dangling:
        print(f"                 - {d}")

    doubles = []
    for r in rows:
        for rel, st in r["links"]:
            if st == "real":
                doubles.append(rel)
    if doubles:
        print(f"\n{WARN} 以下路径是真实目录而非软链，可能与 store 里的权重重复占盘：")
        for d in doubles:
            print(f"    {d}  ({human(dir_size(REPO / d))})")

    print()
    return 0


# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="模型权重管理（清单 / 体检 / 下载 / 软链）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="详见各子命令的 --help，或看文件头部的说明。",
    )
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("status", help="列出每个模型是否就位、大小、软链状态")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("plan", help="输出可直接照抄执行的命令清单")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("download", help="下载缺失的权重到 store")
    p.add_argument("models", nargs="*", help="模型名（默认全部）")
    p.add_argument("--dry-run", action="store_true", help="只打印命令不执行")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("link", help="按清单建立软链（可重复执行）")
    p.set_defaults(func=cmd_link)

    p = sub.add_parser("unlink", help="删除指向 store 的软链")
    p.set_defaults(func=cmd_unlink)

    p = sub.add_parser("doctor", help="环境体检：权限 / 余量 / 悬空软链")
    p.set_defaults(func=cmd_doctor)

    args = parser.parse_args()
    if not args.cmd:
        args = parser.parse_args(["status"])

    lock = load_lock()
    return args.func(lock, args)


if __name__ == "__main__":
    sys.exit(main())
