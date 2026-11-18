"""产物目录：一首歌一个 title，一次运行一个不可变的 run，缓存单独放。

设计目标和对应的做法：

1. **目录名不该跟着输入文件名走** —— 编辑一次之后输入从 `vocals.wav` 变成
   `edited_vocals.wav`，旧结构会把同一首歌拆成两棵树。现在 title 从源混音
   派生，一次分离之后固定，后面所有编辑都归到它下面。

2. **同区间换参数不该覆盖** —— 每次运行一个 `runs/<时间戳>_<区间>_<参数>`
   目录，不可变。想对比 transpose+2 和 invert，两个目录并排放着。

3. **缓存和产物要分开** —— `cache/` 整个删掉不影响任何已产出的 wav，只是
   下次重跑要重新预处理。

4. **索引是唯一入口** —— `index.jsonl` 一行一个 run，GUI 的列表、清理、
   统计都读它，不扫盘。

目录长这样：

    outputs/
    ├── index.jsonl
    ├── cache/pre/<片段sha8>/
    └── <title>/
        ├── title.json
        ├── stems/{vocals,accompaniment}.wav
        ├── edits/20261118-081502_69.66-83.18_transpose2_a3f1/
        └── mixes/20261118-090045_a3f1/
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = REPO / "outputs"
INDEX = OUTPUTS / "index.jsonl"

# run 目录下的 manifest 名字，别处靠它找同一次运行的细节
MANIFEST = "manifest.json"


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def sha8(path: str | Path) -> str:
    """文件内容的前 8 位 sha256。用来做缓存键。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def _safe(name: str) -> str:
    """把任意字符串变成一个能当目录名的东西。"""
    cleaned = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE).strip("_")
    return cleaned[:40] or "song"


# --------------------------------------------------------------------------
# title
# --------------------------------------------------------------------------
def title_for(source: str | Path) -> str:
    """从源混音文件派生 title：`<stem>_<sha8>`。

    带 hash 是为了同名的两首歌不撞车；stem 在前是为了 `ls` 时认得出来。
    """
    source = Path(source)
    return f"{_safe(source.stem)}_{sha8(source)}"


def detect_title(path: str | Path) -> str | None:
    """从 outputs 内的路径推断它属于哪个 title，推断不出来返回 None。"""
    try:
        rel = Path(path).resolve().relative_to(OUTPUTS.resolve())
    except (ValueError, OSError):
        return None
    parts = rel.parts
    # 只认 outputs/<title>/{stems,edits,mixes}/... 这种形状，
    # 免得 outputs/audio/... 这种旧布局被误判成 title=audio
    if len(parts) >= 3 and parts[1] in ("stems", "edits", "mixes"):
        return parts[0]
    return None


def title_dir(title: str) -> Path:
    return OUTPUTS / title


def ensure_title(title: str, *, source: str | Path | None = None) -> Path:
    """建好 title 目录和 title.json，返回目录。"""
    root = title_dir(title)
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "title.json"
    if not meta.is_file():
        payload: dict[str, Any] = {
            "title": title,
            "created_at": datetime.now().replace(microsecond=0).isoformat(),
        }
        if source is not None:
            src = Path(source).resolve()
            payload["source"] = str(src)
            payload["source_sha256_8"] = sha8(src)
        meta.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    return root


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def _plan_label(kind: str, params: dict[str, Any]) -> str:
    if kind == "edit":
        return "edit"
    if kind == "melody":
        plan = params.get("plan") or {}
        op = plan.get("kind")
        if op == "transpose":
            value = int(plan["value"])
            return f"transpose{value}" if value >= 0 else f"transpose-{abs(value)}"
        if op == "notes":
            return f"notes{len(plan.get('value') or [])}"
        return op or "melody"
    return kind


def new_run_id(
    kind: str,
    interval: tuple[float, float] | None,
    params: dict[str, Any],
    *,
    now: datetime | None = None,
) -> str:
    """`20261118-081502_69.66-83.18_transpose2_a3f1`

    时间在前是为了天然排序；区间和参数写在名字里是为了 `ls` 就能看懂；
    最后 4 位是完整参数的哈希，保证同参数重跑能认出来、不同 seed 不会撞。
    """
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    # 混音是整首，没有区间
    span = f"{interval[0]:.2f}-{interval[1]:.2f}" if interval else "full"
    label = _plan_label(kind, params)
    digest = hashlib.sha256(
        json.dumps(params, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()[:4]
    return f"{stamp}_{span}_{label}_{digest}"


def run_dir(title: str, bucket: str, run_id: str) -> Path:
    """bucket 是 `edits` 或 `mixes`。"""
    path = title_dir(title) / bucket / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_manifest(target: str | Path) -> Path | None:
    """给一个产物路径或目录，往上找最近的 manifest.json。"""
    path = Path(target)
    start = path if path.is_dir() else path.parent
    for candidate in (start, *start.parents):
        if candidate == OUTPUTS or OUTPUTS not in candidate.parents:
            break
        meta = candidate / MANIFEST
        if meta.is_file():
            return meta
    return None


# --------------------------------------------------------------------------
# cache
# --------------------------------------------------------------------------
def cache_dir(kind: str, source: str | Path) -> Path:
    """按内容寻址的缓存目录：同一个片段不管从哪次运行来都命中同一份。"""
    path = OUTPUTS / "cache" / kind / sha8(source)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# index
# --------------------------------------------------------------------------
def append_index(entry: dict[str, Any]) -> None:
    """追加一行。索引坏了也能从各 run 的 manifest 重建，所以不追求事务性。"""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    record = dict(entry)
    record.setdefault("created_at", datetime.now().replace(microsecond=0).isoformat())
    with INDEX.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_index() -> list[dict[str, Any]]:
    if not INDEX.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


# --------------------------------------------------------------------------
# 缓存清理
# --------------------------------------------------------------------------
def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def cache_entries() -> list[Path]:
    """`cache/<kind>/<sha8>/` 下的每一条。"""
    root = OUTPUTS / "cache"
    if not root.is_dir():
        return []
    return sorted(p for kind in root.iterdir() if kind.is_dir()
                  for p in kind.iterdir() if p.is_dir())


def referenced_cache() -> set[Path]:
    """所有 manifest 里 artifacts.pre 指到的目录——这些不能删。"""
    refs: set[Path] = set()
    for meta in OUTPUTS.glob(f"*/*/*/{MANIFEST}"):
        try:
            art = json.loads(meta.read_text(encoding="utf-8")).get("artifacts") or {}
        except (json.JSONDecodeError, OSError):
            continue
        # 一次运行会用到两份缓存：被编辑片段的、音色参考片段的
        for key in ("pre", "prompt_pre"):
            value = art.get(key)
            if not value:
                continue
            try:
                refs.add(Path(value).resolve())
            except OSError:
                continue
    return refs


def cache_stats() -> dict[str, Any]:
    entries = cache_entries()
    refs = referenced_cache()
    orphans = [e for e in entries if e.resolve() not in refs]
    return {
        "entries": len(entries),
        "referenced": len(entries) - len(orphans),
        "orphans": len(orphans),
        "total_bytes": sum(dir_size(e) for e in entries),
        "orphan_bytes": sum(dir_size(e) for e in orphans),
    }


def prune_cache(*, dry_run: bool = False) -> dict[str, Any]:
    """删掉没有被任何 run 引用的缓存。只影响下次预处理的速度。"""
    import shutil

    refs = referenced_cache()
    orphans = [e for e in cache_entries() if e.resolve() not in refs]
    freed = 0
    for entry in orphans:
        freed += dir_size(entry)
        if not dry_run:
            shutil.rmtree(entry, ignore_errors=True)
    return {"removed": len(orphans), "freed_bytes": freed, "dry_run": dry_run}


def rebuild_index() -> int:
    """扫所有 manifest 重建索引。返回写入条数。"""
    if INDEX.is_file():
        INDEX.unlink()
    count = 0
    # <title>/<edits|mixes>/<run>/manifest.json
    for meta in sorted(OUTPUTS.glob(f"*/*/*/{MANIFEST}")):
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        entry = data.get("index")
        if entry:
            append_index(entry)
            count += 1
    return count
