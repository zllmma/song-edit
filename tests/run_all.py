"""跑全部测试。

    .venv/bin/python tests/run_all.py

不依赖 pytest：每个测试文件都是独立的、自带 main() 的脚本。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_file(path: Path) -> tuple[int, int]:
    spec = importlib.util.spec_from_file_location(f"_t_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    passed = failed = 0
    for name, fn in mod.TESTS:
        try:
            fn()
        except Exception as exc:                              # noqa: BLE001
            failed += 1
            print(f"  ✖  {path.stem}::{name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"  ✔  {path.stem}::{name}")
    return passed, failed


def main() -> int:
    files = sorted(HERE.glob("test_*.py"))
    if not files:
        print("没找到测试文件")
        return 2
    total_p = total_f = 0
    for f in files:
        p, fl = run_file(f)
        total_p += p
        total_f += fl
    print(f"\n{total_p} passed, {total_f} failed")
    return 1 if total_f else 0


if __name__ == "__main__":
    sys.exit(main())
