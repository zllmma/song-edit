"""Workers 公共轻量工具模块（零重依赖，兼容 Python 3.10+）。

仅使用标准库，对 ``torch`` / ``numpy`` 采用按需延迟导入，确保各个独立推理
虚拟环境（Python 3.10）及主测试环境（Python 3.12）在直接运行脚本、包导入
或按文件路径动态加载时均可零开销导入。
"""
from __future__ import annotations

import sys
from typing import Any, Callable, Optional


def resolve_device(device: Optional[str] = "auto") -> str:
    """解析推理设备（延迟导入 torch）。CUDA 不可用时自动降级为 ``cpu``。"""
    import torch

    req = (device or "auto").strip()
    has_cuda = torch.cuda.is_available()
    if req and req != "auto":
        if req.startswith("cuda") and not has_cuda:
            return "cpu"
        return req
    return "cuda:0" if has_cuda else "cpu"


def rms(x: Any) -> float:
    """计算音频数组的均方根能量（以 float64 累加避免精度损失）。"""
    import numpy as np

    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr ** 2)))


def match_rms(src: Any, ref_rms: float, *, max_peak: float = 0.92) -> Any:
    """将 ``src`` 按目标 RMS 缩放，同时限制峰值不超过 ``max_peak``。"""
    import numpy as np

    cur = rms(src)
    if cur < 1e-8 or ref_rms < 1e-8:
        return src
    peak = max(float(np.max(np.abs(src))), 1e-8)
    return src * min(ref_rms / cur, max_peak / peak)


def hz_to_midi(hz: Any) -> Any:
    """将频率数组（Hz）转换为浮点 MIDI 音高；无效或 ``<= 0`` 处返回 NaN。"""
    import numpy as np

    arr = np.asarray(hz, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr) & (arr > 0.0)
    out[mask] = 69.0 + 12.0 * np.log2(arr[mask] / 440.0)
    return out


def make_logger(tag: str) -> Callable[[str], None]:
    """返回统一写入 stderr 且即时 flush 的日志函数。"""
    prefix = f"[{tag}]"

    def _log(msg: str) -> None:
        print(f"{prefix} {msg}", file=sys.stderr, flush=True)

    return _log
