#!/usr/bin/env bash
# 对已安装的 env 做验收：Python 版本、torch 版本、CUDA 是否真可用、
# 以及 env.conf 里声明的 SMOKE_IMPORTS 能否全部导入。
# 用法: envs/verify.sh [env...]      不带参数 = 检查全部
set -uo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

check_env() {
  local name="$1" dir="$ENVS_ROOT/$1"
  if [ ! -x "$dir/.venv/bin/python" ]; then
    printf '%-11s %s\n' "$name" "失败：venv 不存在（envs/install.sh $name）"
    return 1
  fi
  (
    SMOKE_IMPORTS=()
    load_env "$name"
    if [ -n "${DEFAULT_GPU:-}" ]; then
      export CUDA_VISIBLE_DEVICES="$DEFAULT_GPU"
    fi
    cd "$REPO_ROOT" || exit 1
    export VERIFY_IMPORTS="$(IFS=,; echo "${SMOKE_IMPORTS[*]:-}")"

    printf '%-11s ' "$name"
    "$dir/.venv/bin/python" - <<'PY' 2>&1 | tr '\n' ' '
import os
import platform
import sys

print(f"py{platform.python_version()}")
try:
    import torch
except ModuleNotFoundError:
    print("| torch 未安装（venv 还是空的，跑 install.sh）")
    sys.exit(1)
except Exception as e:                                    # noqa: BLE001
    print(f"| torch import 失败: {type(e).__name__}: {e}")
    sys.exit(1)

print(f"| torch {torch.__version__} | wheel_cuda {torch.version.cuda}")
if torch.cuda.is_available():
    free = torch.cuda.mem_get_info()[1] // 2**30
    print(f"| GPU {torch.cuda.get_device_name(0)} {free}G")
else:
    print("| CUDA 不可用")

mods = [m for m in os.environ["VERIFY_IMPORTS"].split(",") if m]
bad = []
for m in mods:
    try:
        __import__(m)
    except Exception as e:                                # noqa: BLE001
        bad.append(f"{m}[{type(e).__name__}: {e}]")
print("| smoke 全部通过" if not bad else "| smoke 失败: " + " ".join(bad))
sys.exit(bool(bad))
PY
    rc=$?
    echo
    exit "$rc"
  )
}

TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
  TARGETS=(yue yingmusic seedvc soulx asr)
fi

echo "== env 验收 =="
result=0
for e in "${TARGETS[@]}"; do
  check_env "$e" || result=1
done
exit "$result"
