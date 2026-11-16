#!/usr/bin/env bash
# 用指定 env 的解释器执行命令。
# 用法:
#   envs/run.sh <env> <命令...>              例: envs/run.sh soulx python -c "import torch"
#   envs/run.sh <env> --gpu 2 <命令...>      覆盖默认 GPU 绑定
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[ $# -ge 2 ] || die "用法: envs/run.sh <env> [--gpu N] <命令...>"

load_env "$1"; shift

if [ "${1:-}" = "--gpu" ]; then
  [ $# -ge 3 ] || die "--gpu 后面需要 GPU 编号和命令"
  DEFAULT_GPU="$2"
  shift 2
fi

run_in_env "$@"
