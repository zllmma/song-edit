#!/usr/bin/env bash
# 用法:
#   envs/install.sh <env>            建 venv + 按上游清单装依赖 + 生成 lock
#   envs/install.sh <env> --dry-run  只解析依赖，不真正安装
#   envs/install.sh <env> --force    删掉旧 venv 重建
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TARGET=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --force)   FORCE_RECREATE=1; shift ;;
    -h|--help)
      sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    -*) die "未知参数: $1" ;;
    *)  TARGET+=("$1"); shift ;;
  esac
done

[ ${#TARGET[@]} -eq 1 ] || die "需要且只需要一个 env 名"

if [ "${DRY_RUN:-0}" = 1 ] && [ "${FORCE_RECREATE:-0}" = 1 ]; then
  die "--dry-run 和 --force 不能同时使用，未更改环境"
fi

load_env "${TARGET[0]}"
log "===== $ENV_NAME: ${ENV_DESCRIPTION:-无描述} ====="
log "Python $PYTHON_VERSION | GPU 默认 = ${DEFAULT_GPU:-未绑定} | 需要编译 = $NEEDS_CUDA_BUILD"

prepare_cuda
create_venv
build_requirements
install_deps
freeze_lock

log "完成: envs/$ENV_NAME"
