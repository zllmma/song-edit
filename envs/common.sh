#!/usr/bin/env bash
# 各 env 共用的路径与函数。由 install.sh / run.sh source，不单独执行。
# 设计原则：上游 requirements 原样使用，只在安装时做「显式记录的最小剔除」。
# shellcheck shell=bash

set -euo pipefail

ENVS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ENVS_ROOT/.." && pwd)"
LIBS_ROOT="$REPO_ROOT/libs"
MODELS_ROOT="$REPO_ROOT/pretrained"

# 跨 env 共享的下载缓存（放在仓库外，避免污染 git 和磁盘统计）
export HF_HOME="${HF_HOME:-$HOME/.cache/song-edit/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
# 上游 torch 版本各不相同，无法跨 env 复用同一份 wheel 文件；
# hardlink 只在同一 env 重建时省空间，这里显式固定行为避免 surprise。
export UV_LINK_MODE="${UV_LINK_MODE:-hardlink}"

# CUDA 12.8 工具链：只用于「编译 C 扩展」。
# 运行期 CUDA runtime 由各 env 里 torch 自带的 nvidia-*-cu12 包提供，
# 驱动 570.211.01 向后兼容 cu118 ~ cu128，因此上游旧 pin 也能正常跑。
CUDA_TOOLKIT="${CUDA_TOOLKIT:-/usr/local/cuda-12.8}"
GPU_ARCH_LIST="${GPU_ARCH_LIST:-8.6}"          # RTX 3090 = GA102 = sm_86

log()  { printf '\033[1;34m[%s]\033[0m %s\n' "${ENV_NAME:-envs}" "$*" >&2; }
warn() { printf '\033[1;33m[%s]\033[0m %s\n' "${ENV_NAME:-envs}" "$*" >&2; }
die()  { printf '\033[1;31m[%s]\033[0m %s\n' "${ENV_NAME:-envs}" "$*" >&2; exit 1; }

_abs() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$REPO_ROOT" "$1" ;; esac; }

# 载入 envs/<name>/env.conf，并给未定义项填默认值
load_env() {
  [ $# -ge 1 ] || die "用法: $(basename "$0") <env>"
  ENV_NAME="$1"
  ENV_DIR="$ENVS_ROOT/$ENV_NAME"
  [ -d "$ENV_DIR" ] || die "没有这个 env: $ENV_NAME（可用: $(ls "$ENVS_ROOT" | grep -v '\.' | tr '\n' ' '))"
  [ -f "$ENV_DIR/env.conf" ] || die "缺少 $ENV_DIR/env.conf"

  PYTHON_VERSION="3.10"
  REQ_FILES=()
  REQ_DROP_PATTERNS=()
  INSTALL_EDITABLE=""
  EXTRA_INSTALL_ARGS=()
  NEEDS_CUDA_BUILD=0
  DEFAULT_GPU=""

  # shellcheck disable=SC1090
  source "$ENV_DIR/env.conf"

  VENV="$ENV_DIR/.venv"
  VENV_PY="$VENV/bin/python"

  # 不同 torch 版本共用一个 inductor/triton 缓存会出玄学错误，按 env 隔离
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$ENV_DIR/.cache/inductor}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ENV_DIR/.cache/triton}"
}

# 编译型依赖前导出工具链；纯 wheel 的 env 不需要，避免误改环境
prepare_cuda() {
  [ "${NEEDS_CUDA_BUILD:-0}" = "1" ] || return 0
  if [ ! -x "$CUDA_TOOLKIT/bin/nvcc" ]; then
    warn "未找到 $CUDA_TOOLKIT/bin/nvcc：需要编译的包（sageattention 等）会失败"
    return 0
  fi
  export CUDA_HOME="$CUDA_TOOLKIT"
  export PATH="$CUDA_HOME/bin:$PATH"
  export TORCH_CUDA_ARCH_LIST="$GPU_ARCH_LIST"
  log "编译工具链: $CUDA_HOME (TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST)"
}

create_venv() {
  if [ -L "$VENV" ] && [ "${FORCE_RECREATE:-0}" != "1" ] && [ "${DRY_RUN:-0}" != "1" ]; then
    die "$VENV 是软链接，避免写入其他环境。确认要换成独立环境后，用 --force 只替换链接。"
  fi
  if [ -x "$VENV_PY" ] && [ "${FORCE_RECREATE:-0}" != "1" ]; then
    log "venv 已存在，跳过创建（--force 可重建）"
    return 0
  fi
  if [ "${FORCE_RECREATE:-0}" = "1" ] && { [ -d "$VENV" ] || [ -L "$VENV" ]; }; then
    warn "--force: 删除旧 venv $VENV"
    rm -rf "$VENV"
  fi
  log "创建 venv: python $PYTHON_VERSION -> envs/$ENV_NAME/.venv"
  uv venv --python "$PYTHON_VERSION" "$VENV"
}

# 把上游清单拼成一份可审计的 effective 文件，并应用 env.conf 里声明的剔除规则
build_requirements() {
  local out="$ENV_DIR/requirements.effective.txt"
  REQ_FILE=""

  if [ ${#REQ_FILES[@]} -eq 0 ]; then
    [ -n "$INSTALL_EDITABLE" ] || die "env.conf 既没定义 REQ_FILES 也没定义 INSTALL_EDITABLE"
    return 0
  fi

  {
    echo "# 由 envs/install.sh 从上游清单生成，请勿手改。"
    echo "# 生成时间: $(date -Iseconds)"
    echo "# 剔除规则: ${REQ_DROP_PATTERNS[*]:-<无>}"
    local f p pat
    pat=""
    if [ ${#REQ_DROP_PATTERNS[@]} -gt 0 ]; then
      pat=$(printf '%s|' "${REQ_DROP_PATTERNS[@]}")
      pat="${pat%|}"
    fi
    for f in "${REQ_FILES[@]}"; do
      p="$(_abs "$f")"
      [ -f "$p" ] || die "缺少依赖清单: $f"
      echo
      echo "# ---- $f ----"
      if [ -z "$pat" ]; then
        cat "$p"
      else
        grep -vE "$pat" "$p" || true
      fi
    done
  } > "$out"

  REQ_FILE="$out"
  local dropped
  dropped=$(grep -c '^#' "$out" || true)
  log "依赖清单: ${REQ_FILES[*]} -> envs/$ENV_NAME/requirements.effective.txt"
}

install_deps() {
  local -a args=(--python "$VENV_PY")
  [ "${DRY_RUN:-0}" = "1" ] && args+=(--dry-run)

  # 顺序很重要：先装 editable 包（它会钉住 torch 等核心版本），
  # 再装补充清单。反过来会先被 peft 之类拉一个最新 torch，再降级回来，
  # 白下好几 GB（asr 环境实测多花了 6G 流量）。
  if [ -n "$INSTALL_EDITABLE" ]; then
    local target
    target="$(_abs "$INSTALL_EDITABLE")"
    log "安装上游包（editable）: $INSTALL_EDITABLE"
    uv pip install "${args[@]}" ${EXTRA_INSTALL_ARGS[@]+"${EXTRA_INSTALL_ARGS[@]}"} -e "$target" \
      || die "editable 安装失败: $INSTALL_EDITABLE"
  fi

  if [ -n "${REQ_FILE:-}" ]; then
    log "安装补充依赖（${DRY_RUN:+dry-run}）"
    uv pip install "${args[@]}" ${EXTRA_INSTALL_ARGS[@]+"${EXTRA_INSTALL_ARGS[@]}"} -r "$REQ_FILE" \
      || die "依赖安装失败，见上方 resolver 报错；不要在 envs/ 里改上游清单，先把冲突记进 NOTES.md"
  fi
}

freeze_lock() {
  [ "${DRY_RUN:-0}" = "1" ] && { log "dry-run：跳过 freeze"; return 0; }
  local lock="$ENV_DIR/requirements.lock.txt"
  uv pip freeze --python "$VENV_PY" --exclude-editable > "$lock" \
    || die "freeze 失败"
  log "已锁定: envs/$ENV_NAME/requirements.lock.txt（$(wc -l < "$lock") 个包）"
}

run_in_env() {
  [ -x "$VENV_PY" ] || die "envs/$ENV_NAME/.venv 不存在，先跑: envs/install.sh $ENV_NAME"
  # 允许 `run.sh <env> python foo.py` 与 `run.sh <env> foo.py` 两种写法：
  # 前者更贴近直觉，后者少打两个字。首参是解释器名时直接吃掉。
  if [ "$1" = "python" ] || [ "$1" = "python3" ]; then
    shift
  fi
  if [ -n "${DEFAULT_GPU:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$DEFAULT_GPU"
    log "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  fi
  exec "$VENV_PY" "$@"
}
