#!/usr/bin/env bash
# 依次安装所有 env；单个失败不中断，最后汇总。
# 用法: envs/install-all.sh [--dry-run] [--force] [env...]
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PASSTHRU=()
TARGETS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run|--force) PASSTHRU+=("$arg") ;;
    -*) echo "未知参数: $arg" >&2; exit 2 ;;
    *)  TARGETS+=("$arg") ;;
  esac
done

if [ ${#TARGETS[@]} -eq 0 ]; then
  # 目录顺序 = 推荐安装顺序（由易到难，先验证工具链）
  TARGETS=(yue yingmusic seedvc soulx)
fi

declare -a FAILED=()
for e in "${TARGETS[@]}"; do
  echo
  echo "==================== $e ===================="
  if bash "$HERE/install.sh" "$e" ${PASSTHRU[@]+"${PASSTHRU[@]}"}; then
    :
  else
    FAILED+=("$e")
  fi
done

echo
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "全部完成。"
else
  echo "以下 env 失败: ${FAILED[*]}"
  echo "查看各自的 NOTES.md，把冲突结论补进去。"
  exit 1
fi
