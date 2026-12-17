#!/usr/bin/env bash
# Run the original and Harbor halves, then verify their results together.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$PWD/toolchain/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/toolchain/python"
stage=${1:?Usage: bash pair.sh smoke9|smoke3|full [1|2|3] [--resume]}
trial=${2:-1}
case "$stage/$trial" in
  smoke9/1) previous=() ;;
  smoke3/1) previous=(smoke9 1) ;;
  full/1) previous=(smoke3 1) ;;
  full/2) previous=(full 1) ;;
  full/3) previous=(full 2) ;;
  *) echo "Choose smoke9 1, smoke3 1, full 1, full 2, or full 3." >&2; exit 2 ;;
esac
if [[ $# -gt 3 || (${3:-} != "" && ${3:-} != "--resume") ]]; then
  echo "The optional third parameter is --resume." >&2
  exit 2
fi
bash setup.sh --check
if [[ "$stage/$trial" != "smoke9/1" ]]; then
  .venv/bin/python report.py check "${previous[@]}" >/dev/null
fi
.venv/bin/python original.py "$stage" "$trial"
if [[ ${3:-} == "--resume" ]]; then
  .venv/bin/python harbor_run.py "$stage" "$trial" --resume
else
  .venv/bin/python harbor_run.py "$stage" "$trial"
fi
.venv/bin/python report.py check "$stage" "$trial"
