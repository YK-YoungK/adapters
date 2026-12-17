#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$PWD/toolchain/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/toolchain/python"
stage=${1:?Usage: bash pair.sh smoke8|full [1|2|3] [--resume]}
run=${2:-1}
case "$stage/$run" in
    smoke8/1) ;;
    full/1) prev=(smoke8 1) ;;
    full/2) prev=(full 1) ;;
    full/3) prev=(full 2) ;;
    *) echo "Choose smoke8 1, full 1, full 2, or full 3." >&2; exit 2 ;;
esac
if [[ $# -gt 3 || (${3:-} != "" && ${3:-} != "--resume") ]]; then
    echo "The optional last argument is --resume." >&2
    exit 2
fi
bash setup.sh --check
if [[ $stage == full ]]; then .venv/bin/python report.py check "${prev[@]}" >/dev/null; fi
.venv/bin/python original.py "$stage" "$run"
if [[ ${3:-} == "--resume" ]]; then
    .venv/bin/python harbor_side.py "$stage" "$run" --resume
else
    .venv/bin/python harbor_side.py "$stage" "$run"
fi
.venv/bin/python report.py check "$stage" "$run"
