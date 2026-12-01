#!/usr/bin/env bash

export FUSION5_ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P
)"

if [ "$(uname -s)" != "Linux" ]; then
    echo "Fusion5 requires the Linux Hygon DCU environment."
    return 2
fi

source /opt/dtk/env.sh || return 1

export FUSION5_WORK="${FUSION5_WORK:-${FUSION5_ROOT}.build}"

if [ ! -f "$FUSION5_WORK/venv/bin/activate" ]; then
    echo "Run scripts/setup_env.sh first."
    return 2
fi

export FUSION5_WORK="$(cd "$FUSION5_WORK" && pwd -P)"

source "$FUSION5_WORK/venv/bin/activate" || return 1

export CORE="$FUSION5_ROOT/InfiniCore"
export LM="$FUSION5_ROOT/InfiniLM"

export INFINI_ROOT="$FUSION5_WORK/install"
export FUSION5_PREFIX="$INFINI_ROOT"

export CUDA_HOME=/opt/dtk/cuda/cuda
export HYGON_ARCH=gfx936
export XMAKE_ROOT=y
export INFINILM_CXX11_ABI=1

export FINALS_HIP_INCLUDE="${FINALS_HIP_INCLUDE:-/opt/dtk-26.04/hip/include}"

export NT_SOURCE="$FUSION5_ROOT/third_party/ninetoothed"
export FINALS_DIR="$FUSION5_ROOT/finals"
export CODEGEN="$FUSION5_WORK/codegen"

export TMPDIR="$FUSION5_WORK/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export LC_ALL=C

mkdir -p "$TMPDIR" "$INFINI_ROOT"

export PATH="$CUDA_HOME/bin:$PATH"

export TORCH_LIB="$(
    python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent / "lib")'
)"

export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export PYTHONPATH="$FUSION5_ROOT/fusion5:$LM/python:$CORE/python:$NT_SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"


FA_SO_PATH="$(
    python - <<'PYFLASH'
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("flash_attn_2_cuda")

assert spec and spec.origin
assert Path(spec.origin).is_file()

print(Path(spec.origin).resolve())
PYFLASH
)" || return 1

export FA_SO_PATH
test -s "$FA_SO_PATH" || return 1

echo "FA_SO_PATH=$FA_SO_PATH"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

echo "FUSION5_ROOT=$FUSION5_ROOT"
echo "FUSION5_WORK=$FUSION5_WORK"
echo "INFINI_ROOT=$INFINI_ROOT"
echo "FUSION5_ACTIVATE_PASS"
