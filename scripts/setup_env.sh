#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$(uname -s)" != "Linux" ]; then
    echo "This script requires the Linux Hygon DCU environment."
    exit 2
fi

: "${WHEELHOUSE:?Set the vendor dependency wheel directory}"

test -d "$WHEELHOUSE"
WHEELHOUSE="$(cd "$WHEELHOUSE" && pwd -P)"

source /opt/dtk/env.sh

export FUSION5_WORK="${FUSION5_WORK:-${ROOT}.build}"

mkdir -p "$FUSION5_WORK"

FUSION5_WORK="$(cd "$FUSION5_WORK" && pwd -P)"

export INFINI_ROOT="$FUSION5_WORK/install"
export CUDA_HOME=/opt/dtk/cuda/cuda
export HYGON_ARCH=gfx936
export XMAKE_ROOT=y
export INFINILM_CXX11_ABI=1

export FINALS_HIP_INCLUDE="${FINALS_HIP_INCLUDE:-/opt/dtk-26.04/hip/include}"

export TMPDIR="$FUSION5_WORK/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export LC_ALL=C

mkdir -p "$TMPDIR" "$INFINI_ROOT"

test -f "$FINALS_HIP_INCLUDE/hip/hip_runtime_api.h"

echo "===== Check platform PyTorch ====="

PLATFORM_TORCH="$(
    python3 -c 'import torch; print(torch.__file__)'
)"

TORCH_VERSION="$(
    python3 -c 'import importlib.metadata as m; print(m.version("torch"))'
)"

export PLATFORM_TORCH

echo "Platform Torch: $PLATFORM_TORCH"
echo "Torch Version: $TORCH_VERSION"

echo "===== Create Python environment ====="

if [ ! -f "$FUSION5_WORK/venv/bin/activate" ]; then
    python3 -m venv --system-site-packages \
        "$FUSION5_WORK/venv"
fi

source "$FUSION5_WORK/venv/bin/activate"

printf 'torch==%s\n' "$TORCH_VERSION" \
    > "$FUSION5_WORK/torch-constraint.txt"

echo "===== Install RC1 dependencies ====="

python -m pip install \
    --no-index \
    --find-links "$WHEELHOUSE" \
    --constraint "$FUSION5_WORK/torch-constraint.txt" \
    --requirement "$ROOT/requirements-dcu.txt"

echo "===== Validate DCU runtime ====="

python - <<'PY'
import os
import sys
import torch
import triton
import importlib.util
from pathlib import Path

assert sys.version_info[:2] == (3, 11)
assert torch.__version__.split("+")[0] == "2.9.0"
assert torch.version.hip
assert torch.compiled_with_cxx11_abi()
assert torch.cuda.device_count() == 8

assert Path(torch.__file__).resolve() == \
    Path(os.environ["PLATFORM_TORCH"]).resolve(), \
    "Platform PyTorch was replaced or shadowed"

assert triton.__version__.split("+")[0] == "3.5.1"

fa = importlib.util.find_spec("flash_attn_2_cuda")
assert fa and fa.origin
assert Path(fa.origin).is_file()

print("Python:", sys.version)
print("Torch:", torch.__version__)
print("HIP:", torch.version.hip)
print("Triton:", triton.__version__)
print("FlashAttention:", fa.origin)

for i in range(8):
    p = torch.cuda.get_device_properties(i)

    assert p.gcnArchName.split(":")[0] == "gfx936"

    print(i, p.name, p.gcnArchName)

print("FUSION5_DCU_ENV_PASS")
PY

echo "===== Validate NineToothed source ====="

export NT_SOURCE="$ROOT/third_party/ninetoothed"

PYTHONPATH="$ROOT/finals:$NT_SOURCE/src:${PYTHONPATH:-}" \
python -B - <<'PY'
import os
from pathlib import Path
from late.deep.source_lock import verify

commit = verify(Path(os.environ["NT_SOURCE"]))

assert commit == \
    "a63477cdbfbf6dec532a29f75109efac8bc42458"

import ninetoothed
from ninetoothed.compiler import DEFAULT_COMPILER

print("NineToothed:", ninetoothed.__file__)
print("Commit:", commit)
print("NINETOOTHED_RUNTIME_PASS")
PY

echo "===== Environment preparation complete ====="
echo "WORK=$FUSION5_WORK"
echo "VENV=$FUSION5_WORK/venv"
echo "PREFIX=$INFINI_ROOT"
echo "FUSION5_SETUP_ENV_PASS"
