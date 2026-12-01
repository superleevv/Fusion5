#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

source "$ROOT/scripts/activate_fusion5.sh"

: "${BOOST_ROOT:?Set Boost 1.92.0 source directory}"

export PYTHON_INCLUDE="${PYTHON_INCLUDE:-$(
    python -c 'import sysconfig; print(sysconfig.get_path("include"))'
)}"

export PYBIND_INCLUDE="$(
    python -c 'import pybind11; print(pybind11.get_include())'
)"

JOBS="${FUSION5_BUILD_JOBS:-4}"

test -f "$BOOST_ROOT/boost/version.hpp"
test -f "$PYTHON_INCLUDE/Python.h"
test -f "$FINALS_HIP_INCLUDE/hip/hip_runtime_api.h"
test -d "$PYBIND_INCLUDE"
test -d "$CUDA_HOME"

command -v xmake

export CPATH="$BOOST_ROOT:$PYBIND_INCLUDE:$PYTHON_INCLUDE${CPATH:+:$CPATH}"

export CPLUS_INCLUDE_PATH="$FINALS_HIP_INCLUDE${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"

export PIP_NO_INDEX=1

if [ -n "${WHEELHOUSE:-}" ]; then
    export PIP_FIND_LINKS="$WHEELHOUSE"
fi

mkdir -p "$FUSION5_WORK/logs"

echo "===== Build configuration ====="
echo "CORE=$CORE"
echo "LM=$LM"
echo "BOOST_ROOT=$BOOST_ROOT"
echo "PYTHON_INCLUDE=$PYTHON_INCLUDE"
echo "FINALS_HIP_INCLUDE=$FINALS_HIP_INCLUDE"
echo "JOBS=$JOBS"

echo "===== Prepare MRoPE V3 ====="

bash "$ROOT/scripts/prepare_mrope.sh" \
    2>&1 | tee "$FUSION5_WORK/logs/mrope.log"

echo "===== Build InfiniCore ====="

export XMAKE_CONFIGDIR="$FUSION5_WORK/xmake-core"

mkdir -p "$XMAKE_CONFIGDIR"

(
    set -eo pipefail

    cd "$CORE"

    xmake global --network=private

    xmake f -y -m release \
        --hygon-dcu=y \
        --hygon-arch=gfx936 \
        --cuda="$CUDA_HOME" \
        --ccl=y \
        --aten=y \
        --omp=y \
        --ccache=n

    xmake build -j "$JOBS" infinicore_cpp_api

    xmake install -y infinirt
    xmake install -y infiniop
    xmake install -y infiniccl
    xmake install -y infinicore_cpp_api

    xmake build -j "$JOBS" _infinicore

    xmake install -y _infinicore

    python -m pip install -e "$CORE" \
        --no-deps --no-build-isolation

) 2>&1 | tee "$FUSION5_WORK/logs/core-build.log"

echo "===== Build InfiniLM ====="

export XMAKE_CONFIGDIR="$FUSION5_WORK/xmake-lm"

mkdir -p "$XMAKE_CONFIGDIR"

(
    set -eo pipefail

    cd "$LM"

    xmake f -y -m release \
        --ccache=n \
        --cxx11-abi=1

    xmake build -j "$JOBS" _infinilm

    xmake install -y _infinilm

    python -m pip install -e "$LM" \
        --no-deps --no-build-isolation

) 2>&1 | tee "$FUSION5_WORK/logs/lm-build.log"

echo "===== Validate build outputs ====="

for LIB in \
    libinfinirt.so \
    libinfiniop.so \
    libinfiniccl.so \
    libinfinicore_cpp_api.so
do
    test -s "$INFINI_ROOT/lib/$LIB"
    echo "[PASS] $INFINI_ROOT/lib/$LIB"
done

export FUSION5_LM_SO="$(
    find "$LM/python/infinilm/lib" \
        -type f \
        -name '_infinilm.cpython-311-*.so' \
        -print -quit
)"

test -s "$FUSION5_LM_SO"

ldd "$FUSION5_LM_SO" \
    > "$FUSION5_WORK/logs/lm-ldd.log"

if grep -q "not found" "$FUSION5_WORK/logs/lm-ldd.log"; then
    cat "$FUSION5_WORK/logs/lm-ldd.log"
    exit 1
fi

python - <<'PY'
import infinicore
import infinilm

print("InfiniCore:", infinicore.__file__)
print("InfiniLM:", infinilm.__file__)
print("FUSION5_IMPORT_PASS")
PY

sha256sum \
    "$INFINI_ROOT/lib/libinfiniop.so" \
    "$INFINI_ROOT/lib/libinfinicore_cpp_api.so" \
    "$FUSION5_LM_SO" \
    > "$FUSION5_WORK/build-sha256.txt"

echo "===== Fusion5 build complete ====="

echo "PREFIX=$INFINI_ROOT"
echo "LM_SO=$FUSION5_LM_SO"

echo "FUSION5_BUILD_PASS"
