#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

OUT="${1:?Usage: run_fusion5.sh OUTPUT_DIRECTORY [10|50]}"
STEPS="${2:-10}"

case "$STEPS" in
    10|50) ;;
    *) echo "Unsupported steps: $STEPS"; exit 2 ;;
esac

source "$ROOT/scripts/activate_fusion5.sh"

export FUSION5_MODEL_DIR="${FUSION5_MODEL_DIR:-${H3_MODEL:+$H3_MODEL/diffusers}}"

: "${FUSION5_MODEL_DIR:?Set H3_MODEL or FUSION5_MODEL_DIR}"

export FUSION5_FIRST_FRAME="${FUSION5_FIRST_FRAME:-${FIRST_FRAME:-$ROOT/Golde33443.jpg}}"

export FUSION5_PROMPT="${FUSION5_PROMPT:-A dog falls asleep}"

OUT="$(python -c \
    'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' \
    "$OUT")"

test ! -e "$OUT"
test -d "$FUSION5_MODEL_DIR"
test -f "$FUSION5_FIRST_FRAME"

case "$OUT" in
    /dev/shm/*) ;;
    *) echo "Output directory must be under /dev/shm"; exit 2 ;;
esac

echo "===== Verify installed libraries ====="

sha256sum -c "$FUSION5_WORK/build-sha256.txt"

export FUSION5_LM_SO="$(
    python - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["LM"]) / "python/infinilm/lib"

matches = sorted(
    root.rglob("_infinilm.cpython-311-*.so")
)

assert len(matches) == 1, matches

print(matches[0].resolve())
PY
)"

test -s "$FUSION5_LM_SO"

export FINALS_INDEXED_LM="$FUSION5_LM_SO"

export FINALS_INDEXED_SHA="$(
    sha256sum "$FINALS_INDEXED_LM" | cut -d' ' -f1
)"

export FINALS_INDEXED_ENABLE=1
export FINALS_INDEXED_TRIPLE_ENABLE=0
export FINALS_INDEXED_CORE_FUSE_ENABLE=0
export FINALS_H3_GROUP_GATHER=0
export FINALS_H3_ATTENTION_ALPHA=scale_softmax

export INFINIOP_MROPE_V3_ENABLE=1
unset INFINIOP_MROPE_V3_DISABLE

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$FUSION5_WORK/triton-cache}"

mkdir -p "$TRITON_CACHE_DIR"

case "${FUSION5_VAE_BACKEND:-flash}" in

    flash)
        export FA_SO_PATH="$(
            python - <<'PY'
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("flash_attn_2_cuda")

assert spec and spec.origin
assert Path(spec.origin).is_file()

print(Path(spec.origin).resolve())
PY
        )"

        test -s "$FA_SO_PATH"

        PROFILE="$ROOT/fusion5/profile_flash2.py"
        ;;

    math)
        PROFILE="$ROOT/fusion5/profile_r57.py"
        ;;

    *)
        echo "Invalid VAE backend"
        exit 2
        ;;
esac

OFFICIAL_CLI="$LM/examples/minimax_h3.py"

ARGS=(
    fl2va
    "--model-path=$FUSION5_MODEL_DIR"
    "--text=$FUSION5_PROMPT"
    "--first-frame=$FUSION5_FIRST_FRAME"
    "--gpus=${FUSION5_GPUS:-0,1,2,3,4,5,6,7}"
    "--num-frames=${FUSION5_NUM_FRAMES:-124}"
    "--steps=$STEPS"
    "--seed=${FUSION5_SEED:-42}"
    "--height=${FUSION5_HEIGHT:-384}"
    "--width=${FUSION5_WIDTH:-576}"
)

echo "===== Fusion5 inference configuration ====="

echo "MODEL=$FUSION5_MODEL_DIR"
echo "FIRST_FRAME=$FUSION5_FIRST_FRAME"
echo "LM_SO=$FUSION5_LM_SO"
echo "STEPS=$STEPS"
echo "VAE_BACKEND=${FUSION5_VAE_BACKEND:-flash}"
echo "OUTPUT=$OUT"

exec python -u "$PROFILE" \
    --official-cli "$OFFICIAL_CLI" \
    --out "$OUT" \
    --run-device -- "${ARGS[@]}"
