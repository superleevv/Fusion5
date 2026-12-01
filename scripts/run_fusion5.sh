#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

OUT="${1:?Usage: run_fusion5.sh OUTPUT_DIRECTORY [10|50]}"
STEPS="${2:-10}"
BACKEND="${FUSION5_VAE_BACKEND:-flash}"

case "$STEPS" in
    10|50) ;;
    *)
        echo "Unsupported steps: $STEPS"
        exit 2
        ;;
esac

case "$OUT" in
    /*) ;;
    *) OUT="$PWD/$OUT" ;;
esac

if [ -e "$OUT" ]; then
    echo "Output directory already exists: $OUT"
    exit 2
fi

# Optional platform-specific environment activation.
if [ -n "${FUSION5_ACTIVATE:-}" ]; then
    source "$FUSION5_ACTIVATE"
fi

# Explicit paths to the newly built runtime.
: "${FUSION5_PREFIX:?Set FUSION5_PREFIX to the new installation prefix}"
: "${FUSION5_LM_SO:?Set FUSION5_LM_SO to the newly built _infinilm extension}"
: "${FUSION5_MODEL_DIR:?Set FUSION5_MODEL_DIR to the MiniMax-H3 diffusers directory}"

export INFINI_ROOT="$FUSION5_PREFIX"

CORE_SO="$INFINI_ROOT/lib/libinfinicore_cpp_api.so"

test -s "$CORE_SO"
test -s "$FUSION5_LM_SO"
test -d "$FUSION5_MODEL_DIR"

export OFFICIAL_CLI="$ROOT/InfiniLM/examples/minimax_h3.py"

test -f "$OFFICIAL_CLI"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1

# Prioritize the integrated repository and rebuilt libraries.
export PYTHONPATH="$ROOT/fusion5:$ROOT/InfiniLM/python:$ROOT/InfiniCore/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:${LD_LIBRARY_PATH:-}"

# Indexed runtime extension and identity.
export FINALS_INDEXED_LM="$FUSION5_LM_SO"

export FINALS_INDEXED_SHA="$(
    python3 -c 'import hashlib,sys; print(hashlib.file_digest(open(sys.argv[1],"rb"),"sha256").hexdigest())' \
        "$FINALS_INDEXED_LM"
)"

# Final Fusion5 optimization configuration.
export FINALS_INDEXED_ENABLE=1
export FINALS_INDEXED_TRIPLE_ENABLE=0
export FINALS_INDEXED_CORE_FUSE_ENABLE=0
export FINALS_H3_GROUP_GATHER=0
export FINALS_H3_ATTENTION_ALPHA=scale_softmax

export INFINIOP_MROPE_V3_ENABLE=1
unset INFINIOP_MROPE_V3_DISABLE

# Select the VAE attention backend.
case "$BACKEND" in
    flash)
        : "${FLASH_DIR:?Set FLASH_DIR to the compatible Flash Attention package directory}"

        export PYTHONPATH="$FLASH_DIR:$PYTHONPATH"

        export FA_SO_PATH="${FA_SO_PATH:-$FLASH_DIR/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so}"

        test -s "$FA_SO_PATH"

        PROFILE="$ROOT/fusion5/profile_flash2.py"
        ;;
    math)
        PROFILE="$ROOT/fusion5/profile_r57.py"
        ;;
    *)
        echo "Unsupported VAE backend: $BACKEND"
        exit 2
        ;;
esac

FIRST_FRAME="${FUSION5_FIRST_FRAME:-$ROOT/Golde33443.jpg}"
PROMPT="${FUSION5_PROMPT:-A dog falls asleep}"

test -f "$FIRST_FRAME"

FL2VA_ARGS=(
    fl2va
    "--model-path=$FUSION5_MODEL_DIR"
    "--text=$PROMPT"
    "--first-frame=$FIRST_FRAME"
    "--gpus=${FUSION5_GPUS:-0,1,2,3,4,5,6,7}"
    "--num-frames=${FUSION5_NUM_FRAMES:-124}"
    "--steps=$STEPS"
    "--seed=${FUSION5_SEED:-42}"
    "--height=${FUSION5_HEIGHT:-384}"
    "--width=${FUSION5_WIDTH:-576}"
)

echo "===== FUSION5 CONFIGURATION ====="
echo "ROOT=$ROOT"
echo "BACKEND=$BACKEND"
echo "STEPS=$STEPS"
echo "MODEL=$FUSION5_MODEL_DIR"
echo "CORE_SO=$CORE_SO"
echo "LM_SO=$FINALS_INDEXED_LM"
echo "LM_SHA256=$FINALS_INDEXED_SHA"
echo "PROFILE=$PROFILE"
echo "OUTPUT=$OUT"

cd "$ROOT"

exec python3 -u "$PROFILE" \
    --official-cli "$OFFICIAL_CLI" \
    --out "$OUT" \
    --run-device \
    -- "${FL2VA_ARGS[@]}"
