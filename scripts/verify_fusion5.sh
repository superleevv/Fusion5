#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

source "$ROOT/scripts/activate_fusion5.sh"

: "${H3_MODEL:?Set MiniMax-H3 model root}"

export FUSION5_MODEL_DIR="$H3_MODEL/diffusers"
export FUSION5_FIRST_FRAME="${FIRST_FRAME:-$ROOT/Golde33443.jpg}"

export FUSION5_PROMPT="A dog falls asleep"
export FUSION5_GPUS="0,1,2,3,4,5,6,7"
export FUSION5_NUM_FRAMES=124
export FUSION5_SEED=42
export FUSION5_HEIGHT=384
export FUSION5_WIDTH=576

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

export FUSION5_VAE_BACKEND="${FUSION5_VAE_BACKEND:-flash}"

test -d "$FUSION5_MODEL_DIR"
test -f "$FUSION5_FIRST_FRAME"

OFFICIAL_CLI="$LM/examples/minimax_h3.py"
COMPARATOR="$LM/examples/minimax_h3_compare.py"

RUN_ROOT="$(mktemp -d /dev/shm/fusion5-final.XXXXXXXX)"

export TRITON_CACHE_DIR="$RUN_ROOT/triton-cache"

mkdir -p "$TRITON_CACHE_DIR"

echo "RUN_ROOT=$RUN_ROOT"

if [ "$#" -eq 0 ]; then
    set -- 10 50
fi

for STEPS in "$@"; do

    case "$STEPS" in
        10|50) ;;
        *) echo "Unsupported steps: $STEPS"; exit 2 ;;
    esac

    ARGS=(
        fl2va
        "--model-path=$FUSION5_MODEL_DIR"
        "--text=$FUSION5_PROMPT"
        "--first-frame=$FUSION5_FIRST_FRAME"
        "--gpus=$FUSION5_GPUS"
        "--num-frames=$FUSION5_NUM_FRAMES"
        "--steps=$STEPS"
        "--seed=$FUSION5_SEED"
        "--height=$FUSION5_HEIGHT"
        "--width=$FUSION5_WIDTH"
    )

    echo "===== Legacy ${STEPS}-step ====="

    env -u FINALS_INDEXED_LM \
        -u FINALS_INDEXED_SHA \
        FINALS_INDEXED_ENABLE=0 \
        FINALS_INDEXED_TRIPLE_ENABLE=0 \
        FINALS_INDEXED_CORE_FUSE_ENABLE=0 \
        FINALS_H3_GROUP_GATHER=0 \
        FINALS_H3_ATTENTION_ALPHA=0 \
        INFINIOP_MROPE_V3_ENABLE=0 \
        INFINIOP_MROPE_V3_DISABLE=1 \
        python -u - "$OFFICIAL_CLI" "${ARGS[@]}" \
        --legacy \
        --legacy-text-gpus=0,1,2,3 \
        --legacy-transformer-gpus=4,5,6,7 \
        "--output=$RUN_ROOT/legacy${STEPS}.mp4" \
        <<'PY' 2>&1 | tee "$RUN_ROOT/legacy${STEPS}.log"
import sys
import runpy
from pathlib import Path
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.argv = sys.argv[1:]

sys.path.insert(
    0, str(Path(sys.argv[0]).resolve().parent)
)

with sdpa_kernel(SDPBackend.MATH):
    runpy.run_path(sys.argv[0], run_name="__main__")
PY

    test -s "$RUN_ROOT/legacy${STEPS}.mp4"

    echo "===== Fusion5 ${STEPS}-step ====="

    bash "$ROOT/scripts/run_fusion5.sh" \
        "$RUN_ROOT/native${STEPS}" \
        "$STEPS" \
        2>&1 | tee "$RUN_ROOT/native${STEPS}.log"

    test -s "$RUN_ROOT/native${STEPS}/native.mp4"

    echo "===== SSIM comparison ${STEPS}-step ====="

    python "$COMPARATOR" \
        "--model-path=$FUSION5_MODEL_DIR" \
        --tasks=fl2va \
        "--first-frame=$FUSION5_FIRST_FRAME" \
        "--reference-fl2va-video=$RUN_ROOT/legacy${STEPS}.mp4" \
        "--infinilm-fl2va-video=$RUN_ROOT/native${STEPS}/native.mp4" \
        2>&1 | tee "$RUN_ROOT/compare${STEPS}.log"

    python - "$RUN_ROOT/compare${STEPS}.log" <<'PY'
import os
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text()

assert re.search(r"Size:\s+PASS", log)
assert re.search(r"Length:\s+PASS", log)

match = re.search(
    r"Average SSIM:\s*([0-9.]+)%",
    log
)

assert match, "SSIM result missing"

score = float(match.group(1))

assert 0 <= score <= 100

threshold = os.environ.get("MIN_SSIM")

if threshold is not None:
    threshold = float(threshold)

    assert 0 <= threshold <= 100

    assert score >= threshold, (
        f"SSIM {score}% below {threshold}%"
    )

    print("SSIM_THRESHOLD_PASS")

print("AVERAGE_SSIM_PERCENT:", score)
print("VIDEO_COMPARISON_COMPLETE")
PY

done

echo "RUN_ROOT=$RUN_ROOT"
echo "FUSION5_VERIFICATION_COMPLETE"
