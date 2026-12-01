#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

source "$ROOT/scripts/activate_fusion5.sh"

AUDIT="$(mktemp -d "$FUSION5_WORK/kernel-audit.XXXXXXXX")"

echo "CODEGEN_AUDIT=$AUDIT"

echo "===== Generate MRoPE V3 W1 ====="

python "$FINALS_DIR/compile_nt.py" \
    --nt-source "$NT_SOURCE" \
    --verify-offline-source \
    --kind mrope \
    --arch gfx936 \
    --n 8850 --heads 7 \
    --tokens 1 --head-tile 8 \
    --warps 1 --dtype bfloat16 \
    --cache-stride 96 \
    --out "$AUDIT/mrope"

echo "===== Generate Indexed W2 ====="

for KIND in adaln residual; do

    python "$FINALS_DIR/compile_nt.py" \
        --nt-source "$NT_SOURCE" \
        --verify-offline-source \
        --kind "$KIND" \
        --arch gfx936 \
        --n 8850 --heads 7 \
        --hidden 5376 \
        --mod-rows 6 \
        --warps 2 --dtype bfloat16 \
        --out "$AUDIT/$KIND"

done

echo "===== Generate R31 Scale-Softmax W8 ====="

python "$FINALS_DIR/late/r31/r31_codegen.py" \
    --nt-source "$NT_SOURCE" \
    --target gfx936 \
    --rows 61950 --width 8850 \
    --warps 8 --aot \
    --out "$AUDIT/scale-softmax"

python "$FINALS_DIR/late/r31/r31_emit.py" \
    --objects "$AUDIT/scale-softmax" \
    --out "$AUDIT/r31_adapter.hpp"

find "$AUDIT" -name device.hsaco \
    -exec sha256sum {} \; \
    > "$AUDIT/objects.sha256"

cat "$AUDIT/objects.sha256"

echo "CODEGEN_AUDIT=$AUDIT"
echo "FUSION5_KERNEL_GENERATION_PASS"
