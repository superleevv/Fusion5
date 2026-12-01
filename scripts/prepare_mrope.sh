#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${NT_SOURCE:?Set pinned NineToothed source directory}"
: "${CODEGEN:?Set code generation output directory}"

FINALS_DIR="$ROOT/finals"
OBJECT_DIR="$CODEGEN/mrope"

TARGET="$ROOT/InfiniCore/src/infiniop/ops/mrope/finals_v3"

if [ -e "$TARGET" ]; then
    echo "MRoPE V3 is already staged: $TARGET"
    exit 2
fi

if [ -e "$OBJECT_DIR" ]; then
    echo "Codegen directory already exists: $OBJECT_DIR"
    exit 2
fi

git -C "$ROOT" diff --quiet HEAD -- \
    InfiniCore/xmake.lua \
    InfiniCore/src/infiniop/ops/mrope/operator.cc

mkdir -p "$CODEGEN"

echo "===== Generate MRoPE V3 W1 ====="

python3 "$FINALS_DIR/compile_nt.py" \
    --nt-source "$NT_SOURCE" \
    --verify-offline-source \
    --kind mrope \
    --arch gfx936 \
    --n 8850 \
    --heads 7 \
    --tokens 1 \
    --head-tile 8 \
    --warps 1 \
    --dtype bfloat16 \
    --cache-stride 96 \
    --out "$OBJECT_DIR"

echo "===== Integrate MRoPE V3 ====="

python3 "$FINALS_DIR/integrate_mrope.py" \
    --projects "$ROOT" \
    --object "$OBJECT_DIR" \
    --release-source

test -s "$TARGET/mrope_v3.cc"
test -s "$TARGET/mrope_v3.h"
test -s "$TARGET/mrope_v3_abi.hpp"
test -s "$TARGET/mrope_v3_object.hpp"
test -s "$TARGET/ninetoothed.h"
test -s "$TARGET/launch_arguments.h"

grep -q 'ENABLE_MROPE_V3' "$ROOT/InfiniCore/xmake.lua"

git -C "$ROOT" diff --check

echo "MROPE_V3_SOURCE_PREPARATION_PASS"
