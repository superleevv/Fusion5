"""Turn a verified gfx936 R31 replay object into the MHA overlay's single header."""

import argparse
import json
from pathlib import Path

from r31_codegen import NT_REVISION, SCALE32, verify_abi


HERE = Path(__file__).resolve().parent


def require_candidate(folder):
    receipt = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    code = (folder / "device.hsaco").read_bytes()
    listing = (folder / "device.amdgcn").read_text(encoding="utf-8")
    if (receipt["status"] != "R31_REPLAY_AOT_PASS_DEVICE_UNVERIFIED" or
            receipt["target"] != "gfx936" or receipt["ninetoothed_revision"] != NT_REVISION or
            receipt["scale_f32"] != SCALE32 or receipt["grid"] != 61950 or
            receipt["block"] not in {256, 512} or receipt["device_executed"] is not False):
        raise ValueError("requires the gfx936 R31 61950x8850 specialized AOT receipt")
    order = receipt["tensor_order"]
    layout = {"shape": [61950, 8850], "stride": [8850, 1], "dtype": "torch.bfloat16"}
    if sorted(order) != ["out", "raw"] or receipt["view"] != {"raw": layout, "out": layout}:
        raise ValueError("R31 pointer-only score/output layout changed")
    obj = verify_abi(code, listing, receipt)
    if obj != receipt["object"]:
        raise ValueError("R31 generated receipt hash or metadata drift")
    return receipt, code


def single_replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("source seam drift: " + before)
    return text.replace(before, after)


def runtime_source(namespace, tag):
    runtime = (HERE.parent / "indexed" / "runtime.hpp").read_text(encoding="utf-8")
    runtime = runtime.replace("finals_indexed::detail", namespace + "::hip_detail")
    runtime = runtime.replace("Indexed HIP", tag + " HIP").replace("indexed ", tag + " ")
    runtime = runtime.replace("INDEXED_HIP_", tag + "_HIP_")
    runtime = single_replace(
        runtime, "inline bool isHipRuntime",
        """struct Object {
    const unsigned char *image;
    const char *symbol;
    const char *sha256;
    unsigned grid, block, shared;
};

inline bool isHipRuntime""",
    )
    runtime = single_replace(runtime, "0, hip_stream, params, nullptr)", "object.shared, hip_stream, params, nullptr)")
    return runtime.removeprefix("#pragma once\n")


def render(receipt, code):
    runtime = runtime_source("finals_r31", "R31")
    header = (HERE / "r31_adapter.hpp").read_text(encoding="utf-8")
    header = single_replace(header, "namespace finals_r31 {", runtime + "\nnamespace finals_r31 {")
    obj = receipt["object"]
    bytes_as_c = "\n".join(
        "        " + ", ".join(f"0x{part:02x}" for part in code[start:start + 24]) + ","
        for start in range(0, len(code), 24)
    )
    expressions = {"raw": "raw.data_ptr()", "out": "output.data_ptr()"}
    args = ", ".join(expressions[name] for name in receipt["tensor_order"])
    launch = f'''
    if (!output.defined() || !raw.is_contiguous() || !output.is_contiguous() ||
        output.sizes() != raw.sizes() || raw.scalar_type() != at::kBFloat16 ||
        output.scalar_type() != at::kBFloat16 || raw.device() != output.device() ||
        raw.is_alias_of(output) || scale != {SCALE32}f)
        return false;
    static_assert(sizeof(void *) == 8, "R31 pointer-only arg ABI requires 64-bit Host");
    alignas(16) static constexpr unsigned char image[] = {{
{bytes_as_c}
    }};
    static constexpr hip_detail::Object candidate{{image, "{obj['symbol']}",
        "{obj['sha256']}", {receipt['grid']}, {receipt['block']}, {obj['shared_launch_bytes']}}};
    void *values[] = {{{args}, nullptr, nullptr}};
    void *params[] = {{&values[0], &values[1], &values[2], &values[3]}};
    hip_detail::launchObject(candidate, raw.get_device(), stream, params);
    return true;'''
    header = single_replace(header, "float scale, HipStream) {", "float scale, HipStream stream) {")
    return single_replace(header, "    return detail::scale_softmax_owned(raw, output, scale);", launch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new self-contained r31_adapter.hpp")
    args = parser.parse_args()
    receipt, code = require_candidate(args.objects)
    text = render(receipt, code)
    with args.out.open("x", encoding="utf-8", newline="\n") as source:
        source.write(text)
    print("R31_HOST_METADATA_PASS_DEVICE_UNVERIFIED", receipt["object"]["sha256"])


if __name__ == "__main__":
    main()
