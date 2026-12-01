"""Independent NineToothed fused score-scale/softmax codegen, with no device load."""

import argparse
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import sys
import traceback
import zipfile


NT_SNAPSHOT_SHA256 = "0986ef2aa4062f6427fdfcca7df0fd9addb222d8984ded8dea0078ff7c652f90"
NT_REVISION = "a63477cdbfbf6dec532a29f75109efac8bc42458"
SCALE32 = 0.0883883461356163


def arrangement(raw, out, *, width):
    return raw.tile((1, width)), out.tile((1, width))


def application(raw, out):
    scaled = ntl.cast(ntl.cast(raw, ntl.float32) * 0.0883883461356163, ntl.bfloat16)
    promoted = ntl.cast(scaled, ntl.float32)
    maximum = ntl.max(promoted, axis=1)
    exponents = ntl.exp(promoted - maximum[:, None])
    out = ntl.cast(exponents / ntl.sum(exponents, axis=1)[:, None], ntl.bfloat16)


def verify_source(source, snapshot):
    if snapshot is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deep"))
        from source_lock import verify
        if verify(source.parents[1]) != NT_REVISION:
            raise ValueError("NineToothed package pin drift")
        return
    with snapshot.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != NT_SNAPSHOT_SHA256:
            raise ValueError("NineToothed snapshot SHA256 drift")
    prefix = "NineToothed/src/ninetoothed/"
    with zipfile.ZipFile(snapshot) as archive:
        members = [item for item in archive.infolist()
                   if item.filename.startswith(prefix) and item.filename.endswith(".py")]
        expected = {item.filename.removeprefix(prefix) for item in members}
        actual = {path.relative_to(source).as_posix() for path in source.rglob("*.py")}
        if not expected or actual != expected or len(members) != len(expected):
            raise ValueError("NineToothed Python source file set drift")
        if any((source / item.filename.removeprefix(prefix)).read_bytes().replace(b"\r\n", b"\n") !=
               archive.read(item).replace(b"\r\n", b"\n")
               for item in members):
            raise ValueError("NineToothed Python source content drift")


def compile_kernel(args, receipt):
    import ninetoothed as nt
    import ninetoothed.language as ntl
    from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER
    from compile_nt import View
    from nt_candidates import specialize

    # Capture the real language module as a global. The NineToothed AST visitor
    # resolves named language operations from the application function's globals.
    application.__globals__["ntl"] = ntl
    layout = View((args.rows, args.width), (args.width, 1), "torch.bfloat16")
    request = CompileRequest(
        arrangement=partial(arrangement, width=args.width),
        application=application,
        tensors=(nt.Tensor(2, other=float("-inf"), dtype=nt.bfloat16), nt.Tensor(2, dtype=nt.bfloat16)),
        backend="triton", caller="cuda", platform="generic", compute_arch=args.target,
        num_warps=args.warps, num_stages=1,
        kernel_name=f"r31_replay_n{args.rows}_s{args.width}_w{args.warps}",
    )
    request, view = specialize(request, {"raw": layout, "out": layout})
    result = DEFAULT_COMPILER.compile(request)
    result.artifact.write_to(args.out / "generated")
    tensor_order = [entry.source for entry in result.launch_abi.kernel_args]
    if (len(tensor_order) != 2 or set(tensor_order) != {"raw", "out"} or
            any(entry.kind != "tensor" for entry in result.launch_abi.kernel_args)):
        raise ValueError("expected two explicit pointer arguments")
    receipt.update(tensor_order=tensor_order, view=view,
                   device_executed=False, grid=args.rows, block=args.warps * 64,
                   status="NINETOOTHED_CODEGEN_PASS_DEVICE_UNVERIFIED")
    return result


def aot(args, result, receipt):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from ninetoothed.backends.materializers.triton import _compile_signature

    source = args.out / "generated" / result.artifact.primary_source_name
    spec = importlib.util.spec_from_file_location("r31_replay_generated", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, result.artifact.kernel_name + "_kernel")
    signature, constants = {}, {}
    for name, value in zip(kernel.arg_names, _compile_signature(result).split(","), strict=True):
        value = value.strip()
        try:
            constants[name] = int(value)
            signature[name] = "constexpr"
        except ValueError:
            signature[name] = value
    compiled = triton.compile(
        ASTSource(kernel, signature=signature, constexprs=constants),
        target=GPUTarget("hip", args.target, 64),
        options={"num_warps": args.warps, "num_stages": 1, "enable_fp_fusion": False},
    )
    code, listing = compiled.asm["hsaco"], compiled.asm["amdgcn"]
    (args.out / "device.hsaco").write_bytes(code)
    (args.out / "device.amdgcn").write_text(listing, encoding="utf-8")
    receipt["compiler"] = {
        "symbol": compiled.metadata.name,
        "shared_bytes": int(compiled.metadata.shared),
        "global_scratch_bytes": int(getattr(compiled.metadata, "global_scratch_size", 0) or 0),
        "profile_scratch_bytes": int(getattr(compiled.metadata, "profile_scratch_size", 0) or 0),
        "num_warps": int(compiled.metadata.num_warps),
    }
    abi = verify_abi(code, listing, receipt)
    receipt.update(status="R31_REPLAY_AOT_PASS_DEVICE_UNVERIFIED", object=abi,
                   triton_version=triton.__version__)


def verify_abi(code, listing, receipt):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a"))
    from abi_receipt import hsa_note

    if (len(code) < 64 or code[:9] != b"\x7fELF\x02\x01\x01\x40\x03" or
            struct.unpack_from("<HH", code, 16) != (3, 224)):
        raise ValueError("requires ELF64 AMDGPU HSA v5 object")
    arch = receipt["target"]
    target = r"amdgcn-amd-amdhsa--" + re.escape(arch) + r"(?::[^\s\"]+)?"
    metadata = hsa_note(code)
    if not re.fullmatch(target, metadata["amdhsa.target"]) or not re.search(
        r'^\s*\.amdgcn_target\s+"' + target + r'"', listing, flags=re.M,
    ):
        raise ValueError("assembly and embedded HSA target must match")
    kernels = metadata["amdhsa.kernels"]
    compiler = receipt["compiler"]
    symbol = compiler["symbol"]
    if (len(kernels) != 1 or not re.fullmatch(r"r31_replay_n\d+_s\d+_w[48]_kernel", symbol) or
            kernels[0][".name"] != symbol or kernels[0][".symbol"] != symbol + ".kd"):
        raise ValueError("unknown embedded R31 kernel symbol")
    kernel = kernels[0]
    expected = (32, 8, 64)
    if (kernel[".kernarg_segment_size"], kernel[".kernarg_segment_align"], kernel[".wavefront_size"]) != expected:
        raise ValueError("unexpected R31 HSA pointer/wave alignment")
    args = kernel[".args"]
    if len(args) != 4 or any(
        (arg[".offset"], arg[".size"], arg[".value_kind"], arg.get(".address_space")) !=
        (index * 8, 8, "global_buffer", "global") for index, arg in enumerate(args)
    ):
        raise ValueError("R31 requires two explicit pointer arguments and two zero scratch cells")
    if (kernel[".max_flat_workgroup_size"] < receipt["block"] or
            compiler["num_warps"] * 64 != receipt["block"] or
            compiler["global_scratch_bytes"] or compiler["profile_scratch_bytes"] or
            not 0 <= compiler["shared_bytes"] <= 65536):
        raise ValueError("R31 requires unsupported workgroup or scratch resources")
    return dict(arch=arch, symbol=symbol, sha256=hashlib.sha256(code).hexdigest(),
                group_segment_fixed_size=kernel[".group_segment_fixed_size"],
                shared_launch_bytes=compiler["shared_bytes"], kernarg_segment_size=32,
                hidden_zero_scratch=2, sgpr_count=kernel[".sgpr_count"], vgpr_count=kernel[".vgpr_count"],
                private_segment_fixed_size=kernel[".private_segment_fixed_size"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nt-source", type=Path, required=True)
    parser.add_argument("--nt-snapshot", type=Path, help="optional pinned source archive; default uses shipped Git blob lock")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=61950)
    parser.add_argument("--width", type=int, default=8850)
    parser.add_argument("--warps", type=int, choices=(4, 8), default=4)
    parser.add_argument("--target", choices=("gfx936", "gfx906"), default="gfx936")
    parser.add_argument("--aot", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rows <= 61950 or not 1 <= args.width <= 8850:
        parser.error("row count/width exceeds this replay's bounds")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
                      TMPDIR=str(args.out.resolve()), TMP=str(args.out.resolve()),
                      TEMP=str(args.out.resolve()), TRITON_CACHE_DIR=str((args.out / "triton").resolve()),
                      NINETOOTHED_CACHE_DIR=str((args.out / "nt").resolve()))
    source = args.nt_source.resolve() / "src"
    sys.path[:0] = [str(source), str(Path(__file__).resolve().parents[2])]
    receipt = dict(status="FAILED", phase="source", device_executed=False,
                   ninetoothed_revision=NT_REVISION, target=args.target, scale_f32=SCALE32)
    try:
        verify_source(source / "ninetoothed", args.nt_snapshot)
        receipt["phase"] = "codegen"
        result = compile_kernel(args, receipt)
        if args.aot:
            receipt["phase"] = "triton_aot"
            aot(args, result, receipt)
        receipt["phase"] = "complete"
        return 0
    except Exception as error:
        receipt.update(status="FAILED", error=str(error), traceback=traceback.format_exc())
        return 2
    finally:
        (args.out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(receipt["status"], receipt["phase"], receipt.get("error", ""))


if __name__ == "__main__":
    raise SystemExit(main())
