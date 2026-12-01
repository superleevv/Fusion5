"""Run the team's unchanged FL2VA CLI with optional boundary and kernel telemetry."""

import argparse
from collections import Counter
import ctypes
from dataclasses import fields
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def loaded_gpu_libraries():
    """Observe the dynamic loader without procfs and without loading a HIP library."""
    class DlPhdrInfo(ctypes.Structure):
        _fields_ = [("dlpi_addr", ctypes.c_size_t), ("dlpi_name", ctypes.c_char_p)]

    names = set()
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(DlPhdrInfo),
                                     ctypes.c_size_t, ctypes.c_void_p)

    @callback_type
    def visit(info, size, opaque):
        if size >= ctypes.sizeof(DlPhdrInfo) and info.contents.dlpi_name:
            name = os.fsdecode(info.contents.dlpi_name)
            if any(part in name.lower() for part in
                   ("infini", "galaxyhip", "amdhip", "rocblas", "rccl", "tccl",
                    "flashattn", "flash_attn", "dcu")):
                names.add(name)
        return 0

    try:
        iterate = ctypes.CDLL(None).dl_iterate_phdr
    except AttributeError:
        return {"status": "UNAVAILABLE", "dsos": []}
    iterate.argtypes = [callback_type, ctypes.c_void_p]
    iterate.restype = ctypes.c_int
    iterate(visit, None)
    return {"status": "OBSERVED", "dsos": sorted(names)}


def tensor_meta(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype), "device": str(tensor.device)}


def telemetry(runner, inputs, arch, tp):
    config = runner.engine.hf_config
    defaults = {"num_layers": 50, "hidden_size": 5376, "num_attention_heads": 56,
                "attention_head_dim": 128, "ffn_hidden_size": 14336}
    effective = {key: int(config.get(key, value)) for key, value in defaults.items()}
    effective["ffn_hidden_size"] = int(config.get("ffn_hidden_size", config.get("ffn_dim", 14336)))
    effective["rope_freq_dim"] = int(runner.rope_freq_dim)
    position_shape = tuple(inputs.position_ids.shape)
    heads = effective["num_attention_heads"]
    dims = effective["attention_head_dim"]
    freq = effective["rope_freq_dim"]
    if len(position_shape) != 2 or position_shape[1] != 3 or heads % tp:
        raise ValueError("Packed H3 [N,3] positions and divisible attention heads required")
    n = position_shape[0]
    local_heads = heads // tp
    return {
        "inputs": {field.name: tensor_meta(getattr(inputs, field.name)) for field in fields(inputs)},
        "arch": arch, "tp": tp, "config": effective, "local_heads": local_heads,
        "config_explicit_keys": [key for key in effective if key in config],
        "mrope": {
            "N": n, "HQ": local_heads, "HK": local_heads, "D": dims, "R": 6 * freq,
            "cache_view_shape": [n, 3 * freq], "expected_cache_view_stride": [6 * freq, 1],
            "sections": [freq] * 3, "interleaved": False,
            "evidence": "PYTHON_BOUNDARY_AND_PINNED_SOURCE_DERIVATION",
        },
    }


def profile_scope(torch, trace, out, record, invoke):
    if trace is None:
        return invoke()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    ) as profiler:
        result = invoke()
    name = f"{trace}-trace.json"
    profiler.export_chrome_trace(str(out / name))
    record["trace_file"] = name
    return result


def install_telemetry(module, torch, Runner, out, record, args, devices):
    original_runner = Runner.__call__
    original_install = module.install_component_profilers
    arch = record["devices"][0]["arch"]
    trace_index = int(args.trace.split(":", 1)[1]) if args.trace.startswith("dit:") else None

    @functools.wraps(original_runner)
    def forward(self, inputs, *rest, **kwargs):
        item = telemetry(self, inputs, arch, len(devices))
        count = len(record["forwards"]) + 1
        profile_name = "dit" if count == trace_index else None
        started = time.perf_counter_ns()
        result = profile_scope(torch, profile_name, out, record,
                               lambda: original_runner(self, inputs, *rest, **kwargs))
        item["bridge_wall_ms"] = (time.perf_counter_ns() - started) / 1e6
        item["profiled"] = bool(profile_name)
        record["forwards"].append(item)
        return result

    @functools.wraps(original_install)
    def install(*rest, **kwargs):
        component_profiler = original_install(*rest, **kwargs)
        if args.trace == "vae":
            vae = kwargs["vae"]
            original_decode = vae.decode

            @functools.wraps(original_decode)
            def decode(*decode_args, **decode_kwargs):
                scope = "vae" if record.get("trace_file") is None else None
                return profile_scope(torch, scope, out, record,
                                     lambda: original_decode(*decode_args, **decode_kwargs))

            # The stock component profiler's close() restores the original decode.
            vae.decode = decode
        return component_profiler

    Runner.__call__ = forward
    if args.trace == "vae":
        module.install_component_profilers = install
    return original_runner, original_install


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-cli", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New /dev/shm workspace")
    parser.add_argument("--run-device", action="store_true")
    parser.add_argument("--trace", default="none", help="none, vae, or dit:<1-based-forward>")
    parser.add_argument("--hook", type=Path)
    parser.add_argument("--hook-config", type=Path)
    parser.add_argument("official_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.official_args = args.official_args[1:] if args.official_args[:1] == ["--"] else args.official_args
    if not args.official_args or args.official_args[0] != "fl2va":
        parser.error("provide '-- fl2va <official args>'")
    provided_options = [item.split("=", 1)[0] for item in args.official_args if item.startswith("--")]
    if any(item == "--legacy" or "--output".startswith(item) for item in provided_options):
        parser.error("Native FL2VA only; output is set to the private run directory")
    if args.trace not in {"none", "vae"}:
        index = args.trace.removeprefix("dit:")
        if not args.trace.startswith("dit:") or not index.isascii() or not index.isdecimal() or int(index) < 1:
            parser.error("--trace requires none, vae, or dit:<1-based-forward>")
    if args.hook_config and not args.hook:
        parser.error("--hook-config requires --hook")
    if sys.platform != "linux" or not args.run_device:
        parser.error("actual Linux device session and --run-device required")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(Path("/dev/shm")) or args.out == Path("/dev/shm"):
        parser.error("run output must be a private subdirectory of /dev/shm")
    return args


def run(args):
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for variable in ("TMPDIR", "TMP", "TEMP"):
        os.environ[variable] = str(args.out)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    record = {"status": "FAILED", "phase": "import", "forwards": [], "trace": args.trace,
              "argv": args.official_args}
    output_path = args.out / "native.mp4"
    try:
        import torch
        import infinicore
        private_extension = os.environ.get("FINALS_INDEXED_LM")
        if private_extension:
            extension = Path(private_extension).resolve(strict=True)
            if "_infinilm" in sys.modules or sha256(extension) != os.environ.get("FINALS_INDEXED_SHA"):
                raise ValueError("private native extension preloaded or hash mismatch")
            import_file(extension, "_infinilm")
        import infinilm
        if private_extension:
            from infinilm.lib import _infinilm
            if not extension.samefile(_infinilm.__file__):
                raise ValueError("InfiniLM resolved a different native extension")
            record["indexed_extension_sha256"] = sha256(extension)
        from infinilm.multimodal.minimax_h3 import MiniMaxH3TransformerRunner as Runner

        record["phase"] = "preflight"
        cli = args.official_cli.resolve(strict=True)
        if not cli.is_file():
            raise ValueError(f"Official CLI is not a file: {cli}")
        sys.path.insert(0, str(cli.parent))
        module = import_file(cli, "stock_minimax_h3_cli")
        sys.argv = [str(cli), *args.official_args]
        official_parse = module.parse_args
        parsed = official_parse()
        devices, _, _ = module.validate_args(parsed)
        properties = [torch.cuda.get_device_properties(index) for index in devices]
        if (parsed.legacy or len(devices) != 8 or not torch.version.hip or
                any(getattr(prop, "gcnArchName", "").split(":")[0] != "gfx936" for prop in properties)):
            raise ValueError("expected Native FL2VA with eight selected gfx936 devices under Torch HIP")
        if args.trace.startswith("dit:") and int(args.trace.split(":", 1)[1]) > parsed.steps:
            raise ValueError("trace forward index exceeds the requested number of steps")
        paths = module.resolve_model_paths(parsed.model_path, parsed.task)
        model_index = paths.modular_dir / "model_index.json"
        transformer_config = paths.partition_dir / "transformer" / "config.json"
        record.update(
            cli=str(cli), cli_sha256=sha256(cli),
            lm=infinilm.__file__, core=infinicore.__file__, torch=str(torch.__version__),
            hip=torch.version.hip, python=sys.version,
            devices=[{"index": index, "name": prop.name,
                      "arch": prop.gcnArchName.split(":")[0],
                      "total_bytes": prop.total_memory}
                     for index, prop in zip(devices, properties, strict=True)],
            input_hashes={key: sha256(value) if value else None for key, value in
                          (("first_frame", parsed.first_frame), ("last_frame", parsed.last_frame))},
            model_config_hashes={"model_index.json": sha256(model_index),
                                 "transformer/config.json": sha256(transformer_config)},
            runtime_controls={key: os.environ.get(key) for key in (
                "FINALS_H3_ATTENTION_ALPHA", "FINALS_H3_GROUP_GATHER", "FINALS_INDEXED_ENABLE",
                "FINALS_INDEXED_TRIPLE_ENABLE", "FINALS_INDEXED_CORE_FUSE_ENABLE",
                "INFINIOP_MROPE_V3_ENABLE", "INFINIOP_MROPE_V3_TRACE", "INFINIOP_MROPE_V3_DISABLE",
                "FINALS_ROOT_DEVICE_SYNC", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                "CUDA_VISIBLE_DEVICES")},
            package_paths={"torch": torch.__file__, "core": infinicore.__file__, "lm": infinilm.__file__},
            loaded_before=loaded_gpu_libraries(),
        )

        @functools.wraps(official_parse)
        def parse_output():
            value = official_parse()
            value.output = str(output_path)
            return value

        module.parse_args = parse_output
        if args.hook:
            record["phase"] = "candidate_hook"
            hook_path = args.hook.resolve(strict=True)
            hook_config = args.hook_config.resolve(strict=True) if args.hook_config else None
            sys.path.insert(0, str(hook_path.parent))
            hook = import_file(hook_path, "private_candidate_hook")
            key = "candidate" if hook_config else "observer"
            record[key] = {"hook_sha256": sha256(hook_path), "details": {}}
            if hook_config:
                record[key]["config_sha256"] = sha256(hook_config)
            hook.patch_cli(module, hook_config, record[key]["details"])
        record["phase"] = "generation"
        old_runner, old_install = install_telemetry(module, torch, Runner, args.out, record, args, devices)
        original_report = module.TimingReport.print_report

        @functools.wraps(original_report)
        def print_report(self, pipeline_total):
            record["official_timings_seconds"] = {name: list(samples) for name, samples in self.values.items()}
            return original_report(self, pipeline_total)

        module.TimingReport.print_report = print_report
        started = time.perf_counter()
        try:
            # YZ_MATH_VAE_COMPAT
            import functools as yz_functools
            from torch.nn.attention import SDPBackend, sdpa_kernel
            from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

            def yz_wrap_decode(original):
                @yz_functools.wraps(original)
                def decode(self, *args, **kwargs):
                    print("[diagnostic]", type(self).__name__,
                          "decode: FLASH attention", flush=True)
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        return original(self, *args, **kwargs)
                return decode

            from yz_vae import install as yz_install
            yz_install(AutoencoderKLMiniMaxH3)
            for yz_cls in (AutoencoderKLMiniMaxH3,
                           AutoencoderKLMiniMaxH3Audio):
                yz_cls.decode = yz_wrap_decode(yz_cls.decode)

            record["vae_decode_attention"] = "FLASH"
            module.main()
        finally:
            module.TimingReport.print_report = original_report
            module.install_component_profilers = old_install
            Runner.__call__ = old_runner
            record["elapsed_seconds"] = time.perf_counter() - started
        record["phase"] = "evidence"
        counts = Counter((item["mrope"]["N"], item["local_heads"]) for item in record["forwards"])
        record["actual_shape_counts"] = [
            {"N": n, "local_heads": heads, "count": count}
            for (n, heads), count in sorted(counts.items())
        ]
        record["loaded_after"] = loaded_gpu_libraries()
        if os.environ.get("FINALS_DEEP_IDENTIFY") == "1":
            libraries = {}
            for name in record["loaded_after"]["dsos"]:
                path = Path(name)
                for stem in ("_infinilm", "libinfinicore_cpp_api", "libinfiniop", "libinfinirt", "libinfiniccl"):
                    if path.name.startswith(stem + "."):
                        hashcode = sha256(path.resolve(strict=True))
                        if stem in libraries and libraries[stem] != hashcode:
                            raise ValueError(f"multiple loaded versions of {stem}")
                        libraries[stem] = hashcode
            record["native_hashes"] = libraries
            record["build_pair"] = [os.environ.get("FINALS_DEEP_STOCK_SHA"), os.environ.get("FINALS_DEEP_CANDIDATE_SHA")]
        if (not output_path.is_file() or output_path.stat().st_size == 0 or
                len(record["forwards"]) not in ((49,50) if parsed.steps == 50 else (9 if parsed.steps == 10 else parsed.steps,))):
            raise ValueError("missing generated video or one DiT forward record per requested step")
        if args.trace != "none" and not record.get("trace_file"):
            raise ValueError("requested trace scope did not execute")
        record["video_sha256"] = sha256(output_path)
        record["phase"] = "complete"
        record["status"] = "DEVICE_GENERATION_COMPLETED_QUALITY_PENDING"
    except BaseException as error:
        record.update(error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        write_json(args.out / "run.json", record)


if __name__ == "__main__":
    run(parse())
