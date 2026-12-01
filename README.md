# Fusion5：MiniMax-H3 海光 DCU 决赛优化与复现指南

本仓库面向 InfiniFabric 单节点 8 卡海光 BW（gfx936），提供 MiniMax-H3 FL2VA 推理优化源码及逐步复现命令。以下命令在同一个 **Linux Bash 会话**中执行，使用测评人员指定的 Git Commit，不依赖队员个人工作目录或预先编译的私有动态库。

> 本文第 1–8 节为决赛复现指南。文末的初赛说明仅供历史参考，不应混用其中的依赖版本、仓库地址及运行入口。

## 1. 优化内容与源码组织

| 模块 | 决赛优化 | 源码位置 |
|---|---|---|
| DiT AdaLN | NineToothed Indexed AdaLN W2 | `InfiniLM/csrc/models/minimax_h3/` |
| DiT Residual | Indexed Gated Residual W2 | `InfiniLM/csrc/models/minimax_h3/` |
| MRoPE | NineToothed MRoPE V3 W1 | `finals/compile_nt.py`、`finals/integrate_mrope.py` |
| DiT Attention | R31 Fused Scale-Softmax W8 | `InfiniCore/src/infinicore/ops/multi_head_attention/hygon/` |
| Video VAE | 多设备时间维并行解码、Spatial Batching B=3 | `fusion5/yz_vae.py` |
| VAE Attention | 海光适配版 Flash Attention | `fusion5/profile_flash2.py` |

Indexed AdaLN、Gated Residual 和 R31 的设备对象已嵌入源码 Header，默认构建直接使用它们。MRoPE V3 W1 在编译 InfiniCore 前现场 AOT 生成并接入 Dispatcher。NineToothed 源码已纳入 `third_party/ninetoothed/`，固定版本为 `a63477cdbfbf6dec532a29f75109efac8bc42458`。

## 2. 获取源码与配置环境

环境要求：Linux x86_64、8 张 gfx936 DCU、DTK 26.04、Python 3.11、海光适配版 PyTorch 2.9.0（C++11 ABI）、xmake、兼容的 C++ 编译器、Boost 1.92.0、Python 开发头文件及平台构建依赖。模型、厂商 Wheel 和工具链由测评环境提供，不随仓库分发。离线 xmake 包仓库需按平台配置。

```bash
set -eo pipefail
export WS="$(pwd -P)"

git clone https://github.com/superleevv/Fusion5.git "$WS/Projects"
cd "$WS/Projects"
# 在此检出测评指定的完整 Commit ID：git checkout --detach <COMMIT_ID>
git rev-parse HEAD

source /opt/dtk/env.sh
export PROJECT="$WS/Projects"
export CORE="$PROJECT/InfiniCore"
export LM="$PROJECT/InfiniLM"
export H3_MODEL="/public/home/aclsylqidf/shared/MiniMax-H3"
export FIRST_FRAME="$PROJECT/Golde33443.jpg"
export DTK_ROOT=/opt/dtk
export CUDA_HOME=/opt/dtk/cuda/cuda
export HYGON_ARCH=gfx936
export XMAKE_ROOT=y
export INFINILM_CXX11_ABI=1
export FINALS_HIP_INCLUDE=/opt/dtk-26.04/hip/include
export PATH="$CUDA_HOME/bin:$PATH"

# 根据平台实际资源路径修改以下两个值
export WHEELHOUSE=/path/to/wheelhouse
export BOOST_ROOT=/path/to/boost_1_92_0

# 使用全新构建目录和独立安装前缀
export FUSION5_WORK="$WS/fusion5-build"
export INFINI_ROOT="$FUSION5_WORK/install"
export TMPDIR="$FUSION5_WORK/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export LC_ALL=C
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export BUILD_JOBS=4

mkdir -p "$INFINI_ROOT" "$TMPDIR" "$FUSION5_WORK/logs"
test -d "$H3_MODEL/diffusers"
test -f "$FIRST_FRAME"
test -d "$WHEELHOUSE"
test -f "$BOOST_ROOT/boost/version.hpp"
test -f "$FINALS_HIP_INCLUDE/hip/hip_runtime_api.h"
```

## 3. 安装依赖并验证 DCU 环境

依赖版本以 [`requirements-dcu.txt`](requirements-dcu.txt) 为准，其中包含厂商版 torchvision、Triton、Flash Attention，以及 diffusers、transformers、accelerate、NumPy、SymPy、SciPy、scikit-image、AV、imageio、safetensors 和 pybind11。不得覆盖平台原装的海光 PyTorch。

```bash
export PLATFORM_TORCH="$(python3 -c 'import torch; print(torch.__file__)')"
TORCH_VERSION="$(python3 -c 'import importlib.metadata as m; print(m.version("torch"))')"
python3 -m venv --system-site-packages "$FUSION5_WORK/venv"
source "$FUSION5_WORK/venv/bin/activate"
printf 'torch==%s\n' "$TORCH_VERSION" > "$FUSION5_WORK/torch-constraint.txt"

python -m pip install --no-index --find-links "$WHEELHOUSE" \
    --constraint "$FUSION5_WORK/torch-constraint.txt" \
    --requirement "$PROJECT/requirements-dcu.txt"

python - <<'PY'
import os, sys, torch, triton, importlib.util
from pathlib import Path
assert sys.version_info[:2] == (3, 11)
assert torch.__version__.split('+')[0] == '2.9.0'
assert torch.version.hip and torch.compiled_with_cxx11_abi()
assert Path(torch.__file__).resolve() == Path(os.environ['PLATFORM_TORCH']).resolve()
assert torch.cuda.device_count() == 8
assert triton.__version__.split('+')[0] == '3.5.1'
for i in range(8):
    p = torch.cuda.get_device_properties(i)
    assert p.gcnArchName.split(':')[0] == 'gfx936'
    print(i, p.name, p.gcnArchName)
fa = importlib.util.find_spec('flash_attn_2_cuda')
assert fa and fa.origin and Path(fa.origin).is_file()
print('Torch:', torch.__version__, 'HIP:', torch.version.hip)
print('Triton:', triton.__version__, 'Flash Attention:', fa.origin)
print('FUSION5_DCU_ENV_PASS')
PY
```

## 4. MRoPE V3 W1 AOT 生成及源码接入

此步骤需要全新 Git checkout，且尚未生成 `finals_v3/`。固定计算形状为 N=8850、局部 H=7、head tile=8、tokens=1、warps=1、BF16、RoPE cache stride=96。

```bash
export FINALS_DIR="$PROJECT/finals"
export NT_SOURCE="$PROJECT/third_party/ninetoothed"
export CODEGEN="$FUSION5_WORK/codegen"
export PYTHONPATH="$FINALS_DIR:$NT_SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$CODEGEN"
cd "$PROJECT"

python -B - <<'PY'
import os
from pathlib import Path
from late.deep.source_lock import verify
commit = verify(Path(os.environ['NT_SOURCE']))
assert commit == 'a63477cdbfbf6dec532a29f75109efac8bc42458'
print('NINETOOTHED_SOURCE_PASS:', commit)
PY

python "$FINALS_DIR/compile_nt.py" \
    --nt-source "$NT_SOURCE" --verify-offline-source \
    --kind mrope --arch gfx936 --n 8850 --heads 7 \
    --tokens 1 --head-tile 8 --warps 1 --dtype bfloat16 \
    --cache-stride 96 --out "$CODEGEN/mrope"

sha256sum "$CODEGEN/mrope/device.hsaco"
cat "$CODEGEN/mrope/result.json"

python "$FINALS_DIR/integrate_mrope.py" \
    --projects "$PROJECT" --object "$CODEGEN/mrope" --release-source

python -B "$PROJECT/scripts/audit_embedded_kernels.py"
```

`integrate_mrope.py` 校验设备对象 ABI，生成 Host Adapter、嵌入式对象及必要的构建配置。该步骤会修改本次测评 checkout 内的源码，不需要将生成产物回传 GitHub。

## 5. 编译 InfiniCore 与 InfiniLM

```bash
export TORCH_LIB="$(python -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent / "lib")')"
export PYTHON_INCLUDE="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
export PYBIND_INCLUDE="$(python -c 'import pybind11; print(pybind11.get_include())')"
export CPATH="$BOOST_ROOT:$PYTHON_INCLUDE:$PYBIND_INCLUDE${CPATH:+:$CPATH}"
export CPLUS_INCLUDE_PATH="$FINALS_HIP_INCLUDE${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$TORCH_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$WHEELHOUSE"

# InfiniCore：MRoPE V3、R31 及原有 InfiniRT/InfiniOP/InfiniCCL
export XMAKE_CONFIGDIR="$FUSION5_WORK/xmake-core"
mkdir -p "$XMAKE_CONFIGDIR"
cd "$CORE"
xmake global --network=private
xmake f -y -m release --hygon-dcu=y --hygon-arch=gfx936 \
    --cuda="$CUDA_HOME" --ccl=y --aten=y --omp=y --ccache=n

xmake build -j "$BUILD_JOBS" infinicore_cpp_api
xmake install -y infinirt
xmake install -y infiniop
xmake install -y infiniccl
xmake install -y infinicore_cpp_api
xmake build -j "$BUILD_JOBS" _infinicore
xmake install -y _infinicore
python -m pip install -e "$CORE" --no-deps --no-build-isolation

# InfiniLM：Indexed AdaLN 和 Indexed Gated Residual
export XMAKE_CONFIGDIR="$FUSION5_WORK/xmake-lm"
mkdir -p "$XMAKE_CONFIGDIR"
cd "$LM"
xmake f -y -m release --ccache=n --cxx11-abi=1
xmake build -j "$BUILD_JOBS" _infinilm
xmake install -y _infinilm
python -m pip install -e "$LM" --no-deps --no-build-isolation

# 编译产物与运行时环境
export PYTHONPATH="$PROJECT/fusion5:$LM/python:$CORE/python:$NT_SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"
for LIB in libinfinirt.so libinfiniop.so libinfiniccl.so libinfinicore_cpp_api.so; do
    test -s "$INFINI_ROOT/lib/$LIB"
done
FUSION5_LM_SO="$(python - <<'PY'
import os
from pathlib import Path
p = Path(os.environ['LM']) / 'python/infinilm/lib'
matches = sorted(p.rglob('_infinilm.cpython-311-*.so'))
assert len(matches) == 1, matches
print(matches[0].resolve())
PY
)"
export FUSION5_LM_SO
test -s "$FUSION5_LM_SO"
ldd "$FUSION5_LM_SO" | tee "$FUSION5_WORK/logs/lm-ldd.log"
if grep -q 'not found' "$FUSION5_WORK/logs/lm-ldd.log"; then exit 1; fi
python -c 'import infinicore,infinilm; print(infinicore.__file__); print(infinilm.__file__)'
sha256sum "$INFINI_ROOT/lib/libinfiniop.so" \
    "$INFINI_ROOT/lib/libinfinicore_cpp_api.so" "$FUSION5_LM_SO" \
    > "$FUSION5_WORK/build-sha256.txt"
sha256sum -c "$FUSION5_WORK/build-sha256.txt"
```

## 6. FL2VA 推理与官方 SSIM 对比（50-step）

| 参数 | 值 |
|---|---|
| Prompt | A dog falls asleep |
| First frame | `Golde33443.jpg` |
| Resolution (Width × Height) | 768 × 928 |
| Frames | 124 |
| Seed | 42 |
| GPUs | 0,1,2,3,4,5,6,7 |
| Steps | 50 |
| Legacy | PyTorch MATH attention |
| Fusion5 | InfiniLM Native TP8 + 优化算子 + VAE 并行解码 + Flash Attention |

以下命令按照决赛最新标准执行 50-step 的 Legacy、Fusion5 和官方评分。两种实现必须采用相同的 768×928 分辨率、124 帧及 seed 42。完整优化推理必须使用 `fusion5/profile_flash2.py`，它加载 VAE 优化并调用官方 FL2VA CLI；直接运行原始 CLI 会遗漏 VAE 优化。

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
FA_SO_PATH="$(python - <<'PY'
import importlib.util
from pathlib import Path
spec = importlib.util.find_spec('flash_attn_2_cuda')
assert spec and spec.origin and Path(spec.origin).is_file()
print(Path(spec.origin).resolve())
PY
)"
export FA_SO_PATH
test -s "$FA_SO_PATH"
export OFFICIAL_CLI="$LM/examples/minimax_h3.py"
export COMPARATOR="$LM/examples/minimax_h3_compare.py"
export RUN_ROOT="$(mktemp -d /dev/shm/fusion5-final.XXXXXXXX)"
export TRITON_CACHE_DIR="$RUN_ROOT/triton-cache"
mkdir -p "$TRITON_CACHE_DIR"
cd "$LM"

for STEPS in 50; do
    ARGS=(
        fl2va
        "--model-path=$H3_MODEL/diffusers"
        "--text=A dog falls asleep"
        "--first-frame=$FIRST_FRAME"
        --gpus=0,1,2,3,4,5,6,7
        --num-frames=124
        "--steps=$STEPS"
        --seed=42 --height=928 --width=768
    )

    # Legacy PyTorch：关闭 Fusion5 分派，强制 MATH attention
    unset FINALS_INDEXED_LM FINALS_INDEXED_SHA
    export FINALS_INDEXED_ENABLE=0
    export FINALS_INDEXED_TRIPLE_ENABLE=0
    export FINALS_INDEXED_CORE_FUSE_ENABLE=0
    export FINALS_H3_GROUP_GATHER=0
    export FINALS_H3_ATTENTION_ALPHA=0
    export INFINIOP_MROPE_V3_ENABLE=0
    export INFINIOP_MROPE_V3_DISABLE=1

    python -u - "$OFFICIAL_CLI" "${ARGS[@]}" \
        --legacy --legacy-text-gpus=0,1,2,3 \
        --legacy-transformer-gpus=4,5,6,7 \
        "--output=$RUN_ROOT/legacy${STEPS}.mp4" \
        <<'PY' 2>&1 | tee "$RUN_ROOT/legacy${STEPS}.log"
import sys, runpy
from pathlib import Path
from torch.nn.attention import SDPBackend, sdpa_kernel
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
with sdpa_kernel(SDPBackend.MATH):
    runpy.run_path(sys.argv[0], run_name='__main__')
PY
    test -s "$RUN_ROOT/legacy${STEPS}.mp4"

    # Fusion5：启用正式优化分支并加载新编译的扩展
    export FINALS_INDEXED_LM="$FUSION5_LM_SO"
    export FINALS_INDEXED_SHA="$(sha256sum "$FINALS_INDEXED_LM" | cut -d' ' -f1)"
    export FINALS_INDEXED_ENABLE=1
    export FINALS_INDEXED_TRIPLE_ENABLE=0
    export FINALS_INDEXED_CORE_FUSE_ENABLE=0
    export FINALS_H3_GROUP_GATHER=0
    export FINALS_H3_ATTENTION_ALPHA=scale_softmax
    export INFINIOP_MROPE_V3_ENABLE=1
    unset INFINIOP_MROPE_V3_DISABLE

    python -u "$PROJECT/fusion5/profile_flash2.py" \
        --official-cli "$OFFICIAL_CLI" \
        --out "$RUN_ROOT/native${STEPS}" \
        --run-device -- "${ARGS[@]}" \
        2>&1 | tee "$RUN_ROOT/native${STEPS}.log"
    test -s "$RUN_ROOT/native${STEPS}/native.mp4"

    # 官方 FL2VA 视频相似度评分
    python "$COMPARATOR" \
        --model-path="$H3_MODEL/diffusers" --tasks=fl2va \
        --first-frame="$FIRST_FRAME" \
        --reference-fl2va-video="$RUN_ROOT/legacy${STEPS}.mp4" \
        --infinilm-fl2va-video="$RUN_ROOT/native${STEPS}/native.mp4" \
        2>&1 | tee "$RUN_ROOT/compare${STEPS}.log"

done
```

## 7. 检查优化分派并保存结果

```bash
# 检查日志中的分派、对象加载和 VAE 解码信息
for STEPS in 50; do
    grep -E 'INDEXED_HIP_MODULE|INDEXED_DISPATCH|MRoPE V3 HIP module loaded|R31_HIP_MODULE|H3_ATTENTION_DISPATCH|R48_|R49_|R53_|FLASH attention' \
        "$RUN_ROOT/native${STEPS}.log" || true
    cat "$RUN_ROOT/compare${STEPS}.log"
done

# /dev/shm 为临时空间：将视频、日志及运行收据复制至持久化目录
export RESULT_DIR="$FUSION5_WORK/results"
mkdir -p "$RESULT_DIR"
cp -a "$RUN_ROOT"/. "$RESULT_DIR"/
echo "RESULT_DIR=$RESULT_DIR"
```

检查官方比较器输出的 Size、Length 和 Average SSIM，并按实际比赛要求判定是否达标。日志中的设备对象加载并不单独证明所有调用均命中优化路径。正式测评仅采用 768×928、50 steps、124 帧、seed 42，以实际生成视频及官方比较器结果为准。


> **最新测评配置注意事项**：当前 Indexed AdaLN、Indexed Gated
> Residual、R31 Scale-Softmax 的嵌入式设备对象，以及 MRoPE
> V3 W1 的 AOT 配置，来源于原 N=8850 的优化场景。
> 新分辨率下实际 token 数量可能发生变化，需依据运行时张量形状
> 和分派日志确认优化命中情况。当前 Native MHA 和 Legacy MATH
> Attention 在更大分辨率下存在显存不足风险。
> 768×928、50-step 的完整推理性能及 SSIM 尚待设备实测。

## 8. 交付及验证状态

- 原决赛工程与 Git 基线的 7402 个基线文件内容一致。
- NineToothed 固定版本的 61 个文件通过源码锁核验。
- Indexed AdaLN W2、Indexed Gated Residual W2、R31 Scale-Softmax W8 三个嵌入式对象的完整 SHA256 与团队历史推理中加载的对象一致。
- 最终源码已完成 Mac 端静态集成验收；完整 DCU 编译、MRoPE V3 W1 的现场生成、厂商依赖与 NumPy 1.26.4 的兼容性、50-step 评分仍需在目标平台验证。
- 仓库 `scripts/` 中保留辅助工具；正式复现采用以上展开的命令，不要求执行一键复现 Shell 脚本。

---

## 附录：初赛原工程说明（仅供历史参考）

# InfiniCore / InfiniLM：MiniMax-H3 海光 DCU 测评指南

本仓库用于在 **InfiniFabric 单节点 8 卡海光 BW（gfx936）容器**中构建 InfiniCore、InfiniLM，并运行 **MiniMax-H3 FL2VA（首帧图像 + 文本生成视频/音频）** 测评。

本文提供从克隆代码、安装依赖、编译框架到执行 **Legacy（PyTorch 参考实现）**、**Native（InfiniLM 实现）**及视频相似度对比的命令。以下假设网络下载和软件包安装正常，不包含额外的安装验证或故障排查步骤。

> **前提**：测评容器已经配置可用的海光驱动、DTK/HIP、海光适配版 **PyTorch 2.9.0** 和 8 张 DCU。**不要通过通用 PyPI 的 `torch` 包覆盖容器提供的海光适配版 PyTorch。** MiniMax-H3 模型权重不在本仓库中，需使用平台共享路径或自行准备。

## 1. 目录与环境要求

仓库目录：

```text
Projects/
├── InfiniCore/          # 计算、运行时、通信及 Python 接口
├── InfiniLM/            # MiniMax-H3 推理实现与测评脚本
└── Golde33443.jpg       # 本仓库提供的 FL2VA 首帧
```

建议使用以下已使用过的环境配置：

| 组件 | 版本 / 要求 |
|---|---|
| 操作系统 | Linux x86_64 |
| GPU | 8 × 海光 BW，gfx936 |
| Python | 3.11.9 |
| PyTorch | 2.9.0，海光适配构建（由平台容器提供） |
| HIP | 6.3.26093（与平台镜像匹配） |
| DTK | 25.10.0-0，路径 `/opt/dtk` |
| 编译器 | Clang 17 或兼容的 C++17 编译器 |
| xmake | 3.0.5 |
| 构建依赖 | Boost（原恢复环境为 1.92.0）、pybind11、OpenMP、CMake |
| 模型 | MiniMax-H3 的 Diffusers 格式权重，含 `diffusers/model_index.json` |

下文中的命令均在同一个 Bash 会话中依次执行。

## 2. 获取仓库并配置路径

在计划存放项目的工作目录执行：

```bash
export WS="$(pwd -P)"
git clone https://github.com/superleevv/Projects.git "$WS/Projects"

export CORE="$WS/Projects/InfiniCore"
export LM="$WS/Projects/InfiniLM"
export INFINI_ROOT="$WS/.infini"

export DTK_ROOT=/opt/dtk
export HIP_PATH=/opt/dtk/hip
export ROCM_PATH=/opt/dtk
export HYGON_CUDA_HOME=/opt/dtk/cuda/cuda
export CUDA_HOME="$HYGON_CUDA_HOME"
export CUDA_PATH="$CUDA_HOME"
export HYGON_ARCH=gfx936
export PATH="$CUDA_HOME/bin:$PATH"

export PYTHON=python3
export XMAKE_ROOT=y
export INFINILM_CXX11_ABI="$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')"

# 在 InfiniFabric 上可使用下方共享模型路径；
# 如测评容器的挂载路径不同，仅修改 H3_MODEL。
export H3_MODEL="/public/home/aclsylqidf/shared/MiniMax-H3"
```

`H3_MODEL` 应指向 **MiniMax-H3 根目录**，实际传给推理脚本的是 `"$H3_MODEL/diffusers"`。首次拉取的是当前仓库 `main` 分支；当前仓库已包含所需的 `third_party/spdlog`、`third_party/json` 代码，不需要把仓库内的 `InfiniCore`、`InfiniLM` 当作独立 Git 仓库再次克隆。

## 3. 安装系统构建工具和 xmake

如果是 Debian/Ubuntu 系容器，且具有软件包安装权限，可安装通用构建工具：

```bash
apt-get update
apt-get install -y \
  git curl wget ca-certificates \
  build-essential clang cmake ninja-build pkg-config \
  python3-dev libomp-dev \
  libjpeg-dev libpng-dev zlib1g-dev \
  ffmpeg
```

安装指定版本的 xmake：

```bash
curl -fsSL https://xmake.io/shget.text | bash -s v3.0.5
source "$HOME/.xmake/profile"
```

**Boost、pybind11、OpenMP** 由 `InfiniCore/xmake.lua` 管理。正常联网构建时，xmake 会解析和安装其所需的构建包；Boost 的历史恢复版本为 **1.92.0**，但当前 `xmake.lua` 的 `add_requires("boost")` 未将版本写死。`spdlog` 与 `nlohmann/json` 已随仓库提供。

## 4. 安装全部 Python 依赖

Python 环境沿用容器预装的海光 PyTorch。以下版本优先按照 `restore_minimax_h3_unified_fast.sh` 的恢复记录固定，并补充 FL2VA 视频评测需要的依赖。

### 4.1 FL2VA 主依赖及兼容包

```bash
python3 -m pip install --user \
  janus==2.0.0 \
  xxhash==3.6.0 \
  diffusers==0.40.0 \
  accelerate==1.14.0 \
  av==16.0.1 \
  httpx==0.28.1 \
  httpcore==1.0.9 \
  h11==0.16.0 \
  anyio==4.15.1 \
  certifi==2026.10.23 \
  idna==3.20 \
  typing_extensions==4.16.0 \
  safetensors==0.8.0 \
  transformers==5.14.1 \
  huggingface-hub==1.28.0 \
  click==8.4.2 \
  hf-xet==1.5.2 \
  typer==0.20.0 \
  rich==14.2.0 \
  shellingham==1.5.4 \
  markdown-it-py==4.2.0 \
  Pygments==2.21.0 \
  mdurl==0.1.2 \
  "tokenizers>=0.22.0,<=0.23.0" \
  regex==2026.5.9 \
  einops==0.8.2
```

这里使用正常的 pip 依赖解析，为上述依赖自动安装必要的间接包。`transformers==5.14.1` 对 Tokenizers 有版本范围约束，因此没有沿用早期环境中的 `tokenizers==0.20.1`。

### 4.2 视频编码及对比评分依赖

```bash
python3 -m pip install --user \
  numpy==1.25.0 \
  Pillow==12.2.0 \
  scipy==1.11.4 \
  scikit-image==0.25.2 \
  lazy-loader==0.6 \
  imageio==2.37.0 \
  tifffile==2024.9.20 \
  networkx==3.6.1 \
  packaging==26.0 \
  imageio-ffmpeg \
  pytest==9.1.1
```

视频生成使用 `av`（PyAV）进行 MP4 编码；视频比较脚本使用 `av`、NumPy、Pillow、`scikit-image` 计算帧级 SSIM。其余为相关兼容、视频处理及测试工具依赖。

### 4.3 安装海光专用 Triton 和 FlashAttention

**必须使用海光软件包源**，不要把这里的包替换成普通 CUDA/NVIDIA wheel。

```bash
python3 -m pip install --user --no-deps \
  --no-cache-dir --only-binary=:all: \
  --index-url https://pypi.sourcefind.cn/release/dtk/+simple/ \
  "triton==3.5.1+das.opt1.dtk2604.torch290" \
  "flash-attn==2.6.1+das.opt1.dtk2604.torch290"
```

### 4.4 安装适配海光 PyTorch 的 torchvision 0.24.0

`torchvision` 涉及编译型算子，应使用与平台 PyTorch/DTK 匹配的版本。若容器**未预装兼容构建**，可从源码构建：

```bash
git clone --depth 1 --branch v0.24.0 \
  https://github.com/pytorch/vision.git \
  "$WS/vision-v0.24.0"

BUILD_VERSION=0.24.0 \
FORCE_CUDA=1 \
CUDA_HOME="$CUDA_HOME" \
MAX_JOBS=8 \
python3 -m pip install --user \
  --no-deps --no-build-isolation \
  "$WS/vision-v0.24.0"
```

此处的 `FORCE_CUDA=1` 采用海光 DTK 的 CUDA 兼容工具链编译，不表示应另装 NVIDIA CUDA。已提供适配版 `torchvision==0.24.0` 的容器可跳过该源码安装步骤。

## 5. 编译安装 InfiniCore

```bash
export TORCH_LIB="$(python3 -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent / "lib")')"
export LD_LIBRARY_PATH="$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$CORE"

xmake f -y -m release \
  --hygon-dcu=y \
  --hygon-arch=gfx936 \
  --cuda="$CUDA_HOME" \
  --ccl=y \
  --aten=y \
  --omp=y \
  --ccache=n

# 安装 InfiniRT / InfiniOP / InfiniCCL 及 C++ 接口
xmake build -j 16 infinicore_cpp_api
xmake install -y

# 构建并安装 Python 扩展
xmake build -j 16 _infinicore
xmake install -y _infinicore

python3 -m pip install --user -e "$CORE" --no-deps --no-build-isolation
```

编译选项中的 `--ccl=y` 要求容器的海光通信库/NCCL 兼容接口可用。

## 6. 编译安装 InfiniLM

```bash
cd "$LM"

xmake f -y -m release
xmake build -j 16 _infinilm
xmake install -y _infinilm

python3 -m pip install --user -e "$LM" --no-deps --no-build-isolation

export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$CORE/build/linux/x86_64/release:$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$LM/python:$CORE/python${PYTHONPATH:+:$PYTHONPATH}"
```

`INFINI_ROOT` 是两套框架共用的头文件和动态库安装位置；`INFINILM_CXX11_ABI` 使用第 2 节中从海光 PyTorch 取得的 ABI 设置。

## 7. 运行 MiniMax-H3 FL2VA

以下使用仓库自带的 `Golde33443.jpg`，在 **同一首帧、同一提示词、同一种子及生成参数**下分别运行 Legacy 和 Native。两次执行应分别独立启动，以便测评人员查看输出和终端计时信息。

```bash
export FIRST_FRAME="$WS/Projects/Golde33443.jpg"
export PROMPT="A dog falls asleep"
cd "$LM"
```

### 7.1 Legacy：纯 PyTorch 参考实现

```bash
python3 examples/minimax_h3.py fl2va \
  --model-path="$H3_MODEL/diffusers" \
  --text="$PROMPT" \
  --first-frame="$FIRST_FRAME" \
  --gpus=0,1,2,3,4,5,6,7 \
  --legacy \
  --legacy-text-gpus=0,1,2,3 \
  --legacy-transformer-gpus=4,5,6,7 \
  --num-frames=124 \
  --steps=10 \
  --seed=42 \
  --height=384 \
  --width=576 \
  --output="$WS/minimax_h3_fl2va_legacy.mp4"
```

### 7.2 Native：InfiniLM 实现

```bash
python3 examples/minimax_h3.py fl2va \
  --model-path="$H3_MODEL/diffusers" \
  --text="$PROMPT" \
  --first-frame="$FIRST_FRAME" \
  --gpus=0,1,2,3,4,5,6,7 \
  --num-frames=124 \
  --steps=10 \
  --seed=42 \
  --height=384 \
  --width=576 \
  --output="$WS/minimax_h3_fl2va_native.mp4"
```

上述两条命令仅以 `--legacy` 和 Legacy 专属设备分配参数区分运行后端。若正式测评要求使用 **50 steps**，则将两条命令中的 `--steps=10` **同时改为 `--steps=50`**，保持其余参数一致。

## 8. 对比两份生成视频

调用仓库自带的 `examples/minimax_h3_compare.py`，直接对已经生成的两份 MP4 评分，不再重新推理：

```bash
cd "$LM"

python3 examples/minimax_h3_compare.py \
  --model-path="$H3_MODEL/diffusers" \
  --tasks=fl2va \
  --reference-fl2va-video="$WS/minimax_h3_fl2va_legacy.mp4" \
  --infinilm-fl2va-video="$WS/minimax_h3_fl2va_native.mp4" \
  --output-dir="$WS/minimax_h3_comparison"
```

脚本输出包括视频帧尺寸、解码帧数及平均 SSIM。**完成视频生成不等于通过输出质量测评**；应以生成文件及比较结果为准。

## 9. 依赖版本说明

本 README 中固定版本主要取自已使用的 `restore_minimax_h3_unified_fast.sh`：

- **13 项基础 Python 包**：`janus`、`xxhash`、`diffusers`、`accelerate`、`av`、`httpx`、`httpcore`、`h11`、`anyio`、`certifi`、`idna`、`typing_extensions`、`safetensors`。
- **11 项兼容包**：`transformers`、`huggingface-hub`、`torchvision`、`click`、`hf-xet`、`typer`、`rich`、`shellingham`、`markdown-it-py`、`Pygments`、`mdurl`。
- **2 项海光专用包**：`triton`、`flash-attn`。
- **其他显式安装项**：`tokenizers`、`regex`、`einops`，以及第 4.2 节中的视频处理、评分和测试依赖。
- **平台基础依赖**：海光适配版 PyTorch、HIP、DTK、驱动和通信运行库由测评容器提供，不能照搬普通 CUDA 发行包。
- **构建依赖**：xmake 3.0.5；Boost、pybind11、OpenMP 通过 xmake 配置及系统编译工具链提供。

由于原恢复脚本在旧容器中直接使用了 AFS 内保存的 Wheel 和构建产物，本 README 将其转换为**面向全新容器的公开下载/源码编译流程**，不依赖原个人 AFS 存储路径。**该新容器安装流程尚未作为一条完整流水线重新实测。**

## 10. 项目参考

- [InfiniCore 源码与构建说明](./InfiniCore/README.md)
- [InfiniLM 源码与构建说明](./InfiniLM/README.md)
- [FL2VA 推理入口](./InfiniLM/examples/minimax_h3.py)
- [Legacy / Native 视频对比入口](./InfiniLM/examples/minimax_h3_compare.py)
- [Diffusers MiniMax-H3 支持](https://github.com/huggingface/diffusers/releases/tag/v0.40.0)
- [xmake 安装指南](https://xmake.io/guide/quick-start.html)
