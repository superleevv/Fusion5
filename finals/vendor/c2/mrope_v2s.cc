#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "mrope_v2s.h"

#include "../nvidia/mrope_nvidia.cuh"
#include "../../../handle.h"
#include "mrope_v2s_abi.hpp"
#include "mrope_v2s_object.hpp"
#include "ninetoothed.h"
#include "launch_arguments.h"
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <vector>

namespace op::mrope::ninetoothed_v2s {
namespace {
struct RuntimeApi {
    using GetDevice = decltype(&hipGetDevice);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    // Still needed for the same-instance/context contract on the fixed DTK.
    using GetContext = decltype(&hipCtxGetCurrent);
#pragma GCC diagnostic pop
    using StreamGetFlags = decltype(&hipStreamGetFlags);
    using ModuleLoadData = decltype(&hipModuleLoadData);
    using ModuleGetFunction = decltype(&hipModuleGetFunction);
    using ModuleUnload = decltype(&hipModuleUnload);
    using ModuleLaunch = decltype(&hipModuleLaunchKernel);

    void *library{};
    GetDevice get_device{};
    GetContext get_context{};
    StreamGetFlags stream_get_flags{};
    ModuleLoadData module_load_data{};
    ModuleGetFunction module_get_function{};
    ModuleUnload module_unload{};
    ModuleLaunch module_launch{};
    hipModule_t module{};
    hipFunction_t function{};
    hipCtx_t context{};
    int device{-1};

    ~RuntimeApi() {
        if (module && module_unload) {
            const auto status = module_unload(module);
            if (status != hipSuccess) std::fprintf(stderr, "MRoPE V2-S HIP cleanup hipModuleUnload status=%d\n", status);
        }
        if (library) dlclose(library);
    }
};

std::string basename(const std::string &path) {
    const auto slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

bool hipRuntimeName(const std::string &path) {
    const auto name = basename(path);
    return name.rfind("libamdhip64.so", 0) == 0 || name.rfind("libgalaxyhip.so", 0) == 0;
}

std::string mappedRuntimePath() {
    std::ifstream maps("/proc/self/maps");
    if (!maps) throw std::runtime_error("cannot read /proc/self/maps for existing HIP runtime");
    std::map<std::string, std::string> candidates;
    std::string line;
    while (std::getline(maps, line)) {
        std::istringstream fields(line);
        std::string range, perms, offset, device, inode;
        if (!(fields >> range >> perms >> offset >> device >> inode)) continue;
        std::string path;
        std::getline(fields, path);
        const auto first = path.find_first_not_of(' ');
        if (first == std::string::npos) continue;
        path.erase(0, first);
        if (!hipRuntimeName(path)) continue;
        if (path.size() > 10 && path.compare(path.size() - 10, 10, " (deleted)") == 0)
            throw std::runtime_error("mapped HIP runtime has been deleted: " + path);
        if (path.empty() || path[0] != '/') throw std::runtime_error("HIP mapping is not absolute");
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) throw std::runtime_error("cannot stat mapped HIP runtime: " + path);
        const auto colon = device.find(':');
        if (colon == std::string::npos ||
            major(st.st_dev) != std::stoul(device.substr(0, colon), nullptr, 16) ||
            minor(st.st_dev) != std::stoul(device.substr(colon + 1), nullptr, 16) ||
            static_cast<unsigned long long>(st.st_ino) != std::stoull(inode))
            throw std::runtime_error("mapped HIP runtime device/inode changed: " + path);
        const auto key = device + ":" + inode;
        char resolved[4096];
        if (!realpath(path.c_str(), resolved)) throw std::runtime_error("cannot resolve mapped HIP runtime");
        candidates.emplace(key, resolved);
    }
    if (candidates.size() != 1)
        throw std::runtime_error("expected exactly one Torch-mapped ROCm/Hygon HIP runtime; found " + std::to_string(candidates.size()));
    return candidates.begin()->second;
}

template <typename T>
T ownedSymbol(void *library, const char *name, const std::string &path) {
    void *symbol = dlsym(library, name);
    if (!symbol) throw std::runtime_error(std::string("mapped HIP runtime misses ") + name + ": " + dlerror());
    Dl_info owner{};
    if (!dladdr(symbol, &owner) || !owner.dli_fname)
        throw std::runtime_error(std::string("dladdr cannot establish owner for ") + name);
    char resolved[4096];
    if (!realpath(owner.dli_fname, resolved) || path != resolved)
        throw std::runtime_error(std::string("HIP symbol is not owned by selected mapped runtime: ") + name);
    return reinterpret_cast<T>(symbol);
}

struct RuntimeCache {
    std::mutex mutex;
    std::map<std::pair<int, uintptr_t>, std::unique_ptr<RuntimeApi>> instances;
};

RuntimeCache &runtimeCache() {
    // Intentionally process-lifetime: queued launches must never outlive the
    // module or the RTLD_NOLOAD reference. The cache contains one H3 object per
    // (device, HIP context); it does not dlclose or unload code per descriptor.
    static auto *cache = new RuntimeCache();
    return *cache;
}

RuntimeApi &loadRuntime(int expectedDevice) {
    const auto path = mappedRuntimePath();
    void *library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!library) throw std::runtime_error(std::string("RTLD_NOLOAD of mapped HIP runtime failed: ") + dlerror());
    auto api = std::make_unique<RuntimeApi>();
    api->library = library;
    api->get_device = ownedSymbol<RuntimeApi::GetDevice>(library, "hipGetDevice", path);
    api->get_context = ownedSymbol<RuntimeApi::GetContext>(library, "hipCtxGetCurrent", path);
    api->stream_get_flags = ownedSymbol<RuntimeApi::StreamGetFlags>(library, "hipStreamGetFlags", path);
    api->module_load_data = ownedSymbol<RuntimeApi::ModuleLoadData>(library, "hipModuleLoadData", path);
    api->module_get_function = ownedSymbol<RuntimeApi::ModuleGetFunction>(library, "hipModuleGetFunction", path);
    api->module_unload = ownedSymbol<RuntimeApi::ModuleUnload>(library, "hipModuleUnload", path);
    api->module_launch = ownedSymbol<RuntimeApi::ModuleLaunch>(library, "hipModuleLaunchKernel", path);
    hipError_t status = api->get_device(&api->device);
    if (status != 0) throw std::runtime_error("hipGetDevice failed with HIP error " + std::to_string(status));
    if (api->device != expectedDevice) throw std::runtime_error("InfiniCore handle device differs from current HIP device");
    status = api->get_context(&api->context);
    if (status != 0) throw std::runtime_error("hipCtxGetCurrent failed with HIP error " + std::to_string(status));
    const auto key = std::make_pair(api->device, reinterpret_cast<uintptr_t>(api->context));
    auto &cache = runtimeCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto &instances = cache.instances;
    auto found = instances.find(key);
    if (found != instances.end()) return *found->second;
    status = api->module_load_data(&api->module, generated::kHsaco);
    if (status != 0) throw std::runtime_error("hipModuleLoadData failed with HIP error " + std::to_string(status));
    status = api->module_get_function(&api->function, api->module, generated::kKernelSymbol);
    if (status != 0) {
        const auto cleanup = api->module_unload(api->module);
        if (cleanup != hipSuccess) std::fprintf(stderr, "MRoPE V2-S HIP setup cleanup hipModuleUnload status=%d\n", cleanup);
        api->module = nullptr;
        throw std::runtime_error("hipModuleGetFunction failed with HIP error " + std::to_string(status));
    }
    std::fprintf(stderr, "MRoPE V2-S HIP module loaded runtime=%s device=%d context=%p symbol=%s hsaco_sha256=%s\n",
        path.c_str(), api->device, static_cast<void *>(api->context), generated::kKernelSymbol, generated::kHsacoSha256);
    auto *result = api.get();
    instances.emplace(key, std::move(api));
    return *result;
}

struct View {
    void *data{};
    std::array<uint64_t, 3> shape{1, 1, 1};
    std::array<int64_t, 3> strides{0, 0, 0};
    unsigned rank{};
    NineToothedTensor tensor() {
        return {data, shape.data(), strides.data()};
    }
};

void addView(std::array<View, 15> &views, size_t index, void *data,
             std::initializer_list<uint64_t> shape,
             std::initializer_list<int64_t> strides) {
    if (index >= views.size() || shape.size() != strides.size() || shape.size() > 3)
        throw std::runtime_error("invalid generated NineToothed view contract");
    auto &view = views[index];
    view.data = data;
    view.rank = static_cast<unsigned>(shape.size());
    std::copy(shape.begin(), shape.end(), view.shape.begin());
    std::copy(strides.begin(), strides.end(), view.strides.begin());
}

std::array<View, 15> makeViews(const MRoPEInfo &info, void *q_out, void *k_out,
                               const void *q, const void *k, const void *cos,
                               const void *sin, const void *positions) {
    const uint64_t n = info.num_tokens, hq = info.num_q_heads, hk = info.num_kv_heads;
    auto *qbytes = static_cast<const uint8_t *>(q);
    auto *kbytes = static_cast<const uint8_t *>(k);
    auto *oqbytes = static_cast<uint8_t *>(q_out);
    auto *okbytes = static_cast<uint8_t *>(k_out);
    constexpr size_t itemBytes = 2; // eligible path is BF16 only
    std::array<View, 15> v{};
    addView(v, 0, const_cast<uint8_t *>(qbytes), {n,hq,48}, {info.q_stride_token,info.q_stride_head,1});
    addView(v, 1, const_cast<uint8_t *>(qbytes + 48*itemBytes), {n,hq,48}, {info.q_stride_token,info.q_stride_head,1});
    addView(v, 2, const_cast<uint8_t *>(qbytes + 96*itemBytes), {n,hq,32}, {info.q_stride_token,info.q_stride_head,1});
    addView(v, 3, const_cast<uint8_t *>(kbytes), {n,hk,48}, {info.k_stride_token,info.k_stride_head,1});
    addView(v, 4, const_cast<uint8_t *>(kbytes + 48*itemBytes), {n,hk,48}, {info.k_stride_token,info.k_stride_head,1});
    addView(v, 5, const_cast<uint8_t *>(kbytes + 96*itemBytes), {n,hk,32}, {info.k_stride_token,info.k_stride_head,1});
    addView(v, 6, const_cast<void *>(cos), {n,48}, {info.cos_stride_position,1});
    addView(v, 7, const_cast<void *>(sin), {n,48}, {info.sin_stride_position,1});
    addView(v, 8, const_cast<void *>(positions), {n}, {info.positions_stride_token});
    addView(v, 9, oqbytes, {n,hq,48}, {info.q_out_stride_token,info.q_out_stride_head,1});
    addView(v,10, oqbytes + 48*itemBytes, {n,hq,48}, {info.q_out_stride_token,info.q_out_stride_head,1});
    addView(v,11, oqbytes + 96*itemBytes, {n,hq,32}, {info.q_out_stride_token,info.q_out_stride_head,1});
    addView(v,12, okbytes, {n,hk,48}, {info.k_out_stride_token,info.k_out_stride_head,1});
    addView(v,13, okbytes + 48*itemBytes, {n,hk,48}, {info.k_out_stride_token,info.k_out_stride_head,1});
    addView(v,14, okbytes + 96*itemBytes, {n,hk,32}, {info.k_out_stride_token,info.k_out_stride_head,1});
    return v;
}

infiniStatus_t launch(RuntimeApi &api, const MRoPEInfo &info, void *q_out,
                      void *k_out, const void *q, const void *k,
                      const void *cos, const void *sin, const void *positions,
                      void *stream) {
    hipDevice_t device = -1; hipCtx_t context = nullptr;
    hipError_t status = api.get_device(&device);
    if (status != 0 || device != api.device) {
        std::fprintf(stderr, "MRoPE V2-S HIP prelaunch hipGetDevice status=%d device=%d expected=%d\n", status, device, api.device);
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    status = api.get_context(&context);
    if (status != 0 || context != api.context) {
        std::fprintf(stderr, "MRoPE V2-S HIP prelaunch hipCtxGetCurrent status=%d context=%p expected=%p\n", status, static_cast<void *>(context), static_cast<void *>(api.context));
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    if (stream != nullptr) {
        unsigned flags = 0;
        status = api.stream_get_flags(static_cast<hipStream_t>(stream), &flags);
        if (status != 0) {
            std::fprintf(stderr, "MRoPE V2-S HIP prelaunch hipStreamGetFlags status=%d stream=%p\n", status, stream);
            return INFINI_STATUS_INTERNAL_ERROR;
        }
    }
    auto views = makeViews(info, q_out, k_out, q, k, cos, sin, positions);
    std::array<NineToothedTensor, 15> descriptors;
    for (size_t i = 0; i < descriptors.size(); ++i) descriptors[i] = views[i].tensor();
    // HIP kernelParams is an array of addresses, including the two null
    // scratch slots present in the actual gfx906 HSA metadata. M4's proven
    // Host adapter passes these explicitly; a shorter array is not safe.
    static_assert(generated::kHiddenScratchArgs == 2);
    std::array<unsigned, 15> ranks{};
    for (size_t i = 0; i < ranks.size(); ++i) ranks[i] = views[i].rank;
    LaunchArguments arguments;
    if (!arguments.pack(descriptors, ranks)) return INFINI_STATUS_INTERNAL_ERROR;
    const unsigned grid = static_cast<unsigned>(info.num_tokens * ((info.num_q_heads + generated::kHeadTile - 1) / generated::kHeadTile));
    status = api.module_launch(api.function, grid, 1, 1,
        generated::kBlockX, 1, 1, 0, static_cast<hipStream_t>(stream), arguments.parameters.data(), nullptr);
    if (status != 0) std::fprintf(stderr, "MRoPE V2-S HIP launch symbol=%s status=%d grid=%u block=%u stream=%p\n",
                                  generated::kKernelSymbol, status, grid, generated::kBlockX, stream);
    return status == 0 ? INFINI_STATUS_SUCCESS : INFINI_STATUS_INTERNAL_ERROR;
}

struct Range { uintptr_t begin; uintptr_t end; };
Range range(const void *p, size_t elements, size_t itemBytes) {
    const auto begin = reinterpret_cast<uintptr_t>(p);
    return {begin, begin + elements * itemBytes};
}
bool overlap(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

bool aliases(const MRoPEInfo &i, void *qo, void *ko, const void *q, const void *k,
             const void *cos, const void *sin, const void *pos) {
    const size_t qspan=(i.num_tokens-1)*i.q_stride_token+(i.num_q_heads-1)*i.q_stride_head+i.head_size;
    const size_t kspan=(i.num_tokens-1)*i.k_stride_token+(i.num_kv_heads-1)*i.k_stride_head+i.head_size;
    const size_t qout=(i.num_tokens-1)*i.q_out_stride_token+(i.num_q_heads-1)*i.q_out_stride_head+i.head_size;
    const size_t kout=(i.num_tokens-1)*i.k_out_stride_token+(i.num_kv_heads-1)*i.k_out_stride_head+i.head_size;
    const size_t cspan=(i.num_tokens-1)*i.cos_stride_position+i.half_rotary_dim;
    const size_t sspan=(i.num_tokens-1)*i.sin_stride_position+i.half_rotary_dim;
    std::array<Range,5> inputs={range(q,qspan,2),range(k,kspan,2),range(cos,cspan,2),range(sin,sspan,2),range(pos,i.num_tokens,8)};
    const Range qr=range(qo,qout,2), kr=range(ko,kout,2);
    if (overlap(qr,kr)) return true;
    for (const auto &r:inputs) if(overlap(qr,r)||overlap(kr,r)) return true;
    return false;
}

bool v2Eligible(const MRoPEInfo &i) {
    return i.data_type == INFINI_DTYPE_BF16 && i.position_type == INFINI_DTYPE_I64 &&
        i.num_tokens > 0 && i.max_position_embeddings == i.num_tokens &&
        (i.num_tokens == 1 || i.num_tokens == 32 || i.num_tokens == 256 || i.num_tokens == 2048) &&
        i.num_q_heads == 56 && i.num_kv_heads == 56 && i.head_size == 128 && i.rotary_dim == 96 &&
        i.half_rotary_dim == 48 && i.section_t == 16 && i.section_h == 16 && i.section_w == 16 && !i.interleaved &&
        !i.positions_has_axes && i.q_stride_token == 56*128 && i.k_stride_token == 56*128 &&
        i.q_out_stride_token == 56*128 && i.k_out_stride_token == 56*128 &&
        i.q_stride_head == 128 && i.k_stride_head == 128 &&
        i.q_out_stride_head == 128 && i.k_out_stride_head == 128 &&
        i.cos_stride_position == 96 && i.sin_stride_position == 96 &&
        i.positions_stride_token == 1;
}
} // namespace

struct Descriptor::Opaque {
    nvidia::Descriptor *baseline{};
    RuntimeApi *runtime{};
};

Descriptor::~Descriptor() {
    if (_opaque) {
        delete _opaque->baseline;
        delete _opaque;
    }
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle, Descriptor **desc_ptr,
    infiniopTensorDescriptor_t q_out_desc, infiniopTensorDescriptor_t k_out_desc,
    infiniopTensorDescriptor_t q_desc, infiniopTensorDescriptor_t k_desc,
    infiniopTensorDescriptor_t cos_desc, infiniopTensorDescriptor_t sin_desc,
    infiniopTensorDescriptor_t positions_desc, int head_size, int rotary_dim,
    int section_t, int section_h, int section_w, bool interleaved) {
    auto info = MRoPEInfo::create(q_out_desc,k_out_desc,q_desc,k_desc,cos_desc,sin_desc,
        positions_desc,head_size,rotary_dim,section_t,section_h,section_w,interleaved);
    CHECK_RESULT(info);
    auto infoValue = info.take();
    nvidia::Descriptor *baseline = nullptr;
    auto status = nvidia::Descriptor::create(handle, &baseline, q_out_desc, k_out_desc,
        q_desc, k_desc, cos_desc, sin_desc, positions_desc, head_size, rotary_dim,
        section_t, section_h, section_w, interleaved);
    if (status != INFINI_STATUS_SUCCESS) return status;
    RuntimeApi *runtime = nullptr;
    if (v2Eligible(infoValue)) {
        try { runtime = &loadRuntime(handle->device_id); }
        catch (const std::exception &error) {
            std::fprintf(stderr, "MRoPE V2-S descriptor setup failed: %s\n", error.what());
            delete baseline;
            return INFINI_STATUS_INTERNAL_ERROR;
        }
    }
    auto *opaque = new Opaque{baseline,runtime};
    *desc_ptr = new Descriptor(infoValue, baseline->workspaceSize(), opaque,
                               handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(void *workspace, size_t workspace_size,
    void *q_out, void *k_out, const void *q, const void *k, const void *cos,
    const void *sin, const void *positions, void *stream) const {
    if (_opaque->runtime && (!q_out || !k_out || !q || !k || !cos || !sin || !positions))
        return INFINI_STATUS_NULL_POINTER;
    const char *disable = std::getenv("INFINIOP_MROPE_V2S_DISABLE");
    const bool forceBaseline = disable && std::strcmp(disable, "1") == 0;
    const bool useV2 = _opaque->runtime && !forceBaseline &&
                      !aliases(_info,q_out,k_out,q,k,cos,sin,positions);
    const char *trace = std::getenv("INFINIOP_MROPE_V2S_TRACE");
    if (trace && std::strcmp(trace, "1") == 0)
        std::fprintf(stderr, "MRoPE_DISPATCH path=%s N=%zu HQ=%zu HK=%zu stream=%p forced_baseline=%d\n",
                     useV2 ? "v2s" : "baseline", _info.num_tokens, _info.num_q_heads,
                     _info.num_kv_heads, stream, int(forceBaseline));
    if (useV2)
        return launch(*_opaque->runtime,_info,q_out,k_out,q,k,cos,sin,positions,stream);
    return _opaque->baseline->calculate(workspace,workspace_size,q_out,k_out,
        q,k,cos,sin,positions,stream);
}
} // namespace op::mrope::ninetoothed_v2s
