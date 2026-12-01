#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <link.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace finals_indexed::detail {

inline bool isHipRuntime(const char *path) {
    const char *name = std::strrchr(path, '/');
    name = name ? name + 1 : path;
    for (const char *stem : {"libgalaxyhip.so", "libamdhip64.so"}) {
        const auto size = std::strlen(stem);
        if (std::strncmp(name, stem, size) == 0 && (name[size] == '.' || name[size] == '\0')) return true;
    }
    return false;
}

inline std::string canonicalRuntime(const char *name) {
    if (!name || name[0] != '/') throw std::runtime_error("indexed HIP DSO must have an absolute path");
    const std::unique_ptr<char, decltype(&std::free)> path(realpath(name, nullptr), &std::free);
    if (!path) throw std::runtime_error("indexed HIP DSO realpath failed");
    return path.get();
}

struct HipApi {
    void *library{};
    std::string path;
    decltype(&hipGetDevice) device{};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    decltype(&hipCtxGetCurrent) context{};
#pragma GCC diagnostic pop
    decltype(&hipStreamGetFlags) stream_flags{};
    decltype(&hipModuleLoadData) load{};
    decltype(&hipModuleGetFunction) symbol{};
    decltype(&hipModuleUnload) unload{};
    decltype(&hipModuleLaunchKernel) launch{};

    HipApi() = default;
    HipApi(const HipApi &) = delete;
    HipApi &operator=(const HipApi &) = delete;
    ~HipApi() { if (library) dlclose(library); }
};

inline void hipCheck(hipError_t status, const char *stage) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string("Indexed HIP ") + stage + ": " + std::to_string(status));
    }
}

template<typename Symbol>
inline Symbol ownedHipSymbol(const HipApi &api, const char *name, std::uintptr_t base) {
    void *symbol = dlsym(api.library, name);
    Dl_info info{};
    if (!symbol || !dladdr(symbol, &info) ||
        reinterpret_cast<std::uintptr_t>(info.dli_fbase) != base ||
        canonicalRuntime(info.dli_fname) != api.path) {
        throw std::runtime_error(std::string("indexed HIP symbol ownership mismatch: ") + name);
    }
    return reinterpret_cast<Symbol>(symbol);
}

inline HipApi &hipApi() {
    static auto *runtime = [] {
        struct Mapping {
            const char *name{};
            std::uintptr_t base{};
            unsigned count{};
        } mapped;
        dl_iterate_phdr([](dl_phdr_info *info, std::size_t, void *state) -> int {
            auto &mapping = *static_cast<Mapping *>(state);
            if (!info->dlpi_name || !isHipRuntime(info->dlpi_name)) return 0;
            if (++mapping.count != 1) return 1;
            mapping.name = info->dlpi_name;
            mapping.base = info->dlpi_addr;
            return 0;
        }, &mapped);
        if (mapped.count != 1) throw std::runtime_error("indexed requires one mapped GalaxyHIP/ROCm runtime");
        auto api = std::make_unique<HipApi>();
        api->path = canonicalRuntime(mapped.name);
        api->library = dlopen(api->path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        if (!api->library) throw std::runtime_error("indexed existing HIP RTLD_NOLOAD failed");
        api->device = ownedHipSymbol<decltype(api->device)>(*api, "hipGetDevice", mapped.base);
        api->context = ownedHipSymbol<decltype(api->context)>(*api, "hipCtxGetCurrent", mapped.base);
        api->stream_flags = ownedHipSymbol<decltype(api->stream_flags)>(*api, "hipStreamGetFlags", mapped.base);
        api->load = ownedHipSymbol<decltype(api->load)>(*api, "hipModuleLoadData", mapped.base);
        api->symbol = ownedHipSymbol<decltype(api->symbol)>(*api, "hipModuleGetFunction", mapped.base);
        api->unload = ownedHipSymbol<decltype(api->unload)>(*api, "hipModuleUnload", mapped.base);
        api->launch = ownedHipSymbol<decltype(api->launch)>(*api, "hipModuleLaunchKernel", mapped.base);
        // Keep the sole instance pinned across queued work.
        return api.release();
    }();
    return *runtime;
}

struct Kernel {
    hipModule_t module{};
    hipFunction_t function{};
};

inline hipFunction_t functionFor(HipApi &api, const Object &object,
                                 int device, hipCtx_t context) {
    using Key = std::tuple<const Object *, int, std::uintptr_t>;
    struct Cache {
        std::mutex mutex;
        std::map<Key, Kernel> loaded;
    };
    // Bound by immutable catalog entries and the model's devices/contexts.
    // Queue lifetime can extend beyond any individual tensor or model wrapper.
    static auto *cache = new Cache();
    const auto key = std::make_tuple(&object, device, reinterpret_cast<std::uintptr_t>(context));
    const std::lock_guard<std::mutex> lock(cache->mutex);
    const auto found = cache->loaded.find(key);
    if (found != cache->loaded.end()) return found->second.function;
    Kernel kernel;
    hipCheck(api.load(&kernel.module, object.image), "hipModuleLoadData");
    try {
        hipCheck(api.symbol(&kernel.function, kernel.module, object.symbol), "hipModuleGetFunction");
        hipCtx_t actual{};
        hipCheck(api.context(&actual), "hipCtxGetCurrent after module load");
        if (actual != context) throw std::runtime_error("indexed HIP context changed during module load");
        cache->loaded.emplace(key, kernel);
    } catch (...) {
        const auto code = api.unload(kernel.module);
        if (code != hipSuccess) std::fprintf(stderr, "INDEXED_HIP_UNLOAD_ERROR %d\n", static_cast<int>(code));
        throw;
    }
    std::fprintf(stderr, "INDEXED_HIP_MODULE device=%d context=%p symbol=%s sha256=%s runtime=%s\n",
                 device, static_cast<void *>(context), object.symbol, object.sha256, api.path.c_str());
    return kernel.function;
}

inline void launchObject(const Object &object, int expected_device, void *stream, void **params) {
    auto &api = hipApi();
    int device = -1;
    hipCtx_t context{};
    hipCheck(api.device(&device), "hipGetDevice");
    if (device != expected_device) throw std::runtime_error("indexed InfiniCore/HIP device mismatch");
    hipCheck(api.context(&context), "hipCtxGetCurrent");
    const auto hip_stream = static_cast<hipStream_t>(stream);
    if (hip_stream != nullptr) {
        unsigned flags = 0;
        hipCheck(api.stream_flags(hip_stream, &flags), "hipStreamGetFlags");
    }
    const auto function = functionFor(api, object, device, context);
    hipCheck(api.launch(function, object.grid, 1, 1, object.block, 1, 1,
                        0, hip_stream, params, nullptr), "hipModuleLaunchKernel");
}

} // namespace finals_indexed::detail
