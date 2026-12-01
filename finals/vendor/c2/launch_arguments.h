#pragma once
#include <array>
#include <cstdint>
#include "mrope_v2s_abi.hpp"
#include "ninetoothed.h"

namespace op::mrope::ninetoothed_v2s {
struct LaunchArguments {
    static_assert(sizeof(uintptr_t) == 8, "gfx906 kernarg pointers require a 64-bit host");
    static_assert(generated::kHiddenScratchArgs == 2);
    static constexpr size_t count = generated::kKernelArgCount + generated::kHiddenScratchArgs;
    std::array<uint64_t, count> storage{};
    std::array<void *, count> parameters{};
    LaunchArguments() = default;
    LaunchArguments(const LaunchArguments &) = delete;
    LaunchArguments &operator=(const LaunchArguments &) = delete;

    bool pack(const std::array<NineToothedTensor, 15> &views,
              const std::array<unsigned, 15> &ranks) {
        storage.fill(0);
        for (size_t i = 0; i < count; ++i) parameters[i] = &storage[i];
        for (size_t i = 0; i < generated::kKernelArgCount; ++i) {
            const auto &binding = generated::kKernelArgs[i];
            if (binding.source_index >= views.size()) return false;
            const auto &view = views[binding.source_index];
            if (binding.kind == 0) storage[i] = reinterpret_cast<uintptr_t>(view.data);
            else {
                if (binding.dim < 0 || static_cast<unsigned>(binding.dim) >= ranks[binding.source_index]) return false;
                if (binding.kind == 1 && view.shape) storage[i] = view.shape[binding.dim];
                else if (binding.kind == 2 && view.strides) storage[i] = static_cast<uint64_t>(view.strides[binding.dim]);
                else return false;
            }
        }
        // Explicit zero-valued cells for global/profile scratch; their
        // addresses, not null parameter-array entries, are passed to HIP.
        return true;
    }
};
}
