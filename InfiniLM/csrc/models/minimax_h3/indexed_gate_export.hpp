#pragma once

#include "indexed_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

#if defined(_WIN32)
#define FINALS_INDEXED_GATE_EXPORT __declspec(dllexport)
#else
#define FINALS_INDEXED_GATE_EXPORT __attribute__((visibility("default")))
#endif

namespace finals_indexed_gate {
inline bool spec(int bits, unsigned field, finals_indexed::Spec &result) noexcept {
    using finals_indexed::IndexType;
    using finals_indexed::Operation;
    if ((bits != 32 && bits != 64) || (field != 0 && field != 2 && field != 3 && field != 5)) {
        return false;
    }
    const auto index_type = bits == 32 ? IndexType::i32 : IndexType::i64;
    const bool is_adaln = field == 0 || field == 3;
    result = {is_adaln ? Operation::adaln : Operation::gated,
              8850, 5376, 6, 6, index_type, is_adaln ? field + 1 : field, is_adaln ? field : 0};
    return true;
}
} // namespace finals_indexed_gate

// Definitions belong only in minimax_h3_transformer.cpp.
extern "C" FINALS_INDEXED_GATE_EXPORT int finals_r28_gate_available_v1(int bits) noexcept {
    for (unsigned field : {0u, 2u, 3u, 5u}) {
        finals_indexed::Spec recipe{};
        if (!finals_indexed_gate::spec(bits, field, recipe) || !finals_indexed::available(recipe)) {
            return 0;
        }
    }
    return 1;
}

// 0: accepted launch (asynchronous); 1: unavailable; 2: invalid argument or launch error.
extern "C" FINALS_INDEXED_GATE_EXPORT int finals_r28_gate_launch_v1(
    int bits, unsigned field, int device, void *stream, void *out, const void *input,
    const void *update, const void *table, const void *indices, char *error, std::size_t error_cap) noexcept {
    const auto set_error = [&](const char *message) {
        if (error && error_cap) std::snprintf(error, error_cap, "%s", message);
    };
    set_error("");
    try {
        finals_indexed::Spec recipe{};
        if (device < 0 || !finals_indexed_gate::spec(bits, field, recipe)) {
            set_error("invalid R28 gate device, index dtype or field");
            return 2;
        }
        if (!finals_indexed::launch(recipe, device, stream, out, input, update, table, indices)) {
            set_error("R28 specialization is unavailable in the private native extension");
            return 1;
        }
        return 0;
    } catch (const std::exception &problem) {
        set_error(problem.what());
    } catch (...) {
        set_error("unknown R28 launch exception");
    }
    return 2;
}

#ifdef FINALS_H3_MODEL_TRIPLE
namespace finals_indexed_gate {
inline finals_h3_triple::Spec triple_spec(int bits, float eps) noexcept {
    return {8850, 5376, 6, 6,
            bits == 32 ? finals_indexed::IndexType::i32 : finals_indexed::IndexType::i64,
            2, 3, 4, eps};
}
} // namespace finals_indexed_gate
#endif

extern "C" FINALS_INDEXED_GATE_EXPORT int finals_r29_gate_available_v1(int bits, float eps) noexcept {
#ifdef FINALS_H3_MODEL_TRIPLE
    const char *enabled = std::getenv("FINALS_INDEXED_TRIPLE_ENABLE");
    return enabled && std::strcmp(enabled, "1") == 0 && std::isfinite(eps) && eps > 0.f
           && finals_r28_gate_available_v1(bits) == 1
           && finals_h3_triple::available(finals_indexed_gate::triple_spec(bits, eps));
#else
    (void)bits;
    (void)eps;
    return 0;
#endif
}

extern "C" FINALS_INDEXED_GATE_EXPORT int finals_r29_gate_launch_v1(
    int bits, float eps, int device, void *stream, void *residual_out, void *conditioned_out,
    const void *residual, const void *attention, const void *weight, const void *table,
    const void *indices, char *error, std::size_t error_cap) noexcept {
    const auto set_error = [&](const char *message) {
        if (error && error_cap) std::snprintf(error, error_cap, "%s", message);
    };
    set_error("");
    if (device < 0 || (bits != 32 && bits != 64) || !std::isfinite(eps) || eps <= 0.f
        || !residual_out || !conditioned_out || residual_out == conditioned_out
        || !residual || !attention || !weight || !table || !indices) {
        set_error("invalid R29 gate epsilon, device, index type or tensor pointer");
        return 2;
    }
    if (finals_r29_gate_available_v1(bits, eps) != 1) {
        set_error("no active physical R29 adapter for the real R28 context and norm_eps");
        return 1;
    }
#ifdef FINALS_H3_MODEL_TRIPLE
    try {
        auto spec = finals_indexed_gate::triple_spec(bits, eps);
        if (!finals_h3_triple::launch(spec, device, stream, residual_out, conditioned_out,
                                     residual, attention, weight, table, indices)) {
            set_error("physical R29 adapter returned unavailable before enqueue");
            return 1;
        }
        std::fprintf(stderr, "R29_GATE_LAUNCH device=%d bits=%d eps=%.9g stream=%p fields=2,3,4\n",
                     device, bits, static_cast<double>(eps), stream);
        return 0;
    } catch (const std::exception &problem) {
        set_error(problem.what());
    } catch (...) {
        set_error("unknown R29 launch exception");
    }
#else
    (void)stream;
    set_error("real triple_adapter.hpp was absent from the model translation unit");
#endif
    return 2;
}

#undef FINALS_INDEXED_GATE_EXPORT
