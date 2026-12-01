#pragma once

#include "indexed_adapter.hpp"

#include <cstddef>

namespace finals_h3_triple {

// Private Host interface only. The implementing adapter must validate the
// independent NineToothed artifact and own the mapping to kernel arguments.
struct Spec {
    std::size_t n, h, rows, fields;
    finals_indexed::IndexType index;
    unsigned gate, shift, scale;
    float norm_eps;
};

// True only for an accepted object and exact runtime specialization.
bool available(const Spec &spec) noexcept;

// Return false only before enqueue for an unavailable capability. An actual
// launch error must surface as an error and must not trigger a second launch.
// Inputs and outputs are BF16. Required output intermediate boundaries:
//   residual_out = round_bf16(residual + round_bf16(attention * gate))
//   norm = stock RMSNorm(residual_out, norm_weight, norm_eps), written BF16
//   conditioned_out = round_bf16(round_bf16(norm + round_bf16(norm * scale)) + shift)
// Both distinct outputs must be produced on the supplied InfiniCore stream.
bool launch(const Spec &spec, int device, void *stream, void *residual_out, void *conditioned_out,
            const void *residual, const void *attention, const void *norm_weight,
            const void *full_table, const void *indices);

} // namespace finals_h3_triple
