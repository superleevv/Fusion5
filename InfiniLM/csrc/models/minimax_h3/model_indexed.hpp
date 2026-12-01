#pragma once

#include "indexed_adapter.hpp"

#include <infinicore/context/context.hpp>
#ifdef FINALS_BUILD_CORE_FUSE
#include <infinicore/ops/add_rms_norm.hpp>
#endif
#include <infinicore/ops/embedding.hpp>
#include <infinicore/ops/mul.hpp>
#include <infinicore/tensor.hpp>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "model_triple_contract.hpp"
#if __has_include("triple_adapter.hpp")
#include "triple_adapter.hpp"
#define FINALS_H3_MODEL_TRIPLE
#endif

namespace finals_h3_model {

class IndexedModulation {
public:
    IndexedModulation(const infinicore::Tensor &hidden, const infinicore::Tensor &table,
                      const infinicore::Tensor &indices)
        : table_(table), indices_(indices) {
        using infinicore::DataType;
        using infinicore::Device;
        if (!hidden || !table_ || !indices_
            || hidden->shape() != infinicore::Shape{1, tokens_, width_}
            || table_->shape() != infinicore::Shape{rows_, fields_ * width_}
            || indices_->shape() != infinicore::Shape{tokens_}
            || hidden->dtype() != DataType::BF16 || table_->dtype() != DataType::BF16
            || !hidden->is_contiguous() || !table_->is_contiguous() || !indices_->is_contiguous()
            || hidden->device().getType() != Device::Type::HYGON
            || table_->device() != hidden->device() || indices_->device() != hidden->device()
            || hidden->device().getIndex() > static_cast<size_t>(std::numeric_limits<int>::max())
            || infinicore::context::getDevice() != hidden->device()
            || infinicore::context::isGraphRecording()) {
            return;
        }
        if (indices_->dtype() == DataType::I64) {
            index_type_ = finals_indexed::IndexType::i64;
        } else if (indices_->dtype() == DataType::I32) {
            index_type_ = finals_indexed::IndexType::i32;
        } else {
            return;
        }
        device_ = static_cast<int>(hidden->device().getIndex());
        using finals_indexed::Operation;
        // Activate only for a complete recipe. An older partial/three-row object
        // must leave the whole block on the expanded-table implementation.
        enabled_ = finals_indexed::available(spec(Operation::adaln, 1, 0))
                   && finals_indexed::available(spec(Operation::gated, 2, 0))
                   && finals_indexed::available(spec(Operation::adaln, 4, 3))
                   && finals_indexed::available(spec(Operation::gated, 5, 0));
    }

    bool active() const { return enabled_; }

    infinicore::Tensor adaln(const infinicore::Tensor &input, unsigned scale, unsigned shift) const {
        return run(finals_indexed::Operation::adaln, input, {}, scale, shift);
    }

    infinicore::Tensor residual(const infinicore::Tensor &input, const infinicore::Tensor &update,
                               unsigned gate) const {
        return run(finals_indexed::Operation::gated, input, update, gate, 0);
    }

    std::pair<infinicore::Tensor, infinicore::Tensor>
    triple(const infinicore::Tensor &input, const infinicore::Tensor &update,
           const infinicore::Tensor &norm_weight, float eps) const {
#ifdef FINALS_H3_MODEL_TRIPLE
        const char *requested = std::getenv("FINALS_INDEXED_TRIPLE_ENABLE");
        if (!enabled_ || !requested || std::strcmp(requested, "1") != 0
            || !matches_norm(input, update, norm_weight, eps)) {
            return {};
        }
        const finals_h3_triple::Spec contract{tokens_, width_, rows_, fields_, index_type_,
                                             2, 3, 4, eps};
        if (!finals_h3_triple::available(contract)) {
            return {};
        }
        auto residual = infinicore::Tensor::empty(input->shape(), input->dtype(), input->device());
        auto conditioned = infinicore::Tensor::empty(input->shape(), input->dtype(), input->device());
        if (!finals_h3_triple::launch(contract, device_, infinicore::context::getStream(),
                                     residual->data(), conditioned->data(), input->data(), update->data(),
                                     norm_weight->data(), table_->data(), indices_->data())) {
            return {};
        }
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr, "INDEXED_DISPATCH kind=triple N=%zu field=2 shift=3 scale=4\n", tokens_);
        }
        return {std::move(residual), std::move(conditioned)};
#else
        (void)input;
        (void)update;
        (void)norm_weight;
        (void)eps;
        return {};
#endif
    }

    std::pair<infinicore::Tensor, infinicore::Tensor>
    core_add_norm(const infinicore::Tensor &input, const infinicore::Tensor &update,
                  const infinicore::Tensor &norm_weight, float eps) const {
#ifdef FINALS_BUILD_CORE_FUSE
        const char *requested = std::getenv("FINALS_INDEXED_CORE_FUSE_ENABLE");
        if (!enabled_ || !requested || std::strcmp(requested, "1") != 0
            || !matches_norm(input, update, norm_weight, eps)) {
            return {};
        }
        // Gather only the gate column for this stage. Retain the original
        // BF16 mul store before entering Core's dual-output AddRMSNorm.
        auto gate_table = table_->narrow({{1, 2 * width_, width_}})->contiguous();
        auto gate = infinicore::op::embedding(indices_, gate_table)->unsqueeze(0);
        auto product = infinicore::op::mul(gate, update);
        auto fused = infinicore::op::add_rms_norm(input, product, norm_weight, eps);
        auto conditioned = adaln(fused.first, 4, 3);
        if (!conditioned) {
            return {};
        }
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr, "INDEXED_DISPATCH kind=core_add_rms_norm N=%zu field=2 shift=3 scale=4\n",
                         tokens_);
        }
        return {std::move(fused.second), std::move(conditioned)};
#else
        (void)input;
        (void)update;
        (void)norm_weight;
        (void)eps;
        return {};
#endif
    }

private:
    static constexpr size_t tokens_ = 8850;
    static constexpr size_t width_ = 5376;
    static constexpr size_t rows_ = 6;
    static constexpr size_t fields_ = 6;

    finals_indexed::Spec spec(finals_indexed::Operation operation, unsigned first,
                              unsigned second) const {
        return {operation, tokens_, width_, rows_, fields_, index_type_, first, second};
    }

    bool matches(const infinicore::Tensor &input) const {
        return input && input->shape() == infinicore::Shape{1, tokens_, width_}
               && input->dtype() == infinicore::DataType::BF16 && input->is_contiguous()
               && input->device() == table_->device();
    }

    bool matches_norm(const infinicore::Tensor &input, const infinicore::Tensor &update,
                      const infinicore::Tensor &weight, float eps) const {
        return matches(input) && matches(update) && weight
               && weight->shape() == infinicore::Shape{width_}
               && weight->dtype() == infinicore::DataType::BF16
               && weight->device() == table_->device() && weight->is_contiguous()
               && std::isfinite(eps) && eps > 0.f;
    }

    infinicore::Tensor run(finals_indexed::Operation operation, const infinicore::Tensor &input,
                          const infinicore::Tensor &update, unsigned first, unsigned second) const {
        const bool is_residual = operation == finals_indexed::Operation::gated;
        if (!enabled_ || !matches(input) || (is_residual && !matches(update))) {
            return {};
        }
        auto output = infinicore::Tensor::empty(input->shape(), input->dtype(), input->device());
        if (!finals_indexed::launch(spec(operation, first, second), device_,
                                   infinicore::context::getStream(), output->data(), input->data(),
                                   update ? update->data() : nullptr, table_->data(), indices_->data())) {
            return {};
        }
        // Record accepted launches; their successful execution still requires a device gate.
        const unsigned field = is_residual ? first : second;
        static std::atomic<unsigned> logged{0};
        const unsigned bit = 1u << field;
        if ((logged.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
            std::fprintf(stderr, "INDEXED_DISPATCH kind=%s N=%zu field=%u\n",
                         is_residual ? "residual" : "adaln", tokens_, field);
        }
        return output;
    }

    const infinicore::Tensor &table_;
    const infinicore::Tensor &indices_;
    finals_indexed::IndexType index_type_ = finals_indexed::IndexType::i64;
    int device_ = 0;
    bool enabled_ = false;
};

} // namespace finals_h3_model
