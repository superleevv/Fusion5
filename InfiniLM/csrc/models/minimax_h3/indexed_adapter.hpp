#define FINALS_INDEXED_HIP 1
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#pragma once

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace finals_indexed {

enum class Operation { adaln, gated };
enum class IndexType { i32, i64 };

struct Spec {
    Operation op;
    std::size_t n, h, rows, fields;
    IndexType index;
    unsigned first_field, second_field;
};

namespace detail {
enum class Slot : unsigned { input, update, table, indices, output };

struct Object {
    Operation op;
    std::size_t n, h, rows, fields;
    IndexType index;
    unsigned grid, block, explicit_count;
    std::array<Slot, 5> order;
    const char *symbol, *sha256;
    const unsigned char *image;
};

inline bool sameContract(const Object &object, const Spec &spec) noexcept {
    if (object.op != spec.op || object.n != spec.n || object.h != spec.h ||
        object.rows != spec.rows || object.fields != spec.fields || object.index != spec.index ||
        spec.first_field >= spec.fields) return false;
    if (spec.op == Operation::adaln) {
        return spec.second_field < spec.fields && spec.first_field == spec.second_field + 1;
    }
    return spec.second_field == 0;
}

struct Arguments {
    std::array<const void *, 7> values{};
    std::array<void *, 7> parameters{};

    void bind(const Object &object, const void *input, const void *update,
              const void *table_view, const void *indices, void *output) {
        static_assert(sizeof(void *) == 8, "gfx936 indexed pointers require 64-bit Host");
        const unsigned count = object.op == Operation::adaln ? 4 : 5;
        if (object.explicit_count != count)
            throw std::logic_error("indexed pointer table count changed");
        const std::array<const void *, 5> public_args{input, update, table_view, indices, output};
        for (unsigned i = 0; i < count; ++i) {
            values[i] = public_args.at(static_cast<unsigned>(object.order[i]));
            if (!values[i]) throw std::invalid_argument("indexed required tensor pointer is null");
        }
        // Archived HSA metadata uses two trailing pointer cells with no
        // global/profile scratch allocation. Supply both cells with zero.
        values[count] = values[count + 1] = nullptr;
        for (unsigned i = 0; i < count + 2; ++i) parameters[i] = &values[i];
    }
};

inline bool overlaps(const void *a, std::size_t a_size, const void *b, std::size_t b_size) {
    const auto start_a = reinterpret_cast<std::uintptr_t>(a);
    const auto start_b = reinterpret_cast<std::uintptr_t>(b);
    return start_a <= start_b ? start_b - start_a < a_size : start_a - start_b < b_size;
}
} // namespace detail
} // namespace finals_indexed

#if defined(__linux__) && defined(FINALS_INDEXED_HIP) && __has_include("indexed_objects.hpp")
#include "indexed_objects.hpp"
#include "indexed_runtime.hpp"
#define FINALS_INDEXED_ADAPTER_ACTIVE
#endif

namespace finals_indexed {
namespace detail {
inline const Object *select(const Spec &spec) noexcept {
#ifdef FINALS_INDEXED_ADAPTER_ACTIVE
    const char *enabled = std::getenv("FINALS_INDEXED_ENABLE");
    if (enabled && std::strcmp(enabled, "1") == 0) {
        for (const auto &object : catalog) if (sameContract(object, spec)) return &object;
    }
#else
    (void)spec;
#endif
    return nullptr;
}
} // namespace detail

inline bool available(const Spec &spec) noexcept {
    return detail::select(spec) != nullptr;
}

inline bool launch(const Spec &spec, int expected_device, void *stream, void *out,
                   const void *input, const void *update, const void *table, const void *indices) {
    const auto *object = detail::select(spec);
    if (!object) return false;
#ifdef FINALS_INDEXED_ADAPTER_ACTIVE
    if (!out || !input || !table || !indices || (spec.op == Operation::gated && !update)) {
        throw std::invalid_argument("indexed required launch pointer is null");
    }
    const auto bytes = spec.n * spec.h * 2;
    if (detail::overlaps(out, bytes, input, bytes) ||
        (update && detail::overlaps(out, bytes, update, bytes)) ||
        detail::overlaps(out, bytes, table, spec.rows * spec.fields * spec.h * 2) ||
        detail::overlaps(out, bytes, indices, spec.n * (spec.index == IndexType::i32 ? 4 : 8))) {
        throw std::invalid_argument("indexed output aliases a read tensor");
    }
    const auto table_field = spec.op == Operation::adaln ? spec.second_field : spec.first_field;
    const auto offset = table_field * spec.h * 2;
    auto address = reinterpret_cast<std::uintptr_t>(table);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - address) {
        throw std::invalid_argument("indexed modulation pointer overflows address space");
    }
    detail::Arguments arguments;
    arguments.bind(*object, input, update, reinterpret_cast<const void *>(address + offset), indices, out);
    detail::launchObject(*object, expected_device, stream, arguments.parameters.data());
    return true;
#else
    (void)expected_device;
    (void)stream;
    (void)out;
    (void)input;
    (void)update;
    (void)table;
    (void)indices;
    return false;
#endif
}

} // namespace finals_indexed

#undef FINALS_INDEXED_ADAPTER_ACTIVE
