// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_permute_3d_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

namespace {

template <size_t element_bytes>
SPINE_FORCE_INLINE void spe_permute_3d_fallback(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
                                                MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3),
                                                const std::array<int64_t, 3UL> & in_size,
                                                const std::array<int64_t, 3UL> & out_size,
                                                const std::array<int, 3UL> &     permute_order) {
    for (int64_t i = 0; i < out_size[0]; ++i) {
        for (int64_t j = 0; j < out_size[1]; ++j) {
            for (int64_t k = 0; k < out_size[2]; ++k) {
                std::array<int64_t, 3> out_idx = { i, j, k };
                std::array<int64_t, 3> in_idx;
                in_idx[permute_order[0]] = out_idx[0];
                in_idx[permute_order[1]] = out_idx[1];
                in_idx[permute_order[2]] = out_idx[2];

                if (in_idx[0] < 0 || in_idx[0] >= in_size[0] || in_idx[1] < 0 || in_idx[1] >= in_size[1] ||
                    in_idx[2] < 0 || in_idx[2] >= in_size[2]) {
                    continue;
                }

                auto * src = reinterpret_cast<int8_t *>(in) + in_offset + in_idx[0] * in_stride[0] +
                             in_idx[1] * in_stride[1] + in_idx[2] * in_stride[2];
                auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + i * out_stride[0] + j * out_stride[1] +
                             k * out_stride[2];

                if constexpr (element_bytes == 1) {
                    *reinterpret_cast<int8_t *>(dst) = *reinterpret_cast<int8_t *>(src);
                } else if constexpr (element_bytes == 2) {
                    *reinterpret_cast<int16_t *>(dst) = *reinterpret_cast<int16_t *>(src);
                } else if constexpr (element_bytes == 4) {
                    *reinterpret_cast<int32_t *>(dst) = *reinterpret_cast<int32_t *>(src);
                }
            }
        }
    }
}

}  // namespace

template <size_t element_bytes>
void spe_permute_3d(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
                    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3),
                    const std::array<int64_t, 3UL> & in_size,
                    const std::array<int64_t, 3UL> & out_size,
                    const std::array<int, 3UL> &     permute_order);

template <>
void spe_permute_3d<1>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
                       MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3),
                       const std::array<int64_t, 3UL> & in_size,
                       const std::array<int64_t, 3UL> & out_size,
                       const std::array<int, 3UL> &     permute_order) {
    // {2,0,1}: [batch,32,2] -> [2,batch,32]
    if (permute_order[0] == 2 && permute_order[1] == 0 && permute_order[2] == 1) {
        if (in_size[0] > 0 && in_size[0] % 8 == 0 && in_size[1] == 32 && in_size[2] == 2 && out_size[0] == 2 &&
            out_size[1] == in_size[0] && out_size[2] == 32 && in_stride[2] == sizeof(int8_t) &&
            in_stride[1] == in_size[2] * static_cast<int64_t>(sizeof(int8_t)) && out_stride[2] == sizeof(int8_t)) {
            auto * in_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
            auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
            _spe_permute_3d_b32x2_to_2b32_1B(in_ptr, out_ptr, in_size[0], in_stride[0], out_stride[0], out_stride[1]);
            return;
        }
    }

    // {1,2,0}: [2,batch,32] -> [batch,32,2]
    if (permute_order[0] == 1 && permute_order[1] == 2 && permute_order[2] == 0) {
        if (in_size[1] > 0 && in_size[1] % 8 == 0 && in_size[0] == 2 && in_size[2] == 32 && out_size[0] == in_size[1] &&
            out_size[1] == 32 && out_size[2] == 2 && in_stride[2] == sizeof(int8_t) &&
            in_stride[1] == 32 * static_cast<int64_t>(sizeof(int8_t)) && out_stride[2] == sizeof(int8_t) &&
            out_stride[1] == 2 * static_cast<int64_t>(sizeof(int8_t))) {
            auto * in_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
            auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
            _spe_permute_3d_2b32_to_b32x2_1B(in_ptr, out_ptr, in_size[1], in_stride[0], in_stride[1], out_stride[0],
                                             out_stride[1]);
            return;
        }
    }

    spe_permute_3d_fallback<1>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, permute_order);
}

template <>
void spe_permute_3d<2>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
                       MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3),
                       const std::array<int64_t, 3UL> & in_size,
                       const std::array<int64_t, 3UL> & out_size,
                       const std::array<int, 3UL> &     permute_order) {
    // {2,0,1}: [batch,32,2] -> [2,batch,32]
    if (permute_order[0] == 2 && permute_order[1] == 0 && permute_order[2] == 1) {
        if (in_size[0] > 0 && in_size[0] % 8 == 0 && in_size[1] == 32 && in_size[2] == 2 && out_size[0] == 2 &&
            out_size[1] == in_size[0] && out_size[2] == 32 && in_stride[2] == sizeof(int16_t) &&
            in_stride[1] == in_size[2] * static_cast<int64_t>(sizeof(int16_t)) && out_stride[2] == sizeof(int16_t)) {
            auto * in_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
            auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
            _spe_permute_3d_b32x2_to_2b32_2B(in_ptr, out_ptr, in_size[0], in_stride[0], out_stride[0], out_stride[1]);
            return;
        }
    }

    // {1,2,0}: [2,batch,32] -> [batch,32,2]
    if (permute_order[0] == 1 && permute_order[1] == 2 && permute_order[2] == 0) {
        if (in_size[1] > 0 && in_size[1] % 8 == 0 && in_size[0] == 2 && in_size[2] == 32 && out_size[0] == in_size[1] &&
            out_size[1] == 32 && out_size[2] == 2 && in_stride[2] == sizeof(int16_t) &&
            in_stride[1] == 32 * static_cast<int64_t>(sizeof(int16_t)) && out_stride[2] == sizeof(int16_t) &&
            out_stride[1] == 2 * static_cast<int64_t>(sizeof(int16_t))) {
            auto * in_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
            auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
            _spe_permute_3d_2b32_to_b32x2_2B(in_ptr, out_ptr, in_size[1], in_stride[0], in_stride[1], out_stride[0],
                                             out_stride[1]);
            return;
        }
    }

    spe_permute_3d_fallback<2>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, permute_order);
}

template <>
void spe_permute_3d<4>(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
                       MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 3),
                       const std::array<int64_t, 3UL> & in_size,
                       const std::array<int64_t, 3UL> & out_size,
                       const std::array<int, 3UL> &     permute_order) {
    // {2,0,1}: [batch,32,2] -> [2,batch,32]
    if (permute_order[0] == 2 && permute_order[1] == 0 && permute_order[2] == 1) {
        if (in_size[0] > 0 && in_size[0] % 8 == 0 && in_size[1] == 32 && in_size[2] == 2 && out_size[0] == 2 &&
            out_size[1] == in_size[0] && out_size[2] == 32 && in_stride[2] == sizeof(int32_t) &&
            in_stride[1] == in_size[2] * static_cast<int64_t>(sizeof(int32_t)) && out_stride[2] == sizeof(int32_t)) {
            auto * in_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
            auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
            _spe_permute_3d_b32x2_to_2b32_4B(in_ptr, out_ptr, in_size[0], in_stride[0], out_stride[0], out_stride[1]);
            return;
        }
    }

    // {1,2,0}: [2,batch,32] -> [batch,32,2]
    if (permute_order[0] == 1 && permute_order[1] == 2 && permute_order[2] == 0) {
        if (in_size[1] > 0 && in_size[1] % 8 == 0 && in_size[0] == 2 && in_size[2] == 32 && out_size[0] == in_size[1] &&
            out_size[1] == 32 && out_size[2] == 2 && in_stride[2] == sizeof(int32_t) &&
            in_stride[1] == 32 * static_cast<int64_t>(sizeof(int32_t)) && out_stride[2] == sizeof(int32_t) &&
            out_stride[1] == 2 * static_cast<int64_t>(sizeof(int32_t))) {
            auto * in_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
            auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
            _spe_permute_3d_2b32_to_b32x2_4B(in_ptr, out_ptr, in_size[1], in_stride[0], in_stride[1], out_stride[0],
                                             out_stride[1]);
            return;
        }
    }

    spe_permute_3d_fallback<4>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, permute_order);
}

spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march, const size_t element_bytes) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    static const std::vector<std::tuple<size_t, spe_permute_3d_function_def>> func_table = {
        { 1UL, spe_permute_3d<1UL>},
        { 2UL, spe_permute_3d<2UL>},
        { 4UL, spe_permute_3d<4UL>},
    };
    for (const auto & [bytes, func] : func_table) {
        if (element_bytes == bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
