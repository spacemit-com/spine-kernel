// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t element_bytes>
void spe_permute_3d(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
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

                if (in_idx[0] < 0 || in_idx[0] >= in_size[0] || in_idx[1] < 0 || in_idx[1] >= in_size[1]
                    || in_idx[2] < 0 || in_idx[2] >= in_size[2]) {
                    continue;
                }

                auto * src = reinterpret_cast<int8_t *>(in) + in_offset + in_idx[0] * in_stride[0]
                           + in_idx[1] * in_stride[1] + in_idx[2] * in_stride[2];
                auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + i * out_stride[0]
                           + j * out_stride[1] + k * out_stride[2];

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

spe_permute_3d_function_def get_spe_permute_3d_function(const uint64_t march, const size_t element_bytes) {
    static const std::vector<std::tuple<size_t, spe_permute_3d_function_def>> func_table = {
        {{ 1UL, spe_permute_3d<1UL> }, { 2UL, spe_permute_3d<2UL> }, { 4UL, spe_permute_3d<4UL> }}
    };
    for (const auto & [data_type_bytes, func] : func_table) {
        if (element_bytes == data_type_bytes) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
