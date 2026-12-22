// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t element_bytes, SpinePadMode mode>
void spe_pad(MEMREF_ARGDEF_STRIDEN(uint8_t, in, 2),
             MEMREF_ARGDEF_STRIDEN(uint8_t, out, 2),
             const int64_t * in_shape,
             const int64_t * out_shape,
             const void *    pad) {
    int64_t in_h         = in_shape[0];
    int64_t in_w         = in_shape[1];
    int64_t out_h        = out_shape[0];
    int64_t out_w        = out_shape[1];

    int64_t in_byte_h    = in_stride_0;
    int64_t in_byte_w    = in_stride_1;
    int64_t out_byte_h   = out_stride_0;
    int64_t out_byte_w   = out_stride_1;

    auto * in_base  = reinterpret_cast<const uint8_t *>(in) + in_offset;
    auto * out_base = reinterpret_cast<uint8_t *>(out) + out_offset;
    auto * pad_ptr  = reinterpret_cast<const uint8_t *>(pad);

    for (int64_t h = 0; h < out_h; h++) {
        for (int64_t w = 0; w < out_w; w++) {
            int64_t out_addr = h * out_byte_h + w * out_byte_w;
            if (w < in_w) {
                int64_t in_addr = h * in_byte_h + w * in_byte_w;
                if constexpr (element_bytes == 1) {
                    out_base[out_addr] = in_base[in_addr];
                } else if constexpr (element_bytes == 2) {
                    out_base[out_addr]     = in_base[in_addr];
                    out_base[out_addr + 1] = in_base[in_addr + 1];
                } else if constexpr (element_bytes == 4) {
                    out_base[out_addr]     = in_base[in_addr];
                    out_base[out_addr + 1] = in_base[in_addr + 1];
                    out_base[out_addr + 2] = in_base[in_addr + 2];
                    out_base[out_addr + 3] = in_base[in_addr + 3];
                }
            } else {
                if constexpr (element_bytes == 1) {
                    out_base[out_addr] = pad_ptr[0];
                } else if constexpr (element_bytes == 2) {
                    out_base[out_addr]     = pad_ptr[0];
                    out_base[out_addr + 1] = pad_ptr[1];
                } else if constexpr (element_bytes == 4) {
                    out_base[out_addr]     = pad_ptr[0];
                    out_base[out_addr + 1] = pad_ptr[1];
                    out_base[out_addr + 2] = pad_ptr[2];
                    out_base[out_addr + 3] = pad_ptr[3];
                }
            }
        }
    }
}

spe_pad_function_def get_spe_pad_function(const uint64_t march, const size_t element_bytes,
                                          const SpinePadMode mode) {
    SPE_UNUSED_PARAMETER(march);
    static const std::vector<std::tuple<size_t, SpinePadMode, spe_pad_function_def>> func_table = {
        { sizeof(int8_t), SpinePadMode::Constant, spe_pad<sizeof(int8_t), SpinePadMode::Constant> },
        { sizeof(_spe_fp16_), SpinePadMode::Constant, spe_pad<sizeof(_spe_fp16_), SpinePadMode::Constant> },
        { sizeof(float), SpinePadMode::Constant, spe_pad<sizeof(float), SpinePadMode::Constant> },
    };

    for (const auto & [elem_bytes, pad_mode, func] : func_table) {
        if (element_bytes == elem_bytes && mode == pad_mode) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
