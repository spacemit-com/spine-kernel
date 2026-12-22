// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_binary_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_binary_2d_f32f32f32_prelu(int64_t      n,
                                                       int64_t      c,
                                                       const void * lhs,
                                                       int64_t      lhs_stride_0,
                                                       const void * rhs,
                                                       void *       out,
                                                       int64_t      out_stride_0) {
    const auto * lhs_raw = reinterpret_cast<const int8_t *>(lhs);
    auto *       out_raw = reinterpret_cast<int8_t *>(out);
    for (int64_t ni = 0; ni < n; ++ni) {
        _spe_binary_f32f32f32_prelu_vv(c, lhs_raw + ni * lhs_stride_0, rhs, out_raw + ni * out_stride_0);
    }
}

SPINE_FORCE_INLINE void _spe_binary_2d_f16f16f16_prelu(int64_t      n,
                                                       int64_t      c,
                                                       const void * lhs,
                                                       int64_t      lhs_stride_0,
                                                       const void * rhs,
                                                       void *       out,
                                                       int64_t      out_stride_0) {
    const auto * lhs_raw = reinterpret_cast<const int8_t *>(lhs);
    auto *       out_raw = reinterpret_cast<int8_t *>(out);
    for (int64_t ni = 0; ni < n; ++ni) {
        _spe_binary_f16f16f16_prelu_vv(c, lhs_raw + ni * lhs_stride_0, rhs, out_raw + ni * out_stride_0);
    }
}

}  // namespace mlir::speir::spekernel::rvv
