// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_im2col_pack_common.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::ime2;

template <>
void ime2_im2col_pack_2d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 3, 3, 2, 2, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),
    const int64_t * input_shape,
    const int64_t * output_shape,
    int64_t         pad_left,
    int64_t         pad_right,
    int64_t         pad_top,
    int64_t         pad_bottom,
    int64_t         output_start,
    int64_t         output_count,
    void *          pad_raw) {
    _spe_im2col_pack_2d_3x3_s2x2_d1x1_mb16_kb<_spe_fp16_, 8>(in, in_offset, in_stride, out, out_offset, out_stride,
                                                             input_shape, output_shape, pad_left, pad_right, pad_top,
                                                             pad_bottom, output_start, output_count, pad_raw);
}

}  // namespace mlir::speir::spekernel::detail
