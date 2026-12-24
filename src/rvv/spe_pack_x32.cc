// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_8x8.h"
#include "spe_pack_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::rvv;

template <>
void rvv_pack<sizeof(float), sizeof(float), 8, 8, false, false>(MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),
                                                                MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
                                                                STATIC_RANGE_ARGS(in_size, 2),
                                                                STATIC_RANGE_ARGS(out_size, 4),
                                                                void * pad_raw) {
    rvv::detail::Pack8x8<4>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, pad_raw);
}

template <>
void rvv_pack<sizeof(float), sizeof(float), 8, 8, true, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),                     //
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),                    //
    STATIC_RANGE_ARGS(in_size, 2),                               //
    STATIC_RANGE_ARGS(out_size, 4),                              //
    void * pad_raw) {
    auto pad_val = reinterpret_cast<int32_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    in_size0          = std::min(in_size0, out_size0 * 8);
    in_size1          = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    size_t mc = in_size0 / 8;
    if (mc != 0) {
        _spe_pack_x32x32_m8n8_inner1_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, mc, out_stride_0,
                                               out_stride_1, pad_val);
    }

    _spe_pack_x32x32_m8n8_inner1_outer0_p1(in, in_offset, in_size0, in_size1, in_stride_0, out, out_offset, out_size0,
                                           out_size1, out_stride_0, out_stride_1, mc, pad_val);
}

template <>
void rvv_pack<sizeof(float), sizeof(float), 8, 16, false, true>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),                      //
    MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),                     //
    STATIC_RANGE_ARGS(in_size, 2),                                //
    STATIC_RANGE_ARGS(out_size, 4),                               //
    void * pad_raw) {
    auto pad_val = reinterpret_cast<int32_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    in_size0          = std::min(in_size0, out_size1 * 8);
    in_size1          = std::min(in_size1, out_size0 * 16);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 8;
    if (mc != 0) {
        _spe_pack_x32x32_m8n16_inner0_outer1_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, mc, out_stride_0,
                                                out_stride_1, pad_val);
    }
    _spe_pack_x32x32_m8n16_inner0_outer1_p1(in, in_offset, in_size0, in_size1, in_stride_0, out, out_offset, out_size0,
                                            out_size1, out_stride_0, out_stride_1, mc, pad_val);
}

}  // namespace mlir::speir::spekernel::detail
