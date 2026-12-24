// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::rvv;

template <>
void rvv_pack<sizeof(int8_t), sizeof(int8_t), 8, 8, true, true>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                     //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                    //
    STATIC_RANGE_ARGS(in_size, 2),                                //
    STATIC_RANGE_ARGS(out_size, 4),                               //
    void * pad_raw) {
    // [m, n] -> [mc, nc, mb, nb]
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0] <= (out_size1 * 8) ? in_size[0] : (out_size1 * 8);
    int64_t in_size1  = in_size[1] <= (out_size0 * 8) ? in_size[1] : (out_size0 * 8);
    in_size0          = std::min(in_size0, out_size1 * 8);
    in_size1          = std::min(in_size1, out_size0 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x8x8_m8n8_inner1_outer1(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                      out_stride_1, pad_val);
}

template <>
void rvv_pack<sizeof(int8_t), sizeof(int8_t), 8, 8, false, true>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                     //
    STATIC_RANGE_ARGS(in_size, 2),                                 //
    STATIC_RANGE_ARGS(out_size, 4),                                //
    void * pad_raw) {
    // [m, n] -> [nc, mc, mb, nb]
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0] <= (out_size1 * 8) ? in_size[0] : (out_size1 * 8);
    int64_t in_size1  = in_size[1] <= (out_size0 * 8) ? in_size[1] : (out_size0 * 8);
    in_size0          = std::min(in_size0, out_size1 * 8);
    in_size1          = std::min(in_size1, out_size0 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x8x8_m8n8_inner0_outer1(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                      out_stride_1, pad_val);
}

template <>
void rvv_pack<sizeof(int8_t), sizeof(int8_t), 8, 8, true, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                      //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                     //
    STATIC_RANGE_ARGS(in_size, 2),                                 //
    STATIC_RANGE_ARGS(out_size, 4),                                //
    void * pad_raw) {
    // [m, n] -> [mc, nc, nb, mb]
    auto    pad_val   = reinterpret_cast<int8_t *>(pad_raw)[0];
    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0] <= (out_size0 * 8) ? in_size[0] : (out_size0 * 8);
    int64_t in_size1  = in_size[1] <= (out_size1 * 8) ? in_size[1] : (out_size1 * 8);
    in_size0          = std::min(in_size0, out_size0 * 8);
    in_size1          = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x8x8_m8n8_inner1_outer0(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                      out_stride_1, pad_val);
}

template <>
void rvv_pack<sizeof(int8_t), sizeof(int8_t), 8, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                       //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                      //
    STATIC_RANGE_ARGS(in_size, 2),                                  //
    STATIC_RANGE_ARGS(out_size, 4),                                 //
    void * pad_raw) {
    // [m, n] -> [mc, nc, mb, nb]
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];

    int64_t in_size0 = in_size[0] <= (out_size0 * 8) ? in_size[0] : (out_size0 * 8);
    int64_t in_size1 = in_size[1] <= (out_size1 * 8) ? in_size[1] : (out_size1 * 8);
    in_size0         = std::min(in_size0, out_size0 * 8);
    in_size1         = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_pack_x8x8_m8n8_inner0_outer0(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                      out_stride_1, pad_val);
}

template <>
void rvv_pack<sizeof(int8_t), sizeof(int8_t), 16, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                        //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                       //
    STATIC_RANGE_ARGS(in_size, 2),                                   //
    STATIC_RANGE_ARGS(out_size, 4),                                  //
    void * pad_raw) {
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    in_size0          = std::min(in_size0, out_size0 * 16);
    in_size1          = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    // SPE_ASSERT(out_size2 == 8);
    // SPE_ASSERT(out_size3 == 8);
    // SPE_ASSERT(in_stride_0 >= in_size0);
    // SPE_ASSERT(in_stride_1 >= in_size1);
    // SPE_ASSERT(out_stride_1 == out_size2 * out_size3);
    // SPE_ASSERT(out_stride_0 >= out_size1 * out_size2 * out_size3);

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 16;
    if (mc != 0) {
        _spe_pack_x8_m16n8_inner0_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                            out_stride_1, pad_val, mc);
    }
    mc = in_size0 % 16;
    if (mc != 0) {
        auto * A1 = reinterpret_cast<int8_t *>(in) + in_offset + (in_size0 / 16 * 16) * in_stride_0;
        dst       = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride_0;
        _spe_pack_x8_m16n8_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, out_stride_0, out_stride_1,
                                            pad_val, mc);
    }

    mc = out_size0 - (in_size0 + 15) / 16;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 15) / 16 * out_stride_0;

        _spe_pack_x8_m16n8_inner0_outer0_p2(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1,
                                            out_stride_0, out_stride_1, pad_val, mc);
    }
}

template <>
void rvv_pack<sizeof(int8_t), sizeof(int8_t), 16, 16, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                         //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                        //
    STATIC_RANGE_ARGS(in_size, 2),                                    //
    STATIC_RANGE_ARGS(out_size, 4),                                   //
    void * pad_raw) {
    auto pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    in_size0          = std::min(in_size0, out_size0 * 16);
    in_size1          = std::min(in_size1, out_size1 * 16);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 16;
    if (mc != 0) {
        _spe_pack_x8_m16n16_inner0_outer0_p0_vlen256(src, in_size1, in_stride_0, dst, out_size0, out_size1,
                                                     out_stride_0, out_stride_1, pad_val, mc);
    }
    mc = in_size0 % 16;
    if (mc != 0) {
        auto * A1 = reinterpret_cast<int8_t *>(in) + in_offset + (in_size0 / 16 * 16) * in_stride_0;
        dst       = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 16 * out_stride_0;
        _spe_pack_x8_m16n16_inner0_outer0_p1_vlen256(A1, in_size1, in_stride_0, dst, out_size1, out_stride_0,
                                                     out_stride_1, pad_val, mc);
    }
    mc = out_size0 - (in_size0 + 15) / 16;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 15) / 16 * out_stride_0;
        _spe_pack_x8_m16n16_inner0_outer0_p2_vlen256(nullptr, 0, 0, 0, dst, out_size0, out_size1, out_stride_0,
                                                     out_stride_1, pad_val, mc);
    }
}

}  // namespace mlir::speir::spekernel::detail
