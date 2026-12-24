// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_slide_x8_inner_kernel.h"

namespace mlir::speir::spekernel::detail {
using namespace mlir::speir::spekernel::rvv;

template <>
void rvv_pack_slide<sizeof(int8_t), sizeof(int8_t), 8, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                             //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                            //
    STATIC_RANGE_ARGS(in_size, 2),                                        //
    STATIC_RANGE_ARGS(out_size, 4),                                       //
    STATIC_RANGE_ARGS(in_slide, 2),                                       //
    void * pad_raw) {
    pack_slide_x8<8>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, in_slide, pad_raw);
}

template <>
void rvv_pack_slide<sizeof(int8_t), sizeof(int8_t), 16, 16, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                              //
    STATIC_RANGE_ARGS(in_size, 2),                                          //
    STATIC_RANGE_ARGS(out_size, 4),                                         //
    STATIC_RANGE_ARGS(in_slide, 2),                                         //
    void * pad_raw) {
    pack_slide_x8<16>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, in_slide, pad_raw);
}

}  // namespace mlir::speir::spekernel::detail
