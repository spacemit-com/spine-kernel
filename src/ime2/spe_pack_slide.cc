// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "../rvv/inner-kernel/spe_pack_slide_x8_inner_kernel.h"
#include "spe_pack_slide_inner_kernel.h"
#include "spe_pack_slide_specialized.h"
#include <cstring>

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_pack_slide<sizeof(int8_t), sizeof(int8_t), 8, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                             //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                            //
    STATIC_RANGE_ARGS(in_size, 2),                                        //
    STATIC_RANGE_ARGS(out_size, 4),                                       //
    STATIC_RANGE_ARGS(in_slide, 2),                                       //
    void * pad_raw) {
    rvv::pack_slide_x8<8>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, in_slide, pad_raw);
}

template <>
void spe_pack_slide<sizeof(int8_t), sizeof(int8_t), 16, 16, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                              //
    STATIC_RANGE_ARGS(in_size, 2),                                          //
    STATIC_RANGE_ARGS(out_size, 4),                                         //
    STATIC_RANGE_ARGS(in_slide, 2),                                         //
    void * pad_raw) {
    if (out_size[0] <= 0 || out_size[1] <= 0) {
        return;
    }
    int8_t pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_slide0 = in_slide[0];
    int64_t in_slide1 = in_slide[1];
    in_size0          = std::min(in_size0, std::max<int64_t>(0, out_size0 * 16 - in_slide0));
    in_size1          = std::min(in_size1, out_size1 * 16);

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
    const int64_t mb = 16;

    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    // The contiguous copy and the following ordinary pack assume a dense output grid.
    if (out_stride_1 != mb * mb || out_stride_0 != out_size1 * out_stride_1) {
        rvv::pack_slide_byte_rows<16, 16>(src_raw, in_size0, in_size1, in_stride_0, in_slide0, dst_raw, out_stride,
                                          out_size0, out_size1, __riscv_vmv_v_x_i8m1(pad_val, 16));
        return;
    }
    if (in_size1 == 16 && in_stride_0 == 16 && out_size1 == 1) {
        _spe_pack_x8_n16_specialized_inner0_outer0(src_raw, dst_raw, in_slide0, in_size0, out_size0, pad_val);
        return;
    }

    const int64_t mb_pad_before = in_slide0;
    const int64_t mb_valid      = std::min(in_size0, mb - mb_pad_before);
    _spe_pack_slide0_x8_m16n16_inner0_outer0_mc1(src_raw, in_size1, in_stride_0, dst_raw, out_size1, out_stride_1,
                                                 pad_val, mb_pad_before, mb_valid);

    const int64_t remaining_in_size0 = in_size0 - mb_valid;
    const int64_t pack_in_offset     = remaining_in_size0 > 0 ? in_offset + mb_valid * in_stride_0 : in_offset;
    const int64_t pack_out_offset    = out_offset + out_stride_0;
    const std::array<int64_t, 2>   pack_in_size{ remaining_in_size0, in_size1 };
    const std::array<int64_t, 4> & pack_out_size{ out_size[0] - 1, out_size[1], out_size[2], out_size[3] };
    mlir::speir::spekernel::ime2::spe_pack<1L, 1L, 16, 16, false, false>(
        in, pack_in_offset, in_stride, out, pack_out_offset, out_stride, pack_in_size, pack_out_size, pad_raw);
}

template <>
void spe_pack_slide<sizeof(int8_t), sizeof(int8_t), 8, 16, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                              //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                             //
    STATIC_RANGE_ARGS(in_size, 2),                                         //
    STATIC_RANGE_ARGS(out_size, 4),                                        //
    STATIC_RANGE_ARGS(in_slide, 2),                                        //
    void * pad_raw) {
    constexpr int64_t mb = 8, nb = 16, tile_bytes = mb * nb;
    if (out_size[0] <= 0 || out_size[1] <= 0) {
        return;
    }
    if (in_stride[1] != 1 || out_stride[1] != tile_bytes || in_slide[0] < 0 || in_slide[0] >= mb || in_slide[1] != 0) {
        scalar::spe_pack_slide<1, 1, mb, nb, false, false>(in, in_offset, in_stride, out, out_offset, out_stride,
                                                           in_size, out_size, in_slide, pad_raw);
        return;
    }
    const int8_t  pad     = *static_cast<const int8_t *>(pad_raw);
    const int64_t rows    = std::min(in_size[0], out_size[0] * mb - in_slide[0]);
    const int64_t columns = std::min(in_size[1], out_size[1] * nb);
    const int64_t mc      = rows > 0 && columns > 0 ? (rows + in_slide[0] + mb - 1) / mb : 0;
    const auto *  src     = byte_offset(static_cast<const int8_t *>(in), in_offset);
    auto *        dst     = static_cast<int8_t *>(out) + out_offset;
    if (mc && rows == mb - 1 && in_slide[0] == 1 && columns % nb == 0) {
        // The smt.vpack.vv shuffle inserts one leading pad row into seven complete input rows.
        const int64_t nc = columns / nb;
        _spe_pack_slide_x8_m8n16_inner0_outer0(src, in_stride[0], dst, nc, pad);
        std::fill_n(dst + nc * tile_bytes, (out_size[1] - nc) * tile_bytes, pad);
    } else {
        rvv::pack_slide_byte_rows<mb, nb>(src, rows, columns, in_stride[0], in_slide[0], dst, out_stride, mc,
                                          out_size[1], __riscv_vmv_v_x_i8m1(pad, nb));
    }
    for (int64_t i = mc; i < out_size[0]; ++i) {
        std::fill_n(dst + i * out_stride[0], out_size[1] * tile_bytes, pad);
    }
}

template <>
void spe_pack_slide<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),                                  //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),                                 //
    STATIC_RANGE_ARGS(in_size, 2),                                                 //
    STATIC_RANGE_ARGS(out_size, 4),                                                //
    STATIC_RANGE_ARGS(in_slide, 2),                                                //
    void * pad_raw) {
    if (out_size[0] <= 0 || out_size[1] <= 0) {
        return;
    }
    int16_t pad_val;
    std::memcpy(&pad_val, pad_raw, sizeof(pad_val));

    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_slide0 = in_slide[0];
    int64_t in_slide1 = in_slide[1];
    in_size0          = std::min(in_size0, std::max<int64_t>(0, out_size0 * 16 - in_slide0));
    in_size1          = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    const int64_t mb = 16;

    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    // IME2 loads/stores e16 rows and the following ordinary pack expects dense tiles.
    constexpr int64_t tile_bytes = 16 * 8 * sizeof(pad_val);
    if (out_stride_1 != tile_bytes || out_stride_0 != out_size1 * tile_bytes ||
        ((reinterpret_cast<uintptr_t>(src_raw) | reinterpret_cast<uintptr_t>(dst_raw) | in_stride_0) & 1)) {
        const auto fill = __riscv_vreinterpret_v_i16m1_i8m1(__riscv_vmv_v_x_i16m1(pad_val, 8));
        rvv::pack_slide_byte_rows<16, 16>(src_raw, in_size0, in_size1 * sizeof(pad_val), in_stride_0, in_slide0,
                                          dst_raw, out_stride, out_size0, out_size1, fill);
        return;
    }

    const int64_t mb_pad_before = in_slide0;
    const int64_t mb_valid      = std::min(in_size0, mb - mb_pad_before);
    _spe_pack_slide0_x16_m16n8_inner0_outer0_mc1(src_raw, in_size1, in_stride_0, dst_raw, out_size1, out_stride_1,
                                                 pad_val, mb_pad_before, mb_valid);

    const int64_t remaining_in_size0 = in_size0 - mb_valid;
    const int64_t pack_in_offset     = remaining_in_size0 > 0 ? in_offset + mb_valid * in_stride_0 : in_offset;
    const int64_t pack_out_offset    = out_offset + out_stride_0;
    const std::array<int64_t, 2>   pack_in_size{ remaining_in_size0, in_size1 };
    const std::array<int64_t, 4> & pack_out_size{ out_size[0] - 1, out_size[1], out_size[2], out_size[3] };
    mlir::speir::spekernel::ime2::spe_pack<2L, 2L, 16, 8, false, false>(
        in, pack_in_offset, in_stride, out, pack_out_offset, out_stride, pack_in_size, pack_out_size, &pad_val);
}

spe_pack_slide_function_def get_spe_pack_slide_function(const uint64_t march,
                                                        const size_t   in_element_bytes,
                                                        const size_t   out_element_bytes,
                                                        const size_t   mb,
                                                        const size_t   nb,
                                                        const bool     perm_inner,
                                                        const bool     perm_outer) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, bool, bool, spe_pack_slide_function_def>>
            func_table = {
                {
                 // 1UL
                    { 1UL, 1UL, 8, 8, false, false, spe_pack_slide<1UL, 1UL, 8, 8, false, false> },
                 { 1UL, 1UL, 16, 16, false, false, spe_pack_slide<1UL, 1UL, 16, 16, false, false> },
                 { 1UL, 1UL, 8, 16, false, false, spe_pack_slide<1UL, 1UL, 8, 16, false, false> },
                 // 2UL
                    { 2UL, 2UL, 16, 8, false, false, spe_pack_slide<2UL, 2UL, 16, 8, false, false> },

                 }
        };
        for (const auto & [in_element_bytes_def, out_element_bytes_def, mb_def, nb_def, perm_inner_def, perm_outer_def,
                           func] : func_table) {
            if (in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def &&
                mb == mb_def && nb == nb_def && perm_inner == perm_inner_def && perm_outer == perm_outer_def) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::ime2
