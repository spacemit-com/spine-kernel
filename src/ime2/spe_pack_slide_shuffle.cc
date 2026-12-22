// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_slide_shuffle_inner_kernel.h"
#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

void spe_pack_slide_shuffle_m16n16(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                              //
    STATIC_RANGE_ARGS(in_size, 2),                                          //
    STATIC_RANGE_ARGS(out_size, 4),                                         //
    STATIC_RANGE_ARGS(in_slide, 2),                                         //
    void * pad_raw) {

    int8_t pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];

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

    auto *   src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *   dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    const int64_t mb = 16;

    if (in_slide[0] == 0) {

        size_t mc = in_size0 / 16;
        if (mc != 0) {
            _spe_pack_x8_m16n16_inner0_outer0_p0(src_raw, in_size1, in_stride_0, dst_raw, out_size0, out_size1,
                                                 out_stride_0, out_stride_1, pad_val, mc);
        }
        mc = in_size0 % 16;
        if (mc != 0) {
            auto * A1 = src_raw + (in_size0 / 16 * 16) * in_stride_0;
            auto * dst  = dst_raw + in_size0 / 16 * out_stride_0;
            _spe_pack_x8_m16n16_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, out_stride_0, out_stride_1,
                                                 pad_raw, pad_val, mc);
        }
        mc = out_size0 - (in_size0 + 15) / 16;
        if (mc != 0) {
            auto * dst = dst_raw + (in_size0 + 15) / 16 * out_stride_0;
            _spe_pack_x8_m16n16_inner0_outer0_p2(nullptr, 0, 0, 0, dst, out_size0, out_size1, out_stride_0, out_stride_1,
                                                 pad_val, mc);
        }
    } else {
        _spe_pack_slide0_x8_m16n16_inner0_outer0_mc1(src_raw, in_size0, in_size1, in_stride_0, dst_raw, out_size1,
                                                     out_stride_0, out_stride_1, pad_raw, pad_val, in_slide[0]);

        int64_t consumed_rows       = mb - in_slide[0];
        int64_t remaining_in_size0  = std::max((int64_t)0, in_size0 - consumed_rows);
        int64_t remaining_out_size0 = out_size0 - 1;
        auto *  src_remain          = src_raw + consumed_rows * in_stride_0;
        auto *  dst_remain          = dst_raw + out_stride_0;

        size_t mc = remaining_in_size0 / 16;
        if (mc != 0) {
            _spe_pack_x8_m16n16_inner0_outer0_p0(src_remain, in_size1, in_stride_0, dst_remain, remaining_out_size0,
                                                 out_size1, out_stride_0, out_stride_1, pad_val, mc);
        }
        mc = remaining_in_size0 % 16;
        if (mc != 0) {
            auto * A1 = src_remain + (remaining_in_size0 / 16 * 16) * in_stride_0;
            auto * dst  = dst_remain + remaining_in_size0 / 16 * out_stride_0;
            _spe_pack_x8_m16n16_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, out_stride_0, out_stride_1,
                                                 pad_raw, pad_val, mc);
        }
        mc = remaining_out_size0 - (remaining_in_size0 + 15) / 16;
        if (mc != 0) {
            auto * dst = dst_remain + (remaining_in_size0 + 15) / 16 * out_stride_0;
            _spe_pack_x8_m16n16_inner0_outer0_p2(nullptr, 0, 0, 0, dst, remaining_out_size0, out_size1, out_stride_0,
                                                 out_stride_1, pad_val, mc);
        }
    }
}

template <size_t in_element_bytes,
          size_t out_element_bytes,
          size_t mb,
          size_t nb,
          bool perm_inner,
          bool perm_outer>
void spe_pack_slide_shuffle(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),  //
                            const MemRef2D *               outs,         //
                            STATIC_RANGE_ARGS(in_size, 2),               //
                            const std::array<int64_t, 4> * out_sizes,    //
                            STATIC_RANGE_ARGS(in_slide, 2),              //
                            int64_t dilation,                            //
                            void * pad_raw) {

    if (dilation != 1 && dilation != 3 && dilation != 5) return;

    const int64_t slide0 = in_slide[0];

    for (int64_t g = 0; g < dilation; ++g) {
        int64_t group_in_slide0 = (slide0 - g + dilation - 1) / dilation;
        int64_t first_input_row = g - slide0 + group_in_slide0 * dilation;
        int64_t group_in_size0 =
            (in_size[0] > first_input_row) ? ((in_size[0] - first_input_row + dilation - 1) / dilation) : 0;
        void * group_in_ptr = reinterpret_cast<int8_t *>(in) + in_offset + first_input_row * in_stride[0];
        std::array<int64_t, 2> group_in_stride = { in_stride[0] * dilation, in_stride[1] };
        std::array<int64_t, 2> group_in_size   = { group_in_size0, in_size[1] };
        std::array<int64_t, 2> group_in_slide  = { group_in_slide0, in_slide[1] };
        void * group_out_ptr = reinterpret_cast<int8_t *>(outs[g].ptr) + outs[g].offset;

        spe_pack_slide_shuffle_m16n16(group_in_ptr, 0, group_in_stride,
                                      group_out_ptr, 0, outs[g].stride,
                                      group_in_size, out_sizes[g],
                                      group_in_slide, pad_raw);
    }
}

template <>
void spe_pack_slide_shuffle<1, 1, 16, 16, false, false>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
    const MemRef2D * outs,
    STATIC_RANGE_ARGS(in_size, 2),
    const std::array<int64_t, 4> * out_sizes,
    STATIC_RANGE_ARGS(in_slide, 2),
    int64_t dilation,
    void * pad_raw) {
    const int64_t slide0 = in_slide[0];
    for (int64_t g = 0; g < dilation; ++g) {
        int64_t group_in_slide0 = (slide0 - g + dilation - 1) / dilation;
        int64_t first_input_row = g - slide0 + group_in_slide0 * dilation;
        int64_t group_in_size0  = (in_size[0] > first_input_row)
                                     ? ((in_size[0] - first_input_row + dilation - 1) / dilation) : 0;
        void * group_in_ptr = reinterpret_cast<int8_t *>(in) + in_offset + first_input_row * in_stride[0];
        std::array<int64_t, 2> group_in_stride = { in_stride[0] * dilation, in_stride[1] };
        std::array<int64_t, 2> group_in_size   = { group_in_size0, in_size[1] };
        std::array<int64_t, 2> group_in_slide  = { group_in_slide0, in_slide[1] };
        void * group_out_ptr = reinterpret_cast<int8_t *>(outs[g].ptr) + outs[g].offset;

        spe_pack_slide_shuffle_m16n16(group_in_ptr, 0, group_in_stride,
                                      group_out_ptr, 0, outs[g].stride,
                                      group_in_size, out_sizes[g],
                                      group_in_slide, pad_raw);
    }
}

spe_pack_slide_shuffle_function_def get_spe_pack_slide_shuffle_function(const uint64_t march,
                                                                        const size_t   in_element_bytes,
                                                                        const size_t   out_element_bytes,
                                                                        const size_t   mb,
                                                                        const size_t   nb,
                                                                        const bool     perm_inner,
                                                                        const bool     perm_outer) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<
            std::tuple<size_t, size_t, size_t, size_t, bool, bool, spe_pack_slide_shuffle_function_def>>
            func_table = {
                { 1UL, 1UL, 16, 16, false, false, spe_pack_slide_shuffle<1UL, 1UL, 16, 16, false, false> },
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
