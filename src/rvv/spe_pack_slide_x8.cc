// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_slide_x8_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_pack_slide<sizeof(int8_t), sizeof(int8_t), 8, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                             //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                            //
    STATIC_RANGE_ARGS(in_size, 2),                                        //
    STATIC_RANGE_ARGS(out_size, 4),                                       //
    STATIC_RANGE_ARGS(in_slide, 2),                                       //
    void * pad_raw) {
    pack_slide_x8<8>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, in_slide, pad_raw);
}

template <>
void spe_pack_slide<sizeof(int8_t), sizeof(int8_t), 16, 16, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                               //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                              //
    STATIC_RANGE_ARGS(in_size, 2),                                          //
    STATIC_RANGE_ARGS(out_size, 4),                                         //
    STATIC_RANGE_ARGS(in_slide, 2),                                         //
    void * pad_raw) {
    pack_slide_x8<16>(in, in_offset, in_stride, out, out_offset, out_stride, in_size, out_size, in_slide, pad_raw);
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
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, bool, bool, spe_pack_slide_function_def>>
            func_table = {
                {
                 // 1UL
                    { 1UL, 1UL, 8, 8, false, false, spe_pack_slide<1UL, 1UL, 8, 8, false, false> },
                 { 1UL, 1UL, 16, 16, false, false, spe_pack_slide<1UL, 1UL, 16, 16, false, false> },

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
}  // namespace mlir::speir::spekernel::rvv
