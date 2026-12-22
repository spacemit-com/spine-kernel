// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_unpack_x8_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_unpack<sizeof(int8_t), sizeof(int8_t), 32, 16, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                           //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                          //
    STATIC_RANGE_ARGS(in_size, 4),                                      //
    STATIC_RANGE_ARGS(out_size, 2)) {
    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    _spe_unpack_x8_m32n16(src, in_stride[0], in_stride[1], dst, out_size[0], out_size[1], out_stride[0]);
}

template <>
void spe_unpack<sizeof(int8_t), sizeof(int8_t), 8, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),                         //
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),                        //
    STATIC_RANGE_ARGS(in_size, 4),                                    //
    STATIC_RANGE_ARGS(out_size, 2)) {
    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    _spe_unpack_x8_m8n8(src, in_size[1], in_stride[0], dst, out_size[0], out_size[1], out_stride[0]);
}

spe_unpack_function_def get_spe_unpack_function(const uint64_t march,
                                                const size_t   in_element_bytes,
                                                const size_t   out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb,
                                                const bool     perm_inner,
                                                const bool     perm_outer) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, bool, bool, spe_unpack_function_def>>
            func_table = {
                { // 1UL
                  { 1UL, 1UL, 32, 16, false, false, spe_unpack<1UL, 1UL, 32, 16, false, false> },
                 { 1UL, 1UL, 8, 8, false, false, spe_unpack<1UL, 1UL, 8, 8, false, false> }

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
