// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_pack_dnn_32x8_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <>
void spe_pack_dnn_32x8<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 32, 8, false, false>(  //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 2),                            //
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 2),                           //
    STATIC_RANGE_ARGS(in_size, 2),                                           //
    STATIC_RANGE_ARGS(out_size, 4),                                          //
    void * pad_raw) {
    auto pad_val = reinterpret_cast<_spe_fp16_ *>(pad_raw)[0];

    int64_t out_size0 = out_size[0];
    int64_t out_size1 = out_size[1];
    int64_t out_size2 = out_size[2];
    int64_t out_size3 = out_size[3];
    int64_t in_size0  = in_size[0];
    int64_t in_size1  = in_size[1];
    in_size0 = std::min(in_size0, out_size0 * 32);
    in_size1 = std::min(in_size1, out_size1 * 8);

    int64_t in_stride_0  = in_stride[0];
    int64_t in_stride_1  = in_stride[1];
    int64_t out_stride_0 = out_stride[0];
    int64_t out_stride_1 = out_stride[1];

    auto * src = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t mc  = in_size0 / 32;
    if (mc != 0) {
        _spe_pack_x16_m32n8_inner0_outer0_p0(src, in_size1, in_stride_0, dst, out_size0, out_size1, out_stride_0,
                                             out_stride_1, pad_val, mc);
    }

    mc = in_size0 % 32;
    mc = in_size0 % 32;
    if (mc != 0) {
        for (size_t mi = 0; mi < 32; mi += 16) {
            auto * A1  = reinterpret_cast<int8_t *>(in) + in_offset + (in_size0 / 32 * 32 + mi) * in_stride_0;
            auto * dst = reinterpret_cast<int8_t *>(out) + out_offset + in_size0 / 32 * out_stride_0 + mi * 16;

            A1 = mc >= (1 + mi) ? (A1) : (reinterpret_cast<int8_t *>(pad_raw));
            _spe_pack_x16_m32n8_inner0_outer0_p1(A1, in_size1, in_stride_0, dst, out_size1, out_stride_0, out_stride_1,
                                                 pad_raw, pad_val, mc, mi);
        }
    }
    mc = out_size0 - (in_size0 + 31) / 32;
    if (mc != 0) {
        dst = reinterpret_cast<int8_t *>(out) + out_offset + (in_size0 + 31) / 32 * out_stride_0;

        _spe_pack_x16_m32n8_inner0_outer0_p2(src, in_size0, in_size1, in_stride_0, dst, out_size0, out_size1,
                                             out_stride_0, out_stride_1, pad_val, mc);
    }
}

spe_pack_dnn_32x8_function_def get_spe_pack_dnn_32x8_function(const uint64_t march,
                                            const size_t   in_element_bytes,
                                            const size_t   out_element_bytes,
                                            const size_t   mb,
                                            const size_t   nb,
                                            const bool     perm_inner,
                                            const bool     perm_outer) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, size_t, bool, bool, spe_pack_dnn_32x8_function_def>>
            func_table = {
                {
                 { 128, 2UL, 2UL, 32, 8, false, false, spe_pack_dnn_32x8<2UL, 2UL, 32, 8, false, false> },

                 }
        };
        for (const auto & [vector_info_def, in_element_bytes_def, out_element_bytes_def, mb_def, nb_def, perm_inner_def,
                           perm_outer_def, func] : func_table) {
            if ((vector_info_def == 0 || vector_info_def == arch_info.fields.vector_info) &&
                in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def &&
                mb == mb_def && nb == nb_def && perm_inner == perm_inner_def && perm_outer == perm_outer_def) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
