// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_repack_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <>
void spe_repack<sizeof(int8_t), 32, 16>(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                        MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                        STATIC_RANGE_ARGS(in_size, 2),
                                        STATIC_RANGE_ARGS(out_size, 4),
                                        void * pad_raw) {
    auto   pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];
    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    if (in_size[0] >= out_size[0] * 4 && in_size[1] >= out_size[1] * 2) {
        repack_x8_mb32nb16(src_raw, in_size[0], out_size[1] * 2, in_stride[0], dst_raw, out_size[0], out_size[1],
                           out_stride[0], pad_val);
    } else {
        repack_x8_nb16_boundary(src_raw, in_size[0], in_size[1], in_stride[0], in_stride[1], dst_raw, out_size[0],
                                out_size[1], out_stride[0], out_stride[1], 32, pad_val);
    }
}

template <>
void spe_repack<sizeof(int8_t), 16, 16>(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                        MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                        STATIC_RANGE_ARGS(in_size, 2),
                                        STATIC_RANGE_ARGS(out_size, 4),
                                        void * pad_raw) {
    auto   pad_val = reinterpret_cast<int8_t *>(pad_raw)[0];
    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;
    if (in_size[0] >= out_size[0] * 2 && in_size[1] >= out_size[1] * 2) {
        repack_x8_mb16nb16(src_raw, in_size[0], out_size[1] * 2, in_stride[0], dst_raw, out_size[0], out_size[1],
                           out_stride[0], pad_val);
    } else {
        repack_x8_nb16_boundary(src_raw, in_size[0], in_size[1], in_stride[0], in_stride[1], dst_raw, out_size[0],
                                out_size[1], out_stride[0], out_stride[1], 16, pad_val);
    }
}

template <>
void spe_repack<sizeof(_spe_fp16_), 16, 8>(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                                           MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                                           STATIC_RANGE_ARGS(in_size, 2),
                                           STATIC_RANGE_ARGS(out_size, 4),
                                           void * pad_raw) {
    constexpr int64_t dst_mb = 16, dst_nb = 8;
    constexpr int64_t src_mb = 8, src_nb = 8;
    SPE_ASSERT(dst_mb % src_mb == 0);
    SPE_ASSERT(dst_nb % src_nb == 0);
    constexpr int64_t src_mb_count = dst_mb / src_mb;
    constexpr int64_t src_nb_count = dst_nb / src_nb;
    auto              pad_val      = reinterpret_cast<_spe_fp16_ *>(pad_raw)[0];
    auto *            src_raw      = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *            dst_raw      = reinterpret_cast<int8_t *>(out) + out_offset;
    int64_t           in_size0     = in_size[0];
    int64_t           in_size1     = in_size[1];
    int64_t           out_size0    = out_size[0];
    int64_t           out_size1    = out_size[1];
    in_size0                       = (in_size0 < (out_size0 * src_mb_count)) ? in_size0 : (out_size0 * src_mb_count);
    in_size1                       = (in_size1 < (out_size1 * src_nb_count)) ? in_size1 : (out_size1 * src_nb_count);

    if (in_size0 / src_mb_count != 0) {
        int8_t * src            = src_raw;
        int8_t * dst            = dst_raw;
        int64_t  out_size0_main = in_size0 / src_mb_count;
        repack_x16_mb16nb8_main(src, in_size1, dst, out_size0_main, out_size1, in_stride[0], out_stride[0], pad_val);
    }
    if (in_size0 % src_mb_count != 0) {
        int8_t * src = src_raw + in_size0 / src_mb_count * src_mb_count * in_stride[0];
        int8_t * dst = dst_raw + in_size0 / src_mb_count * out_stride[0];
        repack_x16_mb16nb8_tail(src, in_size1, dst, out_size1, pad_val);
    }

    if (out_size0 > ((in_size0 + src_mb_count - 1) / src_mb_count)) {
        spe_fill_n<2>(dst_raw + (in_size0 + src_mb_count - 1) / src_mb_count * out_stride[0],
                      (out_size0 - (in_size0 + src_mb_count - 1) / src_mb_count) * out_size[1] * 16 * 8, pad_raw);
    }
}

spe_repack_function_def get_spe_repack_function(const uint64_t march,
                                                const size_t   in_out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if ((arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, spe_repack_function_def>> func_table = {
            {
             { 128, 1UL, 32, 16, spe_repack<1UL, 32, 16> },
             { 128, 1UL, 16, 16, spe_repack<1UL, 16, 16> },
             { 128, 2UL, 16, 8, spe_repack<2UL, 16, 8> },
             }
        };
        for (const auto & [vector_info_def, data_type_bytes, mb_count, nb_count, func] : func_table) {
            if ((vector_info_def == 0 || vector_info_def == arch_info.fields.vector_info) &&
                in_out_element_bytes == data_type_bytes && mb == mb_count && nb == nb_count) {
                return func;
            }
        }
    }

    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
