// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
template <size_t in_out_element_bytes, size_t mb, size_t nb>
void spe_repack(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                STATIC_RANGE_ARGS(in_size, 2),
                STATIC_RANGE_ARGS(out_size, 4),
                void * pad_raw) {
    using in_out_type = typename type_selector<in_out_element_bytes>::type;

    constexpr int64_t src_mb = 8;
    constexpr int64_t src_nb = 8;
    SPE_ASSERT(mb % src_mb == 0);
    SPE_ASSERT(nb % src_nb == 0);
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto pad_val = reinterpret_cast<in_out_type *>(pad_raw)[0];

    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t mc = 0; mc < out_size[0]; ++mc, dst_raw += out_stride[0], src_raw += in_stride[0] * src_mb_count) {
        auto * dst_n_raw = dst_raw;
        auto * src_n_raw = src_raw;
        for (int64_t nc = 0; nc < out_size[1];
             ++nc, dst_n_raw += out_stride[1], src_n_raw += in_stride[1] * src_nb_count) {
            for (int64_t j = 0; j < src_mb_count; j++) {
                for (int64_t i = 0; i < src_nb_count; i++) {
                    if ((mc * src_mb_count + j) < in_size[0] && (nc * src_nb_count + i) < in_size[1]) {
                        spe_memcpy2d<in_out_element_bytes>(src_n_raw, i * in_stride[1] + j * in_stride[0],
                                                           src_nb * in_out_element_bytes, dst_n_raw,
                                                           (i * src_nb + j * src_mb * nb) * in_out_element_bytes,
                                                           nb * in_out_element_bytes, src_mb, src_nb);
                    } else {
                        for (int64_t k = 0; k < src_mb; k++) {
                            spe_fill_n<in_out_element_bytes>(
                                dst_n_raw + (i * src_nb + (k + j * src_mb) * nb) * in_out_element_bytes, src_nb,
                                pad_raw);
                        }
                    }
                }
            }
        }
    }
}

spe_repack_function_def get_spe_repack_function(const uint64_t march,
                                                const size_t   in_out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb) {
    static const std::vector<std::tuple<size_t, size_t, size_t, spe_repack_function_def>> func_table = {
        {
         { 1UL, 32, 16, spe_repack<1UL, 32, 16> },
         { 1UL, 16, 16, spe_repack<1UL, 16, 16> },
         { 2UL, 16, 8, spe_repack<2UL, 16, 8> },
         }
    };
    for (const auto & [data_type_bytes, mb_count, nb_count, func] : func_table) {
        if (in_out_element_bytes == data_type_bytes && mb == mb_count && nb == nb_count) {
            return func;
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::scalar
