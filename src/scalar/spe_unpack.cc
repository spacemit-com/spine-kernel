// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void spe_unpack(void *                         in,
                int64_t                        in_offset,
                const std::array<int64_t, 2> & in_stride,
                void *                         out,
                int64_t                        out_offset,
                const std::array<int64_t, 2> & out_stride,
                const std::array<int64_t, 4> & in_size,
                const std::array<int64_t, 2> & out_size) {
    using in_type  = typename type_selector<in_element_bytes>::type;
    using out_type = typename type_selector<out_element_bytes>::type;

    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    if constexpr (perm_inner && perm_outer) {
        // [m // mb, n // nb, mb, nb] -> [n, m]
        for (int64_t mc = 0; mc < in_size[0]; ++mc, src_raw += in_stride[0]) {
            auto * src_n_raw = src_raw;
            for (int64_t nc = 0; nc < in_size[1]; ++nc, src_n_raw += in_stride[1]) {
                // contiguous for [mb, nb]
                auto * dst_data = dst_raw + mc * mb * out_stride[1] + nc * nb * out_stride[0];
                for (int64_t ni = 0; ni < nb; ++ni, dst_data += out_stride[0]) {
                    auto * src_block_data = reinterpret_cast<in_type *>(src_n_raw);
                    auto * dst_block_data = reinterpret_cast<out_type *>(dst_data);
                    for (int64_t mi = 0; mi < mb; ++mi, src_block_data += nb) {
                        dst_block_data[mi] = src_block_data[ni];
                    }
                }
            }
        }
    } else if constexpr (!perm_inner && !perm_outer) {
        // [m // mb, n // nb, mb, nb] -> [m, n]
        for (int64_t mc = 0; mc < in_size[0]; ++mc, src_raw += in_stride[0], dst_raw += out_stride[0] * mb) {
            auto   m_tile    = std::min(mb, out_size[0] - mc * mb);
            auto * src_n_raw = src_raw;
            auto * dst_n_raw = dst_raw;
            for (int64_t nc = 0; nc < in_size[1]; ++nc, src_n_raw += in_stride[1], dst_n_raw += out_stride[1] * nb) {
                // contiguous for [mb, nb]
                auto n_tile = std::min(nb, out_size[1] - nc * nb);
                for (int64_t mi = 0; mi < m_tile; ++mi) {
                    memcpy(dst_n_raw + mi * out_stride[0], src_n_raw + mi * nb * sizeof(in_type),
                           n_tile * out_stride[1]);
                }
            }
        }
    } else {
        SPE_ASSERT(0 && "not implement");
    }
}

spe_unpack_function_def get_spe_unpack_function(const uint64_t march,
                                                const size_t   in_element_bytes,
                                                const size_t   out_element_bytes,
                                                const size_t   mb,
                                                const size_t   nb,
                                                const bool     perm_inner,
                                                const bool     perm_outer) {
    static const std::vector<std::tuple<size_t, size_t, size_t, size_t, bool, bool, spe_unpack_function_def>>
        func_table = {
            {
             // 1UL
                { 1UL, 1UL, 8, 8, true, true, spe_unpack<1UL, 1UL, 8, 8, true, true> },
             { 1UL, 1UL, 8, 8, true, false, spe_unpack<1UL, 1UL, 8, 8, true, false> },
             { 1UL, 1UL, 8, 8, false, false, spe_unpack<1UL, 1UL, 8, 8, false, false> },
             { 1UL, 1UL, 8, 8, false, true, spe_unpack<1UL, 1UL, 8, 8, false, true> },
             { 1UL, 1UL, 16, 8, false, false, spe_unpack<1UL, 1UL, 16, 8, false, false> },
             { 1UL, 1UL, 16, 16, false, false, spe_unpack<1UL, 1UL, 16, 16, false, false> },
             { 1UL, 1UL, 32, 16, false, false, spe_unpack<1UL, 1UL, 32, 16, false, false> },
             // 2UL
                { 2UL, 2UL, 8, 8, false, false, spe_unpack<2UL, 2UL, 8, 8, false, false> },
             { 2UL, 2UL, 8, 8, true, false, spe_unpack<2UL, 2UL, 8, 8, true, false> },
             { 2UL, 2UL, 8, 16, false, false, spe_unpack<2UL, 2UL, 8, 16, false, false> },
             { 2UL, 2UL, 16, 8, true, false, spe_unpack<2UL, 2UL, 16, 8, true, false> },
             { 2UL, 2UL, 16, 16, true, false, spe_unpack<2UL, 2UL, 16, 16, true, false> },
             { 2UL, 2UL, 16, 8, false, false, spe_unpack<2UL, 2UL, 16, 8, false, false> },
             { 2UL, 2UL, 32, 8, false, false, spe_unpack<2UL, 2UL, 32, 8, false, false> },
             // 4UL
                { 4UL, 4UL, 8, 8, false, false, spe_unpack<4UL, 4UL, 8, 8, false, false> },
             { 4UL, 4UL, 8, 8, true, false, spe_unpack<4UL, 4UL, 8, 8, true, false> },
             { 4UL, 4UL, 8, 16, false, true, spe_unpack<4UL, 4UL, 8, 16, false, true> },
             { 4UL, 4UL, 8, 16, false, false, spe_unpack<4UL, 4UL, 8, 16, false, false> },
             { 4UL, 4UL, 8, 16, true, false, spe_unpack<4UL, 4UL, 8, 16, true, false> },
             { 4UL, 4UL, 8, 16, true, true, spe_unpack<4UL, 4UL, 8, 16, true, true> },

             }
    };
    for (const auto & [in_element_bytes_def, out_element_bytes_def, mb_def, nb_def, perm_inner_def, perm_outer_def,
                       func] : func_table) {
        if (in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def && mb == mb_def &&
            nb == nb_def && perm_inner == perm_inner_def && perm_outer == perm_outer_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
