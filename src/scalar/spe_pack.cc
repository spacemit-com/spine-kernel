// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void spe_pack(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
              MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
              STATIC_RANGE_ARGS(in_size, 2),
              STATIC_RANGE_ARGS(out_size, 4),
              void * pad_raw) {
    using in_type  = typename type_selector<in_element_bytes>::type;
    using out_type = typename type_selector<out_element_bytes>::type;
    auto pad_val   = reinterpret_cast<out_type *>(pad_raw)[0];

    auto * src_raw = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * dst_raw = reinterpret_cast<int8_t *>(out) + out_offset;

    if constexpr (perm_inner && perm_outer) {
        // [m, n] -> [n // nb, m // mb, nb, mb]
        for (int64_t nc = 0; nc < out_size[0]; ++nc, dst_raw += out_stride[0]) {
            auto * dst_m_raw = dst_raw;
            for (int64_t mc = 0; mc < out_size[1]; ++mc, dst_m_raw += out_stride[1]) {
                // contiguous for [nb, mb]
                auto * dst_data = reinterpret_cast<out_type *>(dst_m_raw);

                for (int64_t ni = 0; ni < nb; ++ni) {
                    for (int64_t mi = 0; mi < mb; ++mi) {
                        int64_t m_idx = (mc * mb + mi);
                        int64_t n_idx = (nc * nb + ni);
                        if (m_idx < in_size[0] && n_idx < in_size[1]) {
                            dst_data[ni * mb + mi] =
                                *reinterpret_cast<in_type *>(src_raw + m_idx * in_stride[0] + n_idx * in_stride[1]);
                        } else {
                            dst_data[ni * mb + mi] = pad_val;
                        }
                    }
                }
            }
        }
    } else if constexpr (!perm_inner && !perm_outer) {
        // [m, n] -> [m // mb, n // nb, mb, nb]
        for (int64_t mc = 0; mc < out_size[0]; ++mc, dst_raw += out_stride[0]) {
            auto * dst_n_raw = dst_raw;
            for (int64_t nc = 0; nc < out_size[1]; ++nc, dst_n_raw += out_stride[1]) {
                // contiguous for [mb, nb]
                auto * dst_data = reinterpret_cast<out_type *>(dst_n_raw);

                for (int64_t mi = 0; mi < mb; ++mi) {
                    for (int64_t ni = 0; ni < nb; ++ni) {
                        int64_t m_idx = (mc * mb + mi);
                        int64_t n_idx = (nc * nb + ni);
                        if (m_idx < in_size[0] && n_idx < in_size[1]) {
                            dst_data[mi * nb + ni] =
                                *reinterpret_cast<in_type *>(src_raw + m_idx * in_stride[0] + n_idx * in_stride[1]);
                        } else {
                            dst_data[mi * nb + ni] = pad_val;
                        }
                    }
                }
            }
        }
    } else if constexpr (!perm_inner && perm_outer) {
        // [m, n] -> [n // nb, m // mb, mb, nb]
        for (int64_t nc = 0; nc < out_size[0]; ++nc, dst_raw += out_stride[0]) {
            auto * dst_m_raw = dst_raw;
            for (int64_t mc = 0; mc < out_size[1]; ++mc, dst_m_raw += out_stride[1]) {
                // contiguous for [mb, nb]
                auto * dst_data = reinterpret_cast<out_type *>(dst_m_raw);
                for (int64_t mi = 0; mi < mb; ++mi) {
                    for (int64_t ni = 0; ni < nb; ++ni) {
                        int64_t m_idx = (mc * mb + mi);
                        int64_t n_idx = (nc * nb + ni);
                        if (m_idx < in_size[0] && n_idx < in_size[1]) {
                            dst_data[mi * nb + ni] =
                                *reinterpret_cast<in_type *>(src_raw + m_idx * in_stride[0] + n_idx * in_stride[1]);
                        } else {
                            dst_data[mi * nb + ni] = pad_val;
                        }
                    }
                }
            }
        }
    } else if constexpr (perm_inner && !perm_outer) {
        // [m, n] -> [m // mb, n // nb, nb, mb]
        for (int64_t mc = 0; mc < out_size[0]; ++mc, dst_raw += out_stride[0]) {
            auto * dst_n_raw = dst_raw;
            for (int64_t nc = 0; nc < out_size[1]; ++nc, dst_n_raw += out_stride[1]) {
                // contiguous for [nb, mb]
                auto * dst_data = reinterpret_cast<out_type *>(dst_n_raw);
                for (int64_t ni = 0; ni < nb; ++ni) {
                    for (int64_t mi = 0; mi < mb; ++mi) {
                        int64_t m_idx = (mc * mb + mi);
                        int64_t n_idx = (nc * nb + ni);
                        if (m_idx < in_size[0] && n_idx < in_size[1]) {
                            dst_data[ni * mb + mi] =
                                *reinterpret_cast<in_type *>(src_raw + m_idx * in_stride[0] + n_idx * in_stride[1]);
                        } else {
                            dst_data[ni * mb + mi] = pad_val;
                        }
                    }
                }
            }
        }
    }
}

spe_pack_function_def get_spe_pack_function(const uint64_t march,
                                            const size_t   in_element_bytes,
                                            const size_t   out_element_bytes,
                                            const size_t   mb,
                                            const size_t   nb,
                                            const bool     perm_inner,
                                            const bool     perm_outer) {
    static const std::vector<std::tuple<size_t, size_t, size_t, size_t, bool, bool, spe_pack_function_def>>
        func_table = {
            {
                // 1UL
                { 1UL, 1UL, 8,  8,  true,  true,  spe_pack<1UL, 1UL, 8,  8,  true,  true>  },
                { 1UL, 1UL, 8,  8,  true,  false, spe_pack<1UL, 1UL, 8,  8,  true,  false> },
                { 1UL, 1UL, 8,  8,  false, false, spe_pack<1UL, 1UL, 8,  8,  false, false> },
                { 1UL, 1UL, 8,  8,  false, true,  spe_pack<1UL, 1UL, 8,  8,  false, true>  },
                { 1UL, 1UL, 16, 8,  false, false, spe_pack<1UL, 1UL, 16, 8,  false, false> },
                { 1UL, 1UL, 16, 16, false, false, spe_pack<1UL, 1UL, 16, 16, false, false> },
                { 1UL, 1UL, 16, 16, true,  true,  spe_pack<1UL, 1UL, 16, 16, true,  true>  },
                { 1UL, 1UL, 32, 16, false, false, spe_pack<1UL, 1UL, 32, 16, false, false> },
                { 1UL, 1UL, 16, 32, true,  true,  spe_pack<1UL, 1UL, 16, 32, true,  true>  },
                // 2UL
                { 2UL, 2UL, 8,  8,  false, false, spe_pack<2UL, 2UL, 8,  8,  false, false> },
                { 2UL, 2UL, 8,  8,  true,  false, spe_pack<2UL, 2UL, 8,  8,  true,  false> },
                { 2UL, 2UL, 8,  16, false, false, spe_pack<2UL, 2UL, 8,  16, false, false> },
                { 2UL, 2UL, 16, 8,  true,  false, spe_pack<2UL, 2UL, 16, 8,  true,  false> },
                { 2UL, 2UL, 16, 16, true,  false, spe_pack<2UL, 2UL, 16, 16, true,  false> },
                { 2UL, 2UL, 16, 16, false, true,  spe_pack<2UL, 2UL, 16, 16, false, true>  },
                { 2UL, 2UL, 16, 8,  false, false, spe_pack<2UL, 2UL, 16, 8,  false, false> },
                { 2UL, 2UL, 32, 8,  false, false, spe_pack<2UL, 2UL, 32, 8,  false, false> },
                { 2UL, 2UL, 8,  16, true,  true,  spe_pack<2UL, 2UL, 8,  16, true,  true>  },
                { 2UL, 2UL, 8,  32, true,  true,  spe_pack<2UL, 2UL, 8,  32, true,  true>  },
                // 4UL
                { 4UL, 4UL, 8,  8,  false, false, spe_pack<4UL, 4UL, 8,  8,  false, false> },
                { 4UL, 4UL, 8,  8,  true,  false, spe_pack<4UL, 4UL, 8,  8,  true,  false> },
                { 4UL, 4UL, 8,  16, false, true,  spe_pack<4UL, 4UL, 8,  16, false, true>  },
                { 4UL, 4UL, 8,  16, false, false, spe_pack<4UL, 4UL, 8,  16, false, false> },
                { 4UL, 4UL, 8,  16, true,  false, spe_pack<4UL, 4UL, 8,  16, true,  false> },
                { 4UL, 4UL, 8,  16, true,  true,  spe_pack<4UL, 4UL, 8,  16, true,  true>  },
                { 4UL, 4UL, 16, 8,  true,  false, spe_pack<4UL, 4UL, 16, 8,  true,  false> },
                { 4UL, 4UL, 32, 8,  true,  false, spe_pack<4UL, 4UL, 32, 8,  true,  false> },
                { 4UL, 4UL, 16, 8,  false, false, spe_pack<4UL, 4UL, 16, 8,  false, false> },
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
