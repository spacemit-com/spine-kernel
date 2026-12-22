// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

spe_pack_function_def get_spe_pack_function(const uint64_t march,
                                            const size_t   in_element_bytes,
                                            const size_t   out_element_bytes,
                                            const size_t   mb,
                                            const size_t   nb,
                                            const bool     perm_inner,
                                            const bool     perm_outer) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if ((arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        static const std::vector<std::tuple<size_t, size_t, size_t, size_t, size_t, bool, bool, spe_pack_function_def>>
            func_table = {
                {
                 // 1UL
                    { 32, 1UL, 1UL, 8, 8, true, true, spe_pack<1UL, 1UL, 8, 8, true, true> },
                 { 32, 1UL, 1UL, 8, 8, true, false, spe_pack<1UL, 1UL, 8, 8, true, false> },
                 { 32, 1UL, 1UL, 8, 8, false, false, spe_pack<1UL, 1UL, 8, 8, false, false> },
                 { 32, 1UL, 1UL, 8, 8, false, true, spe_pack<1UL, 1UL, 8, 8, false, true> },
                 { 32, 1UL, 1UL, 16, 8, false, false, spe_pack<1UL, 1UL, 16, 8, false, false> },
                 { 32, 1UL, 1UL, 16, 16, false, false, spe_pack<1UL, 1UL, 16, 16, false, false> },
                 // 2UL
                    { 0, 2UL, 2UL, 8, 8, false, false, spe_pack<2UL, 2UL, 8, 8, false, false> },
                 { 32, 2UL, 2UL, 8, 8, true, false, spe_pack<2UL, 2UL, 8, 8, true, false> },
                 { 32, 2UL, 2UL, 8, 16, false, false, spe_pack<2UL, 2UL, 8, 16, false, false> },
                 { 32, 2UL, 2UL, 16, 16, false, true, spe_pack<2UL, 2UL, 16, 16, false, true> },
                 { 32, 2UL, 2UL, 16, 16, true, false, spe_pack<2UL, 2UL, 16, 16, true, false> },
                 // 4UL
                    { 0, 4UL, 4UL, 8, 8, false, false, spe_pack<4UL, 4UL, 8, 8, false, false> },
                 { 32, 4UL, 4UL, 8, 8, true, false, spe_pack<4UL, 4UL, 8, 8, true, false> },
                 { 32, 4UL, 4UL, 8, 16, false, true, spe_pack<4UL, 4UL, 8, 16, false, true> },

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

}  // namespace mlir::speir::spekernel::rvv
