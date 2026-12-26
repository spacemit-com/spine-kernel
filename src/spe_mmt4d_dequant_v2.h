// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_helper.h"
#include <algorithm>

namespace mlir::speir::spekernel::detail {

// Compute one dense tile before consuming the residual. The output and residual
// may alias exactly, and the residual may have a different row pitch otherwise.
template <auto matrix, typename L, typename R, typename O>
inline void dequant_add(L lhs,
                        STATIC_RANGE_ARGS(ls, 2),
                        R rhs,
                        STATIC_RANGE_ARGS(rs, 2),
                        spe_mmt4d_input_t<O> residual,
                        STATIC_RANGE_ARGS(xs, 2),
                        O out,
                        STATIC_RANGE_ARGS(os, 2),
                        int64_t m,
                        int64_t n,
                        int64_t k,
                        int64_t m0,
                        int64_t n0,
                        void *  ep) {
    using T              = typename O::raw_elem_t;
    constexpr int64_t mb = L::logical_tile_r, nb = R::logical_tile_r;
    constexpr int64_t pitch = nb * sizeof(T);
    alignas(64) T     tile[mb * nb];
    for (int64_t mi = 0; mi < m; mi += mb) {
        const auto mr = std::min(m - mi, mb);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const auto nr = std::min(n - ni, nb);
            matrix(L(byte_offset(lhs.data(), mi / mb * ls[0])), ls, R(byte_offset(rhs.data(), ni / nb * rs[0])), rs,
                   O(tile), { mb * pitch, pitch }, mr, nr, k, m0 + mi, n0 + ni, ep);
            for (int64_t i = 0; i < mr; ++i) {
                auto *       dst = byte_offset(out.data() + ni, mi / mb * os[0] + i * os[1]);
                const auto * x   = byte_offset(residual.data() + ni, mi / mb * xs[0] + i * xs[1]);
                const auto * y   = tile + i * nb;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
                for (int64_t j = 0; j < nr;) {
                    if constexpr (std::is_same_v<T, float>) {
                        const auto vl = __riscv_vsetvl_e32m2(nr - j);
                        __riscv_vse32_v_f32m2(dst + j,
                                              __riscv_vfadd_vv_f32m2(__riscv_vle32_v_f32m2(x + j, vl),
                                                                     __riscv_vle32_v_f32m2(y + j, vl), vl),
                                              vl);
                        j += vl;
                    } else {
                        const auto vl = __riscv_vsetvl_e16m1(nr - j);
                        __riscv_vse16_v_f16m1(dst + j,
                                              __riscv_vfadd_vv_f16m1(__riscv_vle16_v_f16m1(x + j, vl),
                                                                     __riscv_vle16_v_f16m1(y + j, vl), vl),
                                              vl);
                        j += vl;
                    }
                }
#else
                for (int64_t j = 0; j < nr; ++j) {
                    dst[j] = static_cast<T>(static_cast<float>(y[j]) + static_cast<float>(x[j]));
                }
#endif
            }
        }
    }
}
}  // namespace mlir::speir::spekernel::detail
