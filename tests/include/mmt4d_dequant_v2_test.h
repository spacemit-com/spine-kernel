// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

#include <algorithm>
#include <array>
#include <type_traits>
#include <vector>

namespace mlir::speir::spekernel::test {

template <typename T, int64_t MB, int64_t NB, int64_t KB, bool HP> void VerifyMmt4dDequantV2(uint64_t march) {
    using Lhs   = ConstPackedPtr<int8_t, Tile2D<MB, KB>>;
    using Rhs   = ConstPackedPtr<int8_t, Tile2D<NB, KB>>;
    using Out   = PackedPtr<T, Tile2D<1, 1>>;
    using Param = std::conditional_t<HP, _spe_fp16_, float>;
    constexpr size_t flags =
        HP ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;

    auto plain = get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(march, flags);
    auto add   = get_spe_mmt4d_add_quantize_function_v2<Lhs, Rhs, Out>(march, flags);
    ASSERT_TRUE(plain);
    ASSERT_TRUE(add);
    // Comparing addresses catches an IME lookup that silently falls back to scalar.
    auto expected_plain = &spe_mmt4d_entry_v2<Lhs, Rhs, Out, scalar::spe_mmt4d_quantize_v2<Lhs, Rhs, Out, flags>>;
    auto expected_add = &spe_mmt4d_add_entry_v2<Lhs, Rhs, Out, scalar::spe_mmt4d_add_quantize_v2<Lhs, Rhs, Out, flags>>;
#if defined(__riscv_vector)
    if (march) {
        if constexpr (NB == 16) {
            expected_plain = &spe_mmt4d_entry_v2<Lhs, Rhs, Out, ime1::spe_mmt4d_quantize_v2<Lhs, Rhs, Out, flags>>;
            expected_add =
                &spe_mmt4d_add_entry_v2<Lhs, Rhs, Out, ime1::spe_mmt4d_add_quantize_v2<Lhs, Rhs, Out, flags>>;
        } else {
            expected_plain = &spe_mmt4d_entry_v2<Lhs, Rhs, Out, ime2::spe_mmt4d_quantize_v2<Lhs, Rhs, Out, flags>>;
            expected_add =
                &spe_mmt4d_add_entry_v2<Lhs, Rhs, Out, ime2::spe_mmt4d_add_quantize_v2<Lhs, Rhs, Out, flags>>;
        }
    }
#endif
    const auto plain_ptr = plain.template target<decltype(expected_plain)>();
    const auto add_ptr   = add.template target<decltype(expected_add)>();
    ASSERT_NE(plain_ptr, nullptr);
    ASSERT_NE(add_ptr, nullptr);
    EXPECT_EQ(*plain_ptr, expected_plain);
    EXPECT_EQ(*add_ptr, expected_add);
    using IntOut = PackedPtr<int8_t, Tile2D<1, 1>>;
    EXPECT_FALSE((get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, IntOut>(march, flags)));
    EXPECT_FALSE((get_spe_mmt4d_add_quantize_function_v2<Lhs, Rhs, IntOut>(march, flags)));
    if constexpr (NB == 32) {
        constexpr size_t wrong =
            HP ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT : EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT;
        EXPECT_FALSE((get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(march, wrong)));
        EXPECT_FALSE((get_spe_mmt4d_add_quantize_function_v2<Lhs, Rhs, Out>(march, wrong)));
    }
    plain(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, 0, NB, KB, 0, 0, nullptr);
    add(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, MB, 0, KB, 0, 0,
        nullptr);

    constexpr int64_t elem = sizeof(T);
    for (const auto & shape : std::array<std::array<int64_t, 3>, 4>{
             { { 1, 1, 1 }, { MB - 1, NB - 1, KB - 1 }, { MB, NB, KB }, { MB + 3, NB + 5, 2 * KB + 1 } }
    }) {
        const auto [m, n, k] = shape;
        SCOPED_TRACE(::testing::Message()
                     << "m=" << m << " n=" << n << " k=" << k << " flags=" << flags << " bytes=" << elem);
        const int64_t     mc = (m + MB - 1) / MB, nc = (n + NB - 1) / NB, kc = (k + KB - 1) / KB;
        const int64_t     sa = kc * MB * KB + 32, sb = kc * NB * KB + 64;
        constexpr int64_t ao = 16, bo = 32;
        const auto        x = [](int64_t i, int64_t t) {
            return (i * 13 + t * 5 + 2) % 19 - 9;
        };
        const auto y = [](int64_t j, int64_t t) {
            return (j * 11 + t * 7 + 1) % 17 - 8;
        };
        std::vector<int8_t> a(ao + mc * sa), b(bo + nc * sb);
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t t = 0; t < k; ++t) {
                a[ao + i / MB * sa + t / KB * MB * KB + i % MB * KB + t % KB] = x(i, t);
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t t = 0; t < k; ++t) {
                b[bo + j / NB * sb + t / KB * NB * KB + j % NB * KB + t % KB] = y(j, t);
            }
        }

        // Skip the first metadata tile and pad each row so both offsets and byte strides matter.
        constexpr int64_t    rs = MB + 2, cs = NB + 4;
        std::vector<int32_t> rows((mc + 1) * rs), cols((nc + 1) * cs);
        std::vector<Param>   scale((nc + 1) * cs), bias((nc + 1) * cs);
        for (int64_t i = 0; i < m; ++i) {
            rows[(i / MB + 1) * rs + i % MB] = i % 7 - 3;
        }
        for (int64_t j = 0; j < n; ++j) {
            const int64_t idx = (j / NB + 1) * cs + j % NB;
            cols[idx]         = j % 5 - 2;
            scale[idx]        = static_cast<Param>((11 + j % 6) * 0x1.004p-10f);
            bias[idx]         = static_cast<Param>((j % 7 - 3) * 0.0625f);
        }
        for (bool with_bias : { false, true }) {
            // Exercise both choices of optional row correction independently of bias.
            const bool                   with_rows = with_bias != (m == MB);
            spe_epilogue_params_t<float> ep{};
            auto &                       p     = ep.parameters;
            p.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
            p.ReQuantAndDeQuant.scale_stride_0 = cs * sizeof(Param);
            p.AddBias.bias                     = with_bias ? reinterpret_cast<float *>(bias.data()) : nullptr;
            p.AddBias.bias_stride_0            = cs * sizeof(Param);
            p.MinMaxClip.f_min_value           = -1.25f;
            p.MinMaxClip.f_max_value           = 1.75f;
            if constexpr (!HP) {
                p.MMT4D.cols_sum          = cols.data();
                p.MMT4D.cols_sum_stride_0 = cs * sizeof(int32_t);
                p.MMT4D.rows_sum          = with_rows ? rows.data() : nullptr;
                p.MMT4D.rows_sum_stride_0 = rs * sizeof(int32_t);
            }

            enum Mode { Plain, Add, InplaceAdd };

            for (Mode mode : { Plain, Add, InplaceAdd }) {
                const bool inplace = mode == InplaceAdd;
                SCOPED_TRACE(::testing::Message() << "mode=" << mode << " bias=" << with_bias);
                const int64_t op = n + 7, ob = MB * op + 11, oo = 5;
                const int64_t rp = inplace ? op : n + 3, rb = inplace ? ob : MB * rp + 9, ro = inplace ? oo : 3;
                const std::array<int64_t, 2> out_stride{ ob * elem, op * elem }, res_stride{ rb * elem, rp * elem };
                const T                      guard = static_cast<T>(-93.f);
                std::vector<T>               out(oo + mc * ob + 16, guard), res(ro + mc * rb + 16, guard), ref = out;
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t j = 0; j < n; ++j) {
                        int32_t dot = 0;
                        for (int64_t t = 0; t < k; ++t) {
                            dot += x(i, t) * y(j, t);
                        }
                        const auto idx = (j / NB + 1) * cs + j % NB;
                        if constexpr (!HP) {
                            dot += cols[idx] + (with_rows ? rows[(i / MB + 1) * rs + i % MB] : 0);
                        }
                        const Param product =
                            static_cast<Param>(static_cast<float>(dot) * static_cast<float>(scale[idx]));
                        const Param sum      = static_cast<Param>(static_cast<float>(product) +
                                                                  (with_bias ? static_cast<float>(bias[idx]) : 0.f));
                        const T     clipped  = static_cast<T>(std::clamp(static_cast<float>(sum), -1.25f, 1.75f));
                        // An FP32 addend has low bits the HP path must retain after widening.
                        const T     residual = static_cast<T>(((i + j) % 5 - 2) * 1.25f + 0x1p-13f);
                        res[ro + i / MB * rb + i % MB * rp + j] = residual;
                        ref[oo + i / MB * ob + i % MB * op + j] =
                            mode == Plain ? clipped :
                                            static_cast<T>(static_cast<float>(clipped) + static_cast<float>(residual));
                    }
                }
                if (mode == Plain) {
                    plain(a.data(), ao, { sa, MB * KB }, b.data(), bo, { sb, NB * KB }, out.data(), oo * elem,
                          out_stride, m, n, k, MB, NB, &ep);
                } else {
                    if (inplace) {
                        out = res;
                    }
                    add(a.data(), ao, { sa, MB * KB }, b.data(), bo, { sb, NB * KB }, inplace ? out.data() : res.data(),
                        ro * elem, res_stride, out.data(), oo * elem, out_stride, m, n, k, MB, NB, &ep);
                }
                for (size_t i = 0; i < out.size(); ++i) {
                    ASSERT_EQ(static_cast<float>(out[i]), static_cast<float>(ref[i])) << "slot " << i;
                }
            }
        }
    }
}

}  // namespace mlir::speir::spekernel::test
