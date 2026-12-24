// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace mlir::speir::spekernel::test {
namespace {

SpineArchInfoDef MakeIme2Arch() {
    SpineArchInfoDef arch{};
#if defined(__riscv_vector)
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
#endif
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    return arch;
}

TEST(Ime2Mmt4dAddV2, FactoryRejectsUnsupportedEpilogueAndEmptyExtentsNoOp) {
    using FpLhs  = ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>;
    using FpRhs  = ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>;
    using FpOut  = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
    using Q16Lhs = ConstPackedPtr<int8_t, Tile2D<16, 16>>;
    using Q32Lhs = ConstPackedPtr<int8_t, Tile2D<32, 16>>;
    using QRhs   = ConstPackedPtr<int8_t, Tile2D<32, 16>>;
    using QOut   = PackedPtr<int8_t, Tile2D<1, 1>>;

    const auto arch = MakeIme2Arch();
    EXPECT_EQ((get_spe_mmt4d_add_function_v2<FpLhs, FpRhs, FpOut>(arch.value, EPILOGUE_TYPE_NONE)), nullptr);
    EXPECT_EQ((get_spe_mmt4d_add_function_v2<FpLhs, FpRhs, FpOut>(0, EPILOGUE_TYPE_NONE)), nullptr);
    EXPECT_EQ((get_spe_mmt4d_add_quantize_function_v2<Q16Lhs, QRhs, QOut>(arch.value, EPILOGUE_TYPE_NONE)), nullptr);
    EXPECT_EQ((get_spe_mmt4d_add_quantize_function_v2<Q32Lhs, QRhs, QOut>(arch.value, EPILOGUE_TYPE_NONE)), nullptr);

    auto fp_fn = get_spe_mmt4d_add_function_v2<FpLhs, FpRhs, FpOut>(arch.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    auto fp_hp_fn =
        get_spe_mmt4d_add_function_v2<FpLhs, FpRhs, FpOut>(arch.value, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    auto q_fn = get_spe_mmt4d_add_quantize_function_v2<Q16Lhs, QRhs, QOut>(arch.value,
                                                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    ASSERT_TRUE(fp_fn);
    ASSERT_TRUE(fp_hp_fn);
    ASSERT_TRUE(q_fn);
    fp_fn(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, 0, 32, 8, 0, 0,
          nullptr);
    fp_hp_fn(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, 0, 32, 8, 0, 0,
             nullptr);
    q_fn(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, 16, 0, 16, 0, 0,
         nullptr);
}

template <size_t epilogue_type> void VerifyIme2Fp16Add() {
    constexpr int64_t mb = 16, nb = 32, kb = 8;
    constexpr bool    hp = epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP;
    using Lhs            = ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>;
    using Rhs            = ConstPackedPtr<_spe_fp16_, Tile2D<nb, kb>>;
    using Out            = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;

    const auto arch_ime2 = MakeIme2Arch();
    auto       ime2_fn   = get_spe_mmt4d_add_function_v2<Lhs, Rhs, Out>(arch_ime2.value, epilogue_type);
    auto       scalar_fn = get_spe_mmt4d_add_function_v2<Lhs, Rhs, Out>(0, epilogue_type);
    ASSERT_TRUE(ime2_fn);
    ASSERT_TRUE(scalar_fn);

#if defined(__riscv_vector)
    using Ime2Entry =
        decltype(&spe_mmt4d_add_entry_v2<Lhs, Rhs, Out, ime2::spe_mmt4d_add_v2<Lhs, Rhs, Out, epilogue_type>>);
    ASSERT_NE(ime2_fn.template target<Ime2Entry>(), nullptr);
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "IME2 requires vlenb=128, got " << __riscv_vlenb();
    }
#endif

    for (bool inplace : { false, true }) {
        for (bool with_bias : { false, true }) {
            for (const auto & shape : std::vector<std::array<int64_t, 3>>{
                     { 1,  1,  1  },
                     { 15, 31, 7  },
                     { 16, 32, 8  },
                     { 17, 33, 17 },
            }) {
                const int64_t m = shape[0], n = shape[1], k = shape[2];
                const int64_t mc = (m + mb - 1) / mb, nc = (n + nb - 1) / nb, kc = (k + kb - 1) / kb;
                const int64_t lhs_offset     = 16;
                const int64_t rhs_offset     = 32;
                const int64_t res_offset     = 8;
                const int64_t out_offset     = inplace ? res_offset : 10;
                const int64_t lhs_row_stride = kc * mb * kb * sizeof(_spe_fp16_) + 32;
                const int64_t rhs_row_stride = kc * nb * kb * sizeof(_spe_fp16_) + 32;
                const int64_t res_row_pitch  = (n + 7) * sizeof(_spe_fp16_);
                const int64_t out_row_pitch  = inplace ? res_row_pitch : (n + 5) * sizeof(_spe_fp16_);
                const int64_t res_blk_stride = mb * res_row_pitch + (inplace ? 16 : 24);
                const int64_t out_blk_stride = inplace ? res_blk_stride : (mb * out_row_pitch + 16);

                std::vector<uint8_t> lhs(lhs_offset + mc * lhs_row_stride, 0);
                std::vector<uint8_t> rhs(rhs_offset + nc * rhs_row_stride, 0);
                std::vector<float>   lhs_f(m * k, 0.f);
                std::vector<float>   rhs_f(n * k, 0.f);
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t t = 0; t < k; ++t) {
                        const _spe_fp16_ v = static_cast<_spe_fp16_>(0.25f * ((i * 3 + t * 5) % 9 - 4));
                        lhs_f[i * k + t]   = static_cast<float>(v);
                        auto * p = reinterpret_cast<_spe_fp16_ *>(lhs.data() + lhs_offset + (i / mb) * lhs_row_stride +
                                                                  (t / kb) * mb * kb * sizeof(_spe_fp16_));
                        p[(i % mb) * kb + (t % kb)] = v;
                    }
                }
                for (int64_t j = 0; j < n; ++j) {
                    for (int64_t t = 0; t < k; ++t) {
                        const _spe_fp16_ v = static_cast<_spe_fp16_>(0.25f * ((j * 7 + t * 3) % 9 - 4));
                        rhs_f[j * k + t]   = static_cast<float>(v);
                        auto * p = reinterpret_cast<_spe_fp16_ *>(rhs.data() + rhs_offset + (j / nb) * rhs_row_stride +
                                                                  (t / kb) * nb * kb * sizeof(_spe_fp16_));
                        p[(j % nb) * kb + (t % kb)] = v;
                    }
                }

                using BiasT                   = std::conditional_t<hp, _spe_fp16_, float>;
                const int64_t      bias_pitch = nb + 4;
                std::vector<BiasT> bias((nc + 1) * bias_pitch, static_cast<BiasT>(0.f));
                for (int64_t j = 0; j < n; ++j) {
                    bias[(1 + j / nb) * bias_pitch + (j % nb)] =
                        static_cast<BiasT>(0.5f * static_cast<float>((j % 7) - 3));
                }

                // Tight clip bounds [-1.0, 1.5] with residual in [-2.5, 2.5] exercise Clip-before-Add:
                // clipped dot+bias is in [-1.0, 1.5], and adding residual pushes outputs outside [-1.0, 1.5].
                const float                  clip_lo = -1.0f;
                const float                  clip_hi = 1.5f;
                spe_epilogue_params_t<BiasT> ep{};
                ep.parameters.AddBias.bias           = with_bias ? bias.data() : nullptr;
                ep.parameters.AddBias.bias_stride_0  = bias_pitch * static_cast<int64_t>(sizeof(BiasT));
                ep.parameters.MinMaxClip.f_min_value = clip_lo;
                ep.parameters.MinMaxClip.f_max_value = clip_hi;

                const _spe_fp16_     kGuard = static_cast<_spe_fp16_>(-7.5f);
                std::vector<uint8_t> residual(res_offset + mc * res_blk_stride + 32, 0);
                std::vector<uint8_t> out_ime2(out_offset + mc * out_blk_stride + 32, 0);
                std::vector<uint8_t> out_scalar(out_offset + mc * out_blk_stride + 32, 0);
                const auto           fill_guard = [&](std::vector<uint8_t> & buf) {
                    for (size_t p = 0; p + sizeof(_spe_fp16_) <= buf.size(); p += sizeof(_spe_fp16_)) {
                        std::memcpy(buf.data() + p, &kGuard, sizeof(_spe_fp16_));
                    }
                };
                fill_guard(residual);
                fill_guard(out_ime2);
                fill_guard(out_scalar);
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t j = 0; j < n; ++j) {
                        const _spe_fp16_ v = static_cast<_spe_fp16_>(0.5f * ((i * 5 - j * 3) % 11 - 5));
                        auto *           p = reinterpret_cast<_spe_fp16_ *>(residual.data() + res_offset +
                                                                            (i / mb) * res_blk_stride + (i % mb) * res_row_pitch);
                        p[j]               = v;
                    }
                }
                const auto residual_snapshot = residual;
                if (inplace) {
                    out_ime2   = residual;
                    out_scalar = residual;
                }

                const std::array<int64_t, 2> lhs_stride{ lhs_row_stride,
                                                         mb * kb * static_cast<int64_t>(sizeof(_spe_fp16_)) };
                const std::array<int64_t, 2> rhs_stride{ rhs_row_stride,
                                                         nb * kb * static_cast<int64_t>(sizeof(_spe_fp16_)) };
                const std::array<int64_t, 2> res_stride{ res_blk_stride, res_row_pitch };
                const std::array<int64_t, 2> out_stride{ out_blk_stride, out_row_pitch };

                const void *  ime2_res_ptr   = inplace ? static_cast<const void *>(out_ime2.data()) : residual.data();
                const void *  scalar_res_ptr = inplace ? static_cast<const void *>(out_scalar.data()) : residual.data();
                const int64_t eff_res_offset = inplace ? out_offset : res_offset;
                const auto    eff_res_stride = inplace ? out_stride : res_stride;

                scalar_fn(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, scalar_res_ptr,
                          eff_res_offset, eff_res_stride, out_scalar.data(), out_offset, out_stride, m, n, k, 0, nb,
                          &ep);
                ime2_fn(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, ime2_res_ptr,
                        eff_res_offset, eff_res_stride, out_ime2.data(), out_offset, out_stride, m, n, k, 0, nb, &ep);

                if (!inplace) {
                    EXPECT_EQ(residual, residual_snapshot) << "out_rhs was mutated";
                }
                for (size_t p = 0; p + sizeof(_spe_fp16_) <= out_ime2.size(); p += sizeof(_spe_fp16_)) {
                    _spe_fp16_ a{}, b{};
                    std::memcpy(&a, out_ime2.data() + p, sizeof(_spe_fp16_));
                    std::memcpy(&b, out_scalar.data() + p, sizeof(_spe_fp16_));
                    EXPECT_NEAR(static_cast<float>(a), static_cast<float>(b), hp ? 2e-2f : 1e-2f)
                        << "hp=" << hp << " m=" << m << " n=" << n << " k=" << k << " byte=" << p
                        << " inplace=" << inplace << " bias=" << with_bias;
                }
                // Independent direct reference confirming Clip-before-Add semantics.
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t j = 0; j < n; ++j) {
                        float dot = 0.f;
                        for (int64_t t = 0; t < k; ++t) {
                            dot += lhs_f[i * k + t] * rhs_f[j * k + t];
                        }
                        _spe_fp16_ pre_clip{};
                        if constexpr (hp) {
                            pre_clip = static_cast<_spe_fp16_>(dot);
                            if (with_bias) {
                                pre_clip = static_cast<_spe_fp16_>(
                                    static_cast<float>(pre_clip) +
                                    static_cast<float>(bias[(1 + j / nb) * bias_pitch + (j % nb)]));
                            }
                        } else {
                            if (with_bias) {
                                dot += static_cast<float>(bias[(1 + j / nb) * bias_pitch + (j % nb)]);
                            }
                            pre_clip = static_cast<_spe_fp16_>(dot);
                        }
                        const _spe_fp16_ clipped =
                            static_cast<_spe_fp16_>(std::clamp(static_cast<float>(pre_clip), clip_lo, clip_hi));
                        _spe_fp16_ res_val{};
                        std::memcpy(&res_val,
                                    residual_snapshot.data() + res_offset + (i / mb) * res_blk_stride +
                                        (i % mb) * res_row_pitch + j * sizeof(_spe_fp16_),
                                    sizeof(_spe_fp16_));
                        const float expected = static_cast<float>(
                            static_cast<_spe_fp16_>(static_cast<float>(clipped) + static_cast<float>(res_val)));
                        _spe_fp16_ got{};
                        std::memcpy(&got,
                                    out_ime2.data() + out_offset + (i / mb) * out_blk_stride +
                                        (i % mb) * out_row_pitch + j * sizeof(_spe_fp16_),
                                    sizeof(_spe_fp16_));
                        EXPECT_NEAR(static_cast<float>(got), expected, hp ? 2e-2f : 1e-2f)
                            << "direct ref mismatch hp=" << hp << " i=" << i << " j=" << j;
                    }
                }
            }
        }
    }
}

TEST(Ime2Mmt4dAddV2, Fp16OutOfPlaceAndInplace) {
    VerifyIme2Fp16Add<EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>();
}

TEST(Ime2Mmt4dAddV2, Fp16HpOutOfPlaceAndInplace) {
    VerifyIme2Fp16Add<EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>();
}

template <int64_t mb, int64_t nb, int64_t kb, size_t epilogue_type>
void VerifyIme2AddQuantize(bool                                        inplace,
                           bool                                        with_bias,
                           bool                                        with_rows_sum,
                           const std::vector<std::array<int64_t, 3>> & shapes) {
    constexpr bool hp = epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT;
    using Param       = std::conditional_t<hp, _spe_fp16_, float>;
    using Lhs         = ConstPackedPtr<int8_t, Tile2D<mb, kb>>;
    using Rhs         = ConstPackedPtr<int8_t, Tile2D<nb, kb>>;
    using Out         = PackedPtr<int8_t, Tile2D<1, 1>>;

    const auto arch_ime2 = MakeIme2Arch();
    auto       ime2_fn   = get_spe_mmt4d_add_quantize_function_v2<Lhs, Rhs, Out>(arch_ime2.value, epilogue_type);
    auto       scalar_fn = get_spe_mmt4d_add_quantize_function_v2<Lhs, Rhs, Out>(0, epilogue_type);
    ASSERT_TRUE(ime2_fn);
    ASSERT_TRUE(scalar_fn);

#if defined(__riscv_vector)
    using Ime2Entry =
        decltype(&spe_mmt4d_add_entry_v2<Lhs, Rhs, Out, ime2::spe_mmt4d_add_quantize_v2<Lhs, Rhs, Out, epilogue_type>>);
    ASSERT_NE(ime2_fn.template target<Ime2Entry>(), nullptr);
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "IME2 requires vlenb=128, got " << __riscv_vlenb();
    }
#endif

    for (const auto & shape : shapes) {
        const int64_t m = shape[0], n = shape[1], k = shape[2];
        const int64_t mc = (m + mb - 1) / mb, nc = (n + nb - 1) / nb, kc = (k + kb - 1) / kb;
        const int64_t lhs_offset     = 16;
        const int64_t rhs_offset     = 32;
        const int64_t res_offset     = 7;
        const int64_t out_offset     = inplace ? res_offset : 11;
        const int64_t lhs_row_stride = kc * mb * kb + 32;
        const int64_t rhs_row_stride = kc * nb * kb + 32;
        const int64_t res_row_pitch  = n + 11;
        const int64_t out_row_pitch  = inplace ? res_row_pitch : (n + 5);
        const int64_t res_blk_stride = mb * res_row_pitch + (inplace ? 13 : 21);
        const int64_t out_blk_stride = inplace ? res_blk_stride : (mb * out_row_pitch + 13);

        std::vector<int8_t> lhs(lhs_offset + mc * lhs_row_stride, 0);
        std::vector<int8_t> rhs(rhs_offset + nc * rhs_row_stride, 0);
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t t = 0; t < k; ++t) {
                lhs[lhs_offset + (i / mb) * lhs_row_stride + (t / kb) * mb * kb + (i % mb) * kb + (t % kb)] =
                    static_cast<int8_t>((i * 3 + t * 5) % 9 - 4);
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t t = 0; t < k; ++t) {
                rhs[rhs_offset + (j / nb) * rhs_row_stride + (t / kb) * nb * kb + (j % nb) * kb + (t % kb)] =
                    static_cast<int8_t>((j * 7 + t * 3) % 9 - 4);
            }
        }

        const int64_t        m_blocks = mc + 1, n_blocks = nc + 1;
        const int64_t        row_meta_pitch = mb + 3, col_meta_pitch = nb + 5;
        std::vector<int32_t> rows_sum(m_blocks * row_meta_pitch, 0);
        std::vector<int32_t> cols_sum(n_blocks * col_meta_pitch, 0);
        std::vector<Param>   scale(n_blocks * col_meta_pitch, static_cast<Param>(0));
        std::vector<Param>   bias(n_blocks * col_meta_pitch, static_cast<Param>(0));
        for (int64_t i = 0; i < m; ++i) {
            rows_sum[(1 + i / mb) * row_meta_pitch + (i % mb)] = static_cast<int32_t>((i % 5) - 2);
        }
        for (int64_t j = 0; j < n; ++j) {
            const int64_t idx = (1 + j / nb) * col_meta_pitch + (j % nb);
            cols_sum[idx]     = static_cast<int32_t>((j % 7) - 3);
            scale[idx]        = static_cast<Param>(0.0625f * static_cast<float>((j % 3) + 1));
            bias[idx]         = static_cast<Param>(0.25f * static_cast<float>((j % 5) - 2));
        }

        spe_epilogue_params_t<float> ep{};
        ep.parameters.MMT4D.rows_sum                   = with_rows_sum ? rows_sum.data() : nullptr;
        ep.parameters.MMT4D.rows_sum_stride_0          = row_meta_pitch * sizeof(int32_t);
        ep.parameters.MMT4D.cols_sum                   = cols_sum.data();
        ep.parameters.MMT4D.cols_sum_stride_0          = col_meta_pitch * sizeof(int32_t);
        ep.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = col_meta_pitch * sizeof(Param);
        ep.parameters.AddBias.bias                     = with_bias ? reinterpret_cast<float *>(bias.data()) : nullptr;
        ep.parameters.AddBias.bias_stride_0            = col_meta_pitch * sizeof(Param);
        ep.parameters.MinMaxClip.f_min_value           = -16.f;
        ep.parameters.MinMaxClip.f_max_value           = 24.f;
        ep.parameters.MinMaxClip.min_value             = -128;
        ep.parameters.MinMaxClip.max_value             = 127;
        ep.parameters.InplaceAddOrMul.rhs_zero_point   = -3;
        ep.parameters.InplaceAddOrMul.rhs_scale        = 0.25f;
        ep.parameters.InplaceAddOrMul.out_zero_point   = 5;
        ep.parameters.InplaceAddOrMul.out_scale        = 2.f;

        constexpr int8_t    kGuard = -99;
        std::vector<int8_t> residual(res_offset + mc * res_blk_stride + 16, kGuard);
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                residual[res_offset + (i / mb) * res_blk_stride + (i % mb) * res_row_pitch + j] =
                    static_cast<int8_t>((i * 11 - j * 7) % 41 - 20);
            }
        }
        const auto          residual_snapshot = residual;
        std::vector<int8_t> out_ime2(out_offset + mc * out_blk_stride + 16, kGuard);
        std::vector<int8_t> out_scalar(out_offset + mc * out_blk_stride + 16, kGuard);
        if (inplace) {
            out_ime2   = residual;
            out_scalar = residual;
        }

        const std::array<int64_t, 2> lhs_stride{ lhs_row_stride, mb * kb };
        const std::array<int64_t, 2> rhs_stride{ rhs_row_stride, nb * kb };
        const std::array<int64_t, 2> res_stride{ res_blk_stride, res_row_pitch };
        const std::array<int64_t, 2> out_stride{ out_blk_stride, out_row_pitch };

        const void *  ime2_res_ptr   = inplace ? static_cast<const void *>(out_ime2.data()) : residual.data();
        const void *  scalar_res_ptr = inplace ? static_cast<const void *>(out_scalar.data()) : residual.data();
        const int64_t eff_res_offset = inplace ? out_offset : res_offset;
        const auto    eff_res_stride = inplace ? out_stride : res_stride;

        scalar_fn(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, scalar_res_ptr,
                  eff_res_offset, eff_res_stride, out_scalar.data(), out_offset, out_stride, m, n, k, mb, nb, &ep);
        ime2_fn(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, ime2_res_ptr, eff_res_offset,
                eff_res_stride, out_ime2.data(), out_offset, out_stride, m, n, k, mb, nb, &ep);

        if (!inplace) {
            EXPECT_EQ(residual, residual_snapshot) << "out_rhs was mutated";
        }
        ASSERT_EQ(out_ime2.size(), out_scalar.size());
        for (size_t idx = 0; idx < out_ime2.size(); ++idx) {
            EXPECT_NEAR(static_cast<int>(out_ime2[idx]), static_cast<int>(out_scalar[idx]), hp ? 1 : 0)
                << "m=" << m << " n=" << n << " k=" << k << " idx=" << idx << " inplace=" << inplace
                << " bias=" << with_bias << " rows=" << with_rows_sum;
        }
    }
}

TEST(Ime2Mmt4dAddV2, QuantizeOrdinaryOutOfPlaceAndInplace) {
    const std::vector<std::array<int64_t, 3>> shapes{
        { 1,  1,  1  },
        { 7,  15, 15 },
        { 8,  31, 16 },
        { 16, 32, 16 },
        { 17, 33, 33 },
    };
    for (bool inplace : { false, true }) {
        for (bool with_bias : { false, true }) {
            for (bool with_rows_sum : { false, true }) {
                VerifyIme2AddQuantize<16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(inplace, with_bias,
                                                                                             with_rows_sum, shapes);
            }
        }
    }
}

TEST(Ime2Mmt4dAddV2, QuantizeHpOutOfPlaceAndInplace) {
    const std::vector<std::array<int64_t, 3>> shapes{
        { 1,  1,  1  },
        { 15, 7,  15 },
        { 16, 32, 16 },
        { 17, 31, 16 },
        { 32, 32, 32 },
        { 33, 33, 33 },
    };
    for (bool inplace : { false, true }) {
        for (bool with_bias : { false, true }) {
            VerifyIme2AddQuantize<32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(inplace, with_bias, false,
                                                                                            shapes);
        }
    }
}

}  // namespace
}  // namespace mlir::speir::spekernel::test
