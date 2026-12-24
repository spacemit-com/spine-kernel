// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace mlir::speir::spekernel::test {
namespace {

SpineArchInfoDef MakeRvvArch(size_t vector_bytes) {
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = static_cast<uint16_t>(vector_bytes);
    arch.fields.core_ext_info.fields.rvv = 1;
    return arch;
}

template <typename T, int64_t mb, int64_t nb, int64_t kb, size_t vector_bytes> void VerifyRvvMmt4dAdd() {
    using Lhs = ConstPackedPtr<T, Tile2D<mb, kb>>;
    using Rhs = ConstPackedPtr<T, Tile2D_T<nb, kb>>;
    using Out = PackedPtr<T, Tile2D<1, 1>>;

    const auto arch_rvv = MakeRvvArch(vector_bytes);
    auto       rvv_fn = get_spe_mmt4d_add_function_v2<Lhs, Rhs, Out>(arch_rvv.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    auto       scalar_fn = get_spe_mmt4d_add_function_v2<Lhs, Rhs, Out>(0, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    ASSERT_TRUE(rvv_fn);
    ASSERT_TRUE(scalar_fn);

#if defined(__riscv_vector)
    using RvvEntry =
        decltype(&spe_mmt4d_add_entry_v2<Lhs, Rhs, Out,
                                         rvv::spe_mmt4d_add_v2<Lhs, Rhs, Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>);
    ASSERT_NE(rvv_fn.template target<RvvEntry>(), nullptr);
    if (__riscv_vlenb() != vector_bytes) {
        GTEST_SKIP() << "Requires vlenb=" << vector_bytes << ", got " << __riscv_vlenb();
    }
#endif

    // Empty extents must be no-ops.
    rvv_fn(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, 0, nb, kb, 0, 0,
           nullptr);
    rvv_fn(nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, nullptr, 0, { 0, 0 }, mb, 0, kb, 0, 0,
           nullptr);

    const std::vector<std::array<int64_t, 3>> shapes{
        { 1,      1,      1      },
        { 7,      15,     7      },
        { mb,     nb,     kb     },
        { mb + 1, nb + 1, kb + 1 },
        { 17,     33,     17     },
    };

    for (bool inplace : { false, true }) {
        for (bool with_bias : { false, true }) {
            for (const auto & shape : shapes) {
                const int64_t m = shape[0], n = shape[1], k = shape[2];
                const int64_t mc = (m + mb - 1) / mb, nc = (n + nb - 1) / nb, kc = (k + kb - 1) / kb;
                const int64_t lhs_offset     = 16;
                const int64_t rhs_offset     = 32;
                const int64_t res_offset     = 8;
                const int64_t out_offset     = inplace ? res_offset : 16;
                const int64_t lhs_row_stride = kc * mb * kb * static_cast<int64_t>(sizeof(T)) + 32;
                const int64_t rhs_row_stride = kc * nb * kb * static_cast<int64_t>(sizeof(T)) + 32;
                const int64_t res_row_pitch  = (n + 7) * static_cast<int64_t>(sizeof(T));
                const int64_t out_row_pitch  = inplace ? res_row_pitch : (n + 5) * static_cast<int64_t>(sizeof(T));
                const int64_t res_blk_stride = mb * res_row_pitch + (inplace ? 16 : 24);
                const int64_t out_blk_stride = inplace ? res_blk_stride : (mb * out_row_pitch + 16);

                std::vector<uint8_t> lhs(lhs_offset + mc * lhs_row_stride, 0);
                std::vector<uint8_t> rhs(rhs_offset + nc * rhs_row_stride, 0);
                std::vector<float>   lhs_f(m * k, 0.f);
                std::vector<float>   rhs_f(n * k, 0.f);

                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t t = 0; t < k; ++t) {
                        const T v        = static_cast<T>(0.25f * ((i * 3 + t * 5) % 9 - 4));
                        lhs_f[i * k + t] = static_cast<float>(v);
                        auto * p         = reinterpret_cast<T *>(lhs.data() + lhs_offset + (i / mb) * lhs_row_stride +
                                                                 (t / kb) * mb * kb * sizeof(T));
                        p[(i % mb) * kb + (t % kb)] = v;
                    }
                }
                // RHS is Tile2D_T<nb, kb>: inner layout is [kb][nb], so element (j, t) is at (t % kb) * nb + (j % nb).
                for (int64_t j = 0; j < n; ++j) {
                    for (int64_t t = 0; t < k; ++t) {
                        const T v        = static_cast<T>(0.25f * ((j * 7 + t * 3) % 9 - 4));
                        rhs_f[j * k + t] = static_cast<float>(v);
                        auto * p         = reinterpret_cast<T *>(rhs.data() + rhs_offset + (j / nb) * rhs_row_stride +
                                                                 (t / kb) * nb * kb * sizeof(T));
                        p[(t % kb) * nb + (j % nb)] = v;
                    }
                }

                const int64_t      bias_pitch = nb + 4;
                std::vector<float> bias((nc + 1) * bias_pitch, 0.f);
                for (int64_t j = 0; j < n; ++j) {
                    bias[(1 + j / nb) * bias_pitch + (j % nb)] = 0.5f * static_cast<float>((j % 7) - 3);
                }

                // Tight clip bounds [-1.0, 1.5] with residual in [-2.5, 2.5] verify Clip-before-Add semantics.
                const float                  clip_lo = -1.0f;
                const float                  clip_hi = 1.5f;
                spe_epilogue_params_t<float> ep{};
                ep.parameters.AddBias.bias           = with_bias ? bias.data() : nullptr;
                ep.parameters.AddBias.bias_stride_0  = bias_pitch * static_cast<int64_t>(sizeof(float));
                ep.parameters.MinMaxClip.f_min_value = clip_lo;
                ep.parameters.MinMaxClip.f_max_value = clip_hi;

                const T              kGuard = static_cast<T>(-7.5f);
                std::vector<uint8_t> residual(res_offset + mc * res_blk_stride + 32, 0);
                std::vector<uint8_t> out_rvv(out_offset + mc * out_blk_stride + 32, 0);
                std::vector<uint8_t> out_scalar(out_offset + mc * out_blk_stride + 32, 0);
                const auto           fill_guard = [&](std::vector<uint8_t> & buf) {
                    for (size_t p = 0; p + sizeof(T) <= buf.size(); p += sizeof(T)) {
                        std::memcpy(buf.data() + p, &kGuard, sizeof(T));
                    }
                };
                fill_guard(residual);
                fill_guard(out_rvv);
                fill_guard(out_scalar);

                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t j = 0; j < n; ++j) {
                        const T v = static_cast<T>(0.5f * ((i * 5 - j * 3) % 11 - 5));
                        auto *  p = reinterpret_cast<T *>(residual.data() + res_offset + (i / mb) * res_blk_stride +
                                                          (i % mb) * res_row_pitch);
                        p[j]      = v;
                    }
                }
                const auto residual_snapshot = residual;
                if (inplace) {
                    out_rvv    = residual;
                    out_scalar = residual;
                }

                const std::array<int64_t, 2> lhs_stride{ lhs_row_stride, mb * kb * static_cast<int64_t>(sizeof(T)) };
                const std::array<int64_t, 2> rhs_stride{ rhs_row_stride, nb * kb * static_cast<int64_t>(sizeof(T)) };
                const std::array<int64_t, 2> res_stride{ res_blk_stride, res_row_pitch };
                const std::array<int64_t, 2> out_stride{ out_blk_stride, out_row_pitch };

                const void *  rvv_res_ptr    = inplace ? static_cast<const void *>(out_rvv.data()) : residual.data();
                const void *  scalar_res_ptr = inplace ? static_cast<const void *>(out_scalar.data()) : residual.data();
                const int64_t eff_res_offset = inplace ? out_offset : res_offset;
                const auto    eff_res_stride = inplace ? out_stride : res_stride;

                scalar_fn(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, scalar_res_ptr,
                          eff_res_offset, eff_res_stride, out_scalar.data(), out_offset, out_stride, m, n, k, 0, nb,
                          &ep);
                rvv_fn(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, rvv_res_ptr,
                       eff_res_offset, eff_res_stride, out_rvv.data(), out_offset, out_stride, m, n, k, 0, nb, &ep);

                if (!inplace) {
                    EXPECT_EQ(residual, residual_snapshot) << "out_rhs was mutated";
                }
                constexpr float tol = std::is_same_v<T, _spe_fp16_> ? 1e-2f : 1e-4f;
                for (size_t p = 0; p + sizeof(T) <= out_rvv.size(); p += sizeof(T)) {
                    T a{}, b{};
                    std::memcpy(&a, out_rvv.data() + p, sizeof(T));
                    std::memcpy(&b, out_scalar.data() + p, sizeof(T));
                    EXPECT_NEAR(static_cast<float>(a), static_cast<float>(b), tol)
                        << "m=" << m << " n=" << n << " k=" << k << " byte=" << p << " inplace=" << inplace
                        << " bias=" << with_bias;
                }
                // Direct reference check for Clip-before-Add semantics.
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t j = 0; j < n; ++j) {
                        float dot = 0.f;
                        for (int64_t t = 0; t < k; ++t) {
                            dot += lhs_f[i * k + t] * rhs_f[j * k + t];
                        }
                        if (with_bias) {
                            dot += static_cast<float>(bias[(1 + j / nb) * bias_pitch + (j % nb)]);
                        }
                        T res_val{};
                        std::memcpy(&res_val,
                                    residual_snapshot.data() + res_offset + (i / mb) * res_blk_stride +
                                        (i % mb) * res_row_pitch + j * sizeof(T),
                                    sizeof(T));
                        float expected = 0.f;
                        if constexpr (std::is_same_v<T, _spe_fp16_>) {
                            const _spe_fp16_ clipped = static_cast<_spe_fp16_>(
                                std::clamp(static_cast<float>(static_cast<_spe_fp16_>(dot)), clip_lo, clip_hi));
                            expected = static_cast<float>(
                                static_cast<_spe_fp16_>(static_cast<float>(clipped) + static_cast<float>(res_val)));
                        } else {
                            expected = std::clamp(dot, clip_lo, clip_hi) + static_cast<float>(res_val);
                        }
                        T got{};
                        std::memcpy(&got,
                                    out_rvv.data() + out_offset + (i / mb) * out_blk_stride + (i % mb) * out_row_pitch +
                                        j * sizeof(T),
                                    sizeof(T));
                        EXPECT_NEAR(static_cast<float>(got), expected, tol)
                            << "direct ref mismatch i=" << i << " j=" << j;
                    }
                }
            }
        }
    }
}

TEST(RvvMmt4dAddV2, Fp32M8N32K8Vlen1024) {
    VerifyRvvMmt4dAdd<float, 8, 32, 8, 128>();
}

TEST(RvvMmt4dAddV2, Fp32M8N16K8Vlen256) {
    VerifyRvvMmt4dAdd<float, 8, 16, 8, 32>();
}

TEST(RvvMmt4dAddV2, Fp16M8N16K8Vlen256) {
    VerifyRvvMmt4dAdd<_spe_fp16_, 8, 16, 8, 32>();
}

}  // namespace
}  // namespace mlir::speir::spekernel::test
