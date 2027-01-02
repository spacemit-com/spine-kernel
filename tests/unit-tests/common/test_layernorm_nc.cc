// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

template <typename T, typename Check> void WithKernels(Check check) {
    check(mlir::speir::spekernel::scalar::spe_layernorm_nc<T>);
#if defined(SPINE_KERNEL_TEST_RVV)
    check(mlir::speir::spekernel::rvv::spe_layernorm_nc<T>);
#endif
}

// Small binary fractions make the independent double reference insensitive to
// reduction ordering; failures identify indexing, tails, or affine errors.
template <typename T>
void CheckLayout(int64_t n, int64_t c, int64_t xs, int64_t ys, bool beta, bool alias, bool channels_first = false) {
    if (channels_first) {
        xs = n + 3;
        ys = n + 5;
    }
    const int64_t xr = channels_first ? 1 : c * xs + 3;
    const int64_t yr = alias ? xr : (channels_first ? 1 : c * ys + 7);
    const int64_t xo = 2, yo = alias ? xo : 4;
    if (alias) {
        ys = xs;
    }
    std::vector<T> x(xo + (n - 1) * xr + (c - 1) * xs + 4, T(77)), g(c + 5, T(77)), b(c + 7, T(77));
    for (int64_t j = 0; j < c; ++j) {
        g[1 + j] = T(0.5f + (j % 5) * 0.125f);
        b[3 + j] = T((j % 7 - 3) * 0.25f);
        for (int64_t i = 0; i < n; ++i) {
            x[xo + i * xr + j * xs] = T(((j * 7 + i * 3) % 29 - 14) * 0.125f);
        }
    }
    WithKernels<T>([&](auto kernel) {
        auto           input = x;
        std::vector<T> output(yo + (n - 1) * yr + (c - 1) * ys + 4, T(77));
        auto &         actual   = alias ? input : output;
        auto           expected = actual;
        for (int64_t i = 0; i < n; ++i) {
            double mean = 0, sq = 0;
            for (int64_t j = 0; j < c; ++j) {
                const double v = float(x[xo + i * xr + j * xs]);
                mean += v;
                sq += v * v;
            }
            mean /= c;
            const double inv = 1.0 / std::sqrt(sq / c - mean * mean + 1e-5f);
            for (int64_t j = 0; j < c; ++j) {
                expected[yo + i * yr + j * ys] =
                    T((float(x[xo + i * xr + j * xs]) - mean) * inv * float(g[1 + j]) + (beta ? float(b[3 + j]) : 0));
            }
        }
        kernel(input.data(), xo * sizeof(T), xr * sizeof(T), xs * sizeof(T), g.data(), sizeof(T),
               beta ? b.data() : nullptr, 3 * sizeof(T), actual.data(), yo * sizeof(T), yr * sizeof(T), ys * sizeof(T),
               n, c, 1e-5f, nullptr);
        for (size_t i = 0; i < actual.size(); ++i) {
            if (expected[i] == T(77)) {
                EXPECT_EQ(actual[i], expected[i]) << "guard " << i;
            } else {
                EXPECT_NEAR(float(actual[i]), float(expected[i]), (std::is_same_v<T, float> ? 3e-5f : 0.002f)) << i;
            }
        }
        if (!alias) {
            EXPECT_EQ(input, x);
        }
    });
}

template <typename T> void LayoutCases() {
    for (int64_t n : { 1, 2, 3 }) {
        for (int64_t c : { 1, 2, 31, 32, 33, 127, 129, 1025 }) {
            CheckLayout<T>(n, c, 1, 1, true, false);
            CheckLayout<T>(n, c, 1, 3, false, false);
            CheckLayout<T>(n, c, 2, 1, true, false);
            CheckLayout<T>(n, c, 2, 3, false, false);
            CheckLayout<T>(n, c, 1, 1, true, false, true);
        }
    }
}

TEST(SpeLayerNormNcTest, F32RowPairsTailsAndIndependentByteStrides) {
    LayoutCases<float>();
}

TEST(SpeLayerNormNcTest, F16RowPairsTailsAndIndependentByteStrides) {
    LayoutCases<_spe_fp16_>();
}

TEST(SpeLayerNormNcTest, ExactInputOutputAlias) {
    CheckLayout<float>(3, 129, 1, 1, true, true);
    CheckLayout<_spe_fp16_>(3, 129, 2, 2, false, true);
}

TEST(SpeLayerNormNcTest, F32UsesUpstreamMomentVariance) {
    // E[x^2] rounds to 4096^2 in FP32: upstream moment variance is zero,
    // whereas a centered reduction yields one. Lock in the requested migration.
    WithKernels<float>([](auto kernel) {
        std::vector<float> x{ 4095, 4097, 4095, 4097, 4095, 4097 }, g{ 1, 1 }, y(6);
        kernel(x.data(), 0, 8, 4, g.data(), 0, nullptr, 0, y.data(), 0, 8, 4, 3, 2, 0.25f, nullptr);
        for (int i = 0; i < 6; ++i) {
            EXPECT_FLOAT_EQ(y[i], i % 2 ? 2.0f : -2.0f);
        }
    });
}

TEST(SpeLayerNormNcTest, MomentSubtractionUsesDoublePrecision) {
    // FP32 E[x^2] equals the rounded mean^2, but double subtraction retains
    // the negative 2^-26 residue. Epsilon keeps the inverse square root finite.
    WithKernels<float>([](auto kernel) {
        std::vector<float> x{ 1, 1.000244140625f, 1, 1.000244140625f, 1, 1.000244140625f }, g{ 1, 1 }, y(6);
        const float        epsilon = 0x1p-20f;
        const float        inverse = static_cast<float>(1.0 / std::sqrt(double(epsilon) - 0x1p-26));
        kernel(x.data(), 0, 8, 4, g.data(), 0, nullptr, 0, y.data(), 0, 8, 4, 3, 2, epsilon, nullptr);
        for (int i = 0; i < 6; ++i) {
            EXPECT_FLOAT_EQ(y[i], (i % 2 ? 0x1p-13f : -0x1p-13f) * inverse);
        }
    });
}

TEST(SpeLayerNormNcTest, SingleChannelZeroEpsilonMatchesUpstream) {
    WithKernels<float>([](auto kernel) {
        float x = 1.1f, g = 1, y = 0;
        kernel(&x, 0, 4, 4, &g, 0, nullptr, 0, &y, 0, 4, 4, 1, 1, 0, nullptr);
        EXPECT_TRUE(std::isnan(y));
    });
}

TEST(SpeLayerNormNcTest, LowVarianceConstantRowFallsBackToOrderedMoments) {
    struct LowVarianceCase {
        int64_t c;
        float   value;
        bool    exact_zero;
    };

    // Balanced FP32 tree reduction yields negative variance for these constant rows
    // with epsilon=1e-5f, whereas ordered reduction produces a positive variance and
    // finite near-zero (or exact zero) outputs across scalar and RVV VLENs.
    const LowVarianceCase cases[] = {
        { 8,   16.6f,  true  },
        { 16,  16.11f, true  },
        { 32,  19.56f, true  },
        { 64,  16.11f, false },
        { 128, 16.11f, false },
        { 256, 17.96f, false },
    };
    for (const auto & tc : cases) {
        for (int64_t n : { 1, 5 }) {
            WithKernels<float>([&](auto kernel) {
                std::vector<float> x(n * tc.c, tc.value), g(tc.c, 1.0f), y(n * tc.c, 77.0f);
                const int64_t      row_stride = tc.c * static_cast<int64_t>(sizeof(float));
                kernel(x.data(), 0, row_stride, sizeof(float), g.data(), 0, nullptr, 0, y.data(), 0, row_stride,
                       sizeof(float), n, tc.c, 1e-5f, nullptr);
                for (int64_t i = 0; i < n * tc.c; ++i) {
                    EXPECT_TRUE(std::isfinite(y[i])) << "c=" << tc.c << " n=" << n << " i=" << i;
                    if (tc.exact_zero) {
                        EXPECT_FLOAT_EQ(y[i], 0.0f) << "c=" << tc.c << " n=" << n << " i=" << i;
                    } else {
                        EXPECT_NEAR(y[i], 0.0f, 2e-3f) << "c=" << tc.c << " n=" << n << " i=" << i;
                    }
                }
            });
        }
    }
}

TEST(SpeLayerNormNcTest, LowVarianceAlternatingRowFallsBackOnNegativeRawVariance) {
    // Balanced FP32 tree reduction produces raw_var = -9.9957e-6; adding epsilon=1e-5f
    // yields a tiny positive var (4.33e-9) that amplifies outputs to +/-45.58 unless
    // the fallback checks the unregularized moment difference before epsilon.
    const int64_t c          = 8;
    const int64_t row_stride = c * static_cast<int64_t>(sizeof(float));
    for (int64_t n : { 1, 5 }) {
        std::vector<float> x(n * c), g(c, 1.0f), expected(n * c, 77.0f);
        for (int64_t i = 0; i < n * c; ++i) {
            x[i] = (i % 2) ? 31.15f : 31.144f;
        }
        mlir::speir::spekernel::scalar::spe_layernorm_nc<float>(x.data(), 0, row_stride, sizeof(float), g.data(), 0,
                                                                nullptr, 0, expected.data(), 0, row_stride,
                                                                sizeof(float), n, c, 1e-5f, nullptr);
        for (int64_t i = 0; i < n * c; ++i) {
            EXPECT_NEAR(expected[i], (i % 2) ? 0.39493462f : -0.39443281f, 1e-5f);
        }
        WithKernels<float>([&](auto kernel) {
            std::vector<float> y(n * c, 77.0f);
            kernel(x.data(), 0, row_stride, sizeof(float), g.data(), 0, nullptr, 0, y.data(), 0, row_stride,
                   sizeof(float), n, c, 1e-5f, nullptr);
            for (int64_t i = 0; i < n * c; ++i) {
                EXPECT_FLOAT_EQ(y[i], expected[i]) << "n=" << n << " i=" << i;
            }
        });
    }
}

TEST(SpeLayerNormNcTest, CancellationDominatedPositiveRawVarianceFallsBackToOrderedMoments) {
    // Balanced FP32 tree reduction produces a strictly positive but cancellation-dominated
    // raw_var (~0.008245 vs square_mean ~2.31e6), amplifying outputs to +/-5.503 unless the
    // fallback rejects variances within the second-moment cancellation bound.
    const int64_t c          = 8;
    const int64_t row_stride = c * static_cast<int64_t>(sizeof(float));
    for (int64_t n : { 1, 5 }) {
        std::vector<float> x(n * c), g(c, 1.0f), expected(n * c, 77.0f);
        for (int64_t i = 0; i < n * c; ++i) {
            x[i] = (i % 2) ? 1521.63f : 1520.63f;
        }
        mlir::speir::spekernel::scalar::spe_layernorm_nc<float>(x.data(), 0, row_stride, sizeof(float), g.data(), 0,
                                                                nullptr, 0, expected.data(), 0, row_stride,
                                                                sizeof(float), n, c, 1e-5f, nullptr);
        for (int64_t i = 0; i < n * c; ++i) {
            EXPECT_NEAR(expected[i], (i % 2) ? 0.9838875f : -0.9838875f, 1e-5f);
        }
        WithKernels<float>([&](auto kernel) {
            std::vector<float> y(n * c, 77.0f);
            kernel(x.data(), 0, row_stride, sizeof(float), g.data(), 0, nullptr, 0, y.data(), 0, row_stride,
                   sizeof(float), n, c, 1e-5f, nullptr);
            for (int64_t i = 0; i < n * c; ++i) {
                EXPECT_FLOAT_EQ(y[i], expected[i]) << "n=" << n << " i=" << i;
            }
        });
    }
}
}  // namespace
