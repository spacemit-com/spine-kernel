// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>
#include <vector>
#if defined(SPINE_KERNEL_TEST_RVV)
#    include <riscv_vector.h>
#endif

namespace {
using namespace mlir::speir::spekernel;
namespace sk = mlir::speir::spekernel;

template <typename T> void Same(T expected, T actual) {
    if constexpr (std::is_integral_v<T>) {
        EXPECT_EQ(expected, actual);
    } else {
        if (std::isnan(static_cast<double>(expected))) {
            EXPECT_TRUE(std::isnan(static_cast<double>(actual)));
        } else {
            EXPECT_EQ(static_cast<double>(expected), static_cast<double>(actual));
        }
    }
}

// Quantized bridges must see the same IEEE domain boundaries as floating
// execution: a zero input is an infinity, not the legacy estimate's NaN.
template <typename T, bool RVV> void RsqrtDomainBoundaries() {
    const float      infinity = std::numeric_limits<float>::infinity();
    std::array<T, 8> input{ T(0.0f),      T(-0.0f), T(infinity),
                            T(-infinity), T(-1),    T(std::numeric_limits<float>::quiet_NaN()),
                            T(.25f),      T(4) };
    std::array<T, 8> output;
    output.fill(T(0));
    auto kernel = &sk::scalar::spe_unary_2d<T, T, spe_unary_op::RSqrt>;
#if defined(SPINE_KERNEL_TEST_RVV)
    if constexpr (RVV) {
        kernel = &sk::rvv::spe_unary_2d<T, T, spe_unary_op::RSqrt>;
    }
#endif
    kernel(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(), nullptr);
    for (size_t i = 0; i < input.size(); ++i) {
        const T expected = T(1.0 / std::sqrt(double(input[i])));
        Same(expected, output[i]);
        if (!std::isnan(double(expected))) {
            EXPECT_EQ(std::signbit(double(expected)), std::signbit(double(output[i])));
        }
    }
}

template <typename T, bool RVV> void GeluErfDefaultConfig() {
    auto kernel = &sk::scalar::spe_unary_2d<T, T, spe_unary_op::GeluErf>;
#if defined(SPINE_KERNEL_TEST_RVV)
    if constexpr (RVV) {
        kernel = &sk::rvv::spe_unary_2d<T, T, spe_unary_op::GeluErf>;
    }
#endif
    std::array<T, 4> input{ T(-2), T(-1), T(1), T(2) }, output;
    spe_unary_config config{};
    for (int mode : { 0, 1 }) {
        config.precision_mode = mode;
        // Previously compiled EPCs can request mode 1 explicitly.
        kernel(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(),
               mode ? &config : nullptr);
        for (size_t i = 0; i < input.size(); ++i) {
            const double x   = input[i];
            const double ref = mode ? x / (1 + std::exp(-1.702 * x)) : 0.5 * x * std::erfc(-x / std::sqrt(2.0));
            EXPECT_NEAR(ref, double(output[i]), sizeof(T) == 2 ? 1e-3 : 1e-6) << "mode = " << mode << ", x = " << x;
        }
    }
}

TEST(Pointwise2DScalar, GeluErfDefaultConfig) {
    GeluErfDefaultConfig<float, false>();
    GeluErfDefaultConfig<_spe_fp16_, false>();
}
#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, GeluErfDefaultConfig) {
    GeluErfDefaultConfig<float, true>();
    GeluErfDefaultConfig<_spe_fp16_, true>();
}
#endif

TEST(Pointwise2DScalar, RsqrtPreservesIeeeDomainBoundaries) {
    RsqrtDomainBoundaries<float, false>();
    RsqrtDomainBoundaries<_spe_fp16_, false>();
}
#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, RsqrtPreservesIeeeDomainBoundaries) {
    RsqrtDomainBoundaries<float, true>();
    RsqrtDomainBoundaries<_spe_fp16_, true>();
}

template <typename T> void CheckErfInPlace() {
    constexpr int64_t rows = 2, cols = 259, pitch = cols + 3;
    std::vector<T>    data(1 + rows * pitch, T(17));
    for (int64_t i = 0; i < rows * cols; ++i) {
        data[1 + i / cols * pitch + i % cols] = T(-4.5f + 9.f * i / (rows * cols - 1));
    }
    const float probes[] = { 0.f,
                             -0.f,
                             INFINITY,
                             -INFINITY,
                             NAN,
                             0x1p-149f,
                             -0x1p-24f,
                             std::nextafter(1.f, 0.f),
                             1.f,
                             std::nextafter(1.f, 2.f),
                             std::nextafter(4.f, 0.f),
                             4.f,
                             std::nextafter(4.f, 5.f) };
    std::copy(std::begin(probes), std::end(probes), data.begin() + 1);
    const auto input = data;
    sk::rvv::spe_unary_2d<T, T, spe_unary_op::Erf>(data.data(), sizeof(T), pitch * sizeof(T), data.data(), sizeof(T),
                                                   pitch * sizeof(T), rows, cols, nullptr);
    for (size_t i = 0; i < data.size(); ++i) {
        if (i == 0 || (i - 1) % pitch >= cols) {
            Same(input[i], data[i]);
            continue;
        }
        const float x = input[i], actual = data[i];
        if constexpr (std::is_same_v<T, float>) {
            const float ref = static_cast<float>(std::erf(double(x)));
            if (std::isnan(x)) {
                EXPECT_TRUE(std::isnan(actual));
            } else {
                EXPECT_GE(actual, std::nextafter(ref, -INFINITY)) << x;
                EXPECT_LE(actual, std::nextafter(ref, INFINITY)) << x;
            }
        } else {
            Same(T(std::erf(x)), data[i]);
        }
        if (x == 0) {
            EXPECT_EQ(actual, 0.f);
            EXPECT_EQ(std::signbit(actual), std::signbit(x));
        }
    }
}

TEST(Pointwise2DRvv, ErfInPlaceAtRangeBoundaries) {
    CheckErfInPlace<float>();
    CheckErfInPlace<_spe_fp16_>();
}

TEST(Pointwise2DRvv, PowHalfPreservesAliasedOperandsForExceptionalLanes) {
    using T                = _spe_fp16_;
    // Repeat across multiple VL chunks and a tail. Adjacent values around 1
    // stress range reduction; -25 and -24 straddle the half underflow boundary.
    const float pairs[][2] = {
        { -0.f,           3         },
        { 0,              -2        },
        { -0.f,           -3        },
        { -0.f,           1.5f      },
        { -0.f,           -1.5f     },
        { 1.5625f,        2.5f      },
        { 0,              0         },
        { -2,             -3        },
        { -2,             4         },
        { -2,             1.5f      },
        { -1,             65504     },
        { -1,             2047      },
        { -1,             INFINITY  },
        { 1,              NAN       },
        { NAN,            0         },
        { NAN,            1         },
        { -INFINITY,      -3        },
        { -INFINITY,      3         },
        { 0.5f,           -INFINITY },
        { 2,              -25       },
        { 2,              -24       },
        { 2,              16        },
        { 0x1p-24f,       0.5f      },
        { 1.0009765625f,  10000     },
        { 0.99951171875f, 30000     },
        { -0.5f,          25        },
        { 1.25f,          -1.5f     }
    };
    constexpr int64_t count = 259;
    for (int alias : { 0, 1 }) {
        std::vector<T> lhs(count + 2, T(17)), rhs(lhs), expected(lhs);
        for (int64_t i = 0; i < count; ++i) {
            const auto & pair = pairs[i % std::size(pairs)];
            lhs[i + 1]        = T(pair[0]);
            rhs[i + 1]        = T(pair[1]);
            expected[i + 1]   = T(std::pow(float(lhs[i + 1]), float(rhs[i + 1])));
        }
        auto & out = alias ? rhs : lhs;
        sk::rvv::spe_binary_2d<T, T, T, spe_binary_op::POW>(lhs.data(), sizeof(T), count * sizeof(T), rhs.data(),
                                                            sizeof(T), count * sizeof(T), out.data(), sizeof(T),
                                                            count * sizeof(T), 1, count, 1, count);
        for (size_t i = 0; i < out.size(); ++i) {
            Same(expected[i], out[i]);
            if (expected[i] == 0) {
                EXPECT_EQ(std::signbit(float(expected[i])), std::signbit(float(out[i])));
            }
        }
    }
}

TEST(Pointwise2DRvv, PowHalfScalarSquareInPlace) {
    using T                       = _spe_fp16_;
    T                    exponent = 2;
    T                    values[] = { T(-0.f), T(0.f), T(-1.125f), T(0x1p-12f), T(65504.f), T(-INFINITY), T(NAN) };
    constexpr int64_t    n        = std::size(values);
    const std::vector<T> input(values, values + n);
    sk::rvv::spe_binary_2d<T, T, T, spe_binary_op::POW>(values, 0, sizeof(values), &exponent, 0, sizeof(T), values, 0,
                                                        sizeof(values), 1, n, 1, 1);
    for (int64_t i = 0; i < n; ++i) {
        Same(T(std::pow(float(input[i]), 2.f)), values[i]);
    }
    EXPECT_FALSE(std::signbit(float(values[0])));
}

template <typename T> void GeluErfInPlace() {
    // Nonzero byte offset, row padding, a partial vector and exact aliasing.
    constexpr int64_t rows = 3, cols = 257, pitch = cols + 5;
    const float       infinity = std::numeric_limits<float>::infinity();
    const float       limit    = sizeof(T) == 2 ? 65504.f : std::numeric_limits<float>::max();
    const float       probes[] = { 0.f,     -0.f,   -1.f,  -5.f,     -6.f,      -10.f,
                                   -13.25f, -limit, limit, infinity, -infinity, std::numeric_limits<float>::quiet_NaN() };
    std::vector<T>    data(rows * pitch + 1, T(17));
    for (int64_t i = 0; i < rows * cols; ++i) {
        data[1 + i / cols * pitch + i % cols] = T(-7.f + i * (14.f / (rows * cols - 1)));
    }
    std::copy(std::begin(probes), std::end(probes), data.begin() + 1);
    const auto       input = data;
    spe_unary_config config{};
    config.precision_mode = 0;
    sk::rvv::spe_unary_2d<T, T, spe_unary_op::GeluErf>(data.data(), sizeof(T), pitch * sizeof(T), data.data(),
                                                       sizeof(T), pitch * sizeof(T), rows, cols, &config);

    for (size_t i = 0; i < data.size(); ++i) {
        if (i == 0 || (i - 1) % pitch >= cols) {
            Same(input[i], data[i]);
            continue;
        }
        const double x = input[i], actual = data[i];
        const double ref = x * 0.5 * std::erfc(-x / std::sqrt(2.0));
        if (!std::isfinite(ref) || x == 0) {
            Same(T(ref), data[i]);
            if (x == 0) {
                EXPECT_EQ(std::signbit(x), std::signbit(actual));
            }
        } else {
            const double tolerance = sizeof(T) == 2 ? 5e-4 * std::abs(ref) + 3e-8 : 8e-6 * std::abs(ref) + 1e-37;
            EXPECT_NEAR(ref, actual, tolerance) << "x = " << x;
        }
    }
}

TEST(Pointwise2DRvv, GeluErfPreservesNegativeTailsInPlace) {
    GeluErfInPlace<float>();
    GeluErfInPlace<_spe_fp16_>();
}
#endif

// Large finite inputs must not overflow inside exp, and negative tails must
// survive cancellation before the final output dtype conversion.
template <typename T> void SoftplusFiniteExtremes() {
    std::array<T, 12> input{ T(-1000),
                             T(-100),
                             T(-20),
                             T(-10),
                             T(0),
                             T(10),
                             T(20),
                             T(100),
                             T(1000),
                             T(std::numeric_limits<float>::infinity()),
                             T(-std::numeric_limits<float>::infinity()),
                             T(std::numeric_limits<float>::quiet_NaN()) };
    std::array<T, 12> actual;
    actual.fill(T(0));
    spe_unary_config config{};
    sk::scalar::spe_unary_2d<T, T, spe_unary_op::Softplus>(input.data(), 0, input.size() * sizeof(T), actual.data(), 0,
                                                           input.size() * sizeof(T), 1, input.size(), &config);
    for (size_t i = 0; i < 9; ++i) {
        // long double exp has range beyond the finite regression inputs.
        const T expected = static_cast<T>(
            static_cast<double>(std::log1p(std::exp(static_cast<long double>(static_cast<double>(input[i]))))));
        EXPECT_TRUE(std::isfinite(static_cast<double>(actual[i])));
        Same(expected, actual[i]);
    }
    EXPECT_EQ(static_cast<double>(actual[9]), std::numeric_limits<double>::infinity());
    EXPECT_EQ(static_cast<double>(actual[10]), 0.0);
    EXPECT_FALSE(std::signbit(static_cast<double>(actual[10])));
    EXPECT_TRUE(std::isnan(static_cast<double>(actual[11])));
}

TEST(Pointwise2DScalar, SoftplusFiniteExtremesF32) {
    SoftplusFiniteExtremes<float>();
}

TEST(Pointwise2DScalar, SoftplusFiniteExtremesF16) {
    SoftplusFiniteExtremes<_spe_fp16_>();
}

TEST(Pointwise2DScalar, QuantizedClipRoundsBeforeOddZeroPoint) {
    std::array<int8_t, 7> input{ -128, -3, -2, -1, 0, 1, 127 };
    std::array<int8_t, 7> actual{};
    spe_unary_config      config{};
    config.parameters.Clip.minimum = -.5f;
    config.parameters.Clip.maximum = 1.5f;
    sk::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>(input.data(), 0, 7, actual.data(), 0, 7, 1, 7,
                                                                          &config, .5f, -2, 1.0f, 3);
    EXPECT_EQ(actual, (std::array<int8_t, 7>{ 3, 3, 3, 3, 4, 5, 5 }));
}

TEST(Pointwise2DGeometry, EmptyViewsDoNotTouchNullStorage) {
    sk::scalar::spe_unary_2d<float, float, spe_unary_op::Relu>(nullptr, 0, 4, nullptr, 0, 4, 0, 11, nullptr);
    sk::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(nullptr, 0, 1, nullptr, 0, 1, 3, 0,
                                                                             nullptr, 1, 0, 1, 0);
    sk::scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>(nullptr, 0, 4, nullptr, 0, 4, nullptr, 0, 4, 0,
                                                                       11, 1, 11);
    sk::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>(
        nullptr, 0, 1, nullptr, 0, 1, nullptr, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0);
    sk::scalar::spe_cast_2d<float, _spe_fp16_>(nullptr, 0, 4, nullptr, 0, 2, 0, 11);
    sk::scalar::spe_quantize_2d<float, int8_t>(nullptr, 0, 4, nullptr, 0, 1, 0, 11, 1, 0);
    sk::scalar::spe_dequantize_2d<int8_t, float>(nullptr, 0, 1, nullptr, 0, 4, 3, 0, 1, 0);
    sk::scalar::spe_requantize_2d<int8_t, int8_t>(nullptr, 0, 1, nullptr, 0, 1, 0, 11, 1, 0, 1, 0);
}

TEST(Pointwise2DGeometry, AssignmentDoesNotConsumeOldOutputAndExactAliasWorks) {
    std::array<float, 12> lhs{ 1, 2, 3, 90, 90, 90, 4, 5, 6, 90, 90, 90 },
        rhs{ 7, 8, 9, 90, 90, 90, 10, 11, 12, 90, 90, 90 }, out;
    out.fill(std::numeric_limits<float>::quiet_NaN());
    sk::scalar::spe_binary_2d<float, float, float, spe_binary_op::ADD>(lhs.data(), 0, 24, rhs.data(), 0, 24, out.data(),
                                                                       0, 24, 2, 3, 2, 3);
    EXPECT_EQ(out[0], 8);
    EXPECT_EQ(out[8], 18);
    EXPECT_TRUE(std::isnan(out[3]));
    sk::scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>(lhs.data(), 0, 24, rhs.data(), 0, 24,
                                                                           out.data(), 0, 24, 2, 3, 2, 3);
    EXPECT_EQ(out[0], 15);
    EXPECT_EQ(out[8], 90);
    sk::scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>(lhs.data(), 0, 24, rhs.data(), 0, 24, lhs.data(),
                                                                       0, 24, 2, 3, 2, 3);
    EXPECT_EQ(lhs[0], -6);
    EXPECT_EQ(lhs[8], -6);
    EXPECT_EQ(lhs[3], 90);
}

template <bool RVV> void QuantizeI32SaturatesAfterZeroPoint() {
    // Normalized values can exceed i32 yet become representable after zp.
    std::array<float, 6> input{ 0.5f, -0.5f, 3e9f, -3e9f, 1e30f, -1e30f };
    for (const int32_t zp : { 1000000001, -1000000001 }) {
        std::array<int32_t, 6> output;
        auto                   candidate = &sk::scalar::spe_quantize_2d<float, int32_t>;
#if defined(SPINE_KERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &sk::rvv::spe_quantize_2d<float, int32_t>;
        }
#endif
        candidate(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(), 1.f, zp);
        for (size_t i = 0; i < input.size(); ++i) {
            const double expected =
                std::clamp(std::nearbyint(double(input[i])) + zp, double(INT32_MIN), double(INT32_MAX));
            EXPECT_EQ(output[i], static_cast<int32_t>(expected));
        }
    }
}

TEST(Pointwise2DScalar, QuantizeI32SaturatesAfterZeroPoint) {
    QuantizeI32SaturatesAfterZeroPoint<false>();
}
#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, QuantizeI32SaturatesAfterZeroPoint) {
    QuantizeI32SaturatesAfterZeroPoint<true>();
}
#endif

template <bool RVV> void RequantizeExactInPlace() {
    for (auto encoding : std::array<std::array<float, 2>, 3>{
             { { 0.125f, 0.25f }, { 1.0f, 0.125f }, { 65536.0f, 1.0f } }
    }) {
        constexpr int64_t   rows = 5, cols = 517, pitch = cols + 9;
        std::vector<int8_t> actual(rows * pitch + 13, 29), expected;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                actual[3 + r * pitch + c] = static_cast<int8_t>(c % 255 - 127);
            }
        }
        expected       = actual;
        auto candidate = &sk::scalar::spe_requantize_2d<int8_t, int8_t>;
#if defined(SPINE_KERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &sk::rvv::spe_requantize_2d<int8_t, int8_t>;
        }
#endif
        candidate(actual.data(), 3, pitch, actual.data(), 3, pitch, rows, cols, encoding[0], 3, encoding[1], 5);
        const float ratio = encoding[0] / encoding[1];
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const size_t idx   = 3 + r * pitch + c;
                // These power-of-two scales are exact for both scalar and RVV.
                const float  value = (static_cast<float>(expected[idx]) - 3.0f) * ratio + 5.0f;
                expected[idx]      = static_cast<int8_t>(std::nearbyintf(std::clamp(value, -128.0f, 127.0f)));
            }
        }
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DScalar, RequantizeAliasSaturatesLargeRatios) {
    RequantizeExactInPlace<false>();
}
#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, RequantizeAliasSaturatesLargeRatios) {
    RequantizeExactInPlace<true>();
}

TEST(Pointwise2DRvv, SignedRequantizeIsIndependentOfRowGrouping) {
    // With these scales, -112 maps to -97.48042 in FP32 but rounds to -97.5 after the FP16 FMA.
    constexpr float   in_scale = 0.050138872f, out_scale = 0.03798511f;
    constexpr int64_t cols = 517, in_pitch = cols + 7, out_pitch = cols + 11;
    for (int64_t rows : { 1, 3, 4, 5, 8 }) {
        SCOPED_TRACE(rows);
        std::vector<int8_t> input(3 + rows * in_pitch, 42);
        std::vector<int8_t> grouped(5 + rows * out_pitch, 27), single = grouped, expected = grouped;
        const float         ratio = static_cast<_Float16>(in_scale / out_scale);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                input[3 + r * in_pitch + c] = static_cast<int8_t>(c % 256 - 128);
            }
        }
        auto requantize = [&](int64_t row, int64_t count, std::vector<int8_t> & output) {
            sk::rvv::spe_requantize_2d<int8_t, int8_t>(input.data(), 3 + row * in_pitch, in_pitch, output.data(),
                                                       5 + row * out_pitch, out_pitch, count, cols, in_scale, -123,
                                                       out_scale, -112);
        };
        requantize(0, rows, grouped);
        for (int64_t r = 0; r < rows; ++r) {
            requantize(r, 1, single);
            for (int64_t c = 0; c < cols; ++c) {
                const float centered = input[3 + r * in_pitch + c] + 123;
                const float scaled   = static_cast<_Float16>(std::fma(centered, ratio, -112.f));
                expected[5 + r * out_pitch + c] =
                    static_cast<int8_t>(std::nearbyintf(std::clamp(scaled, -128.f, 127.f)));
            }
            EXPECT_EQ(grouped[5 + r * out_pitch + 16], -98);
        }
        EXPECT_EQ(grouped, single);
        EXPECT_EQ(grouped, expected);
    }
}

TEST(Pointwise2DRvv, SignedRequantizePreservesZeroAndSaturation) {
    std::array<int8_t, 3> input{ 125, 126, 127 }, output{};
    for (float scale : { 256.f, 300.125f, 65536.f, std::numeric_limits<float>::max() }) {
        for (int zero : { -128, 1, 127 }) {
            sk::rvv::spe_requantize_2d<int8_t, int8_t>(input.data(), 0, 3, output.data(), 0, 3, 1, 3, scale, 126, 1.f,
                                                       zero);
            EXPECT_EQ(output, (std::array<int8_t, 3>{ -128, static_cast<int8_t>(zero), 127 }));
        }
    }
}
#endif

// A finite tiny output scale can saturate the f32->i32 conversion. Adding
// a positive zero point must not wrap that value negative before I8 clipping.
template <bool RVV> void UnarySaturatedConversionKeepsZeroPoint() {
    for (const int64_t cols : { 257, 517 }) {
        constexpr int64_t   rows  = 2;
        const int64_t       pitch = cols + 7;
        std::vector<int8_t> input(rows * pitch, 0), output(rows * pitch + 1, 29);
        spe_unary_config    config{};
        config.op             = spe_unary_op::Sigmoid;
        config.precision_mode = 1;
        auto candidate        = &sk::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>;
#if defined(SPINE_KERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &sk::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>;
        }
#endif
        candidate(input.data(), 0, pitch, output.data(), 0, pitch, rows, cols, &config, 1e-20f, 0, 1e-20f, 17);
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < pitch; ++col) {
                ASSERT_EQ(output[row * pitch + col], col < cols ? 127 : 29) << cols << ":" << row << ":" << col;
            }
        }
        EXPECT_EQ(output.back(), 29);
    }
}

TEST(Pointwise2DScalar, UnarySaturatedConversionKeepsZeroPoint) {
    UnarySaturatedConversionKeepsZeroPoint<false>();
}
#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, UnarySaturatedConversionKeepsZeroPoint) {
    UnarySaturatedConversionKeepsZeroPoint<true>();
}
#endif

// Fusion must preserve DQ -> F32 Sigmoid -> Q even at output-code
// boundaries; a one-code unary tolerance can accumulate through SE gates.
TEST(Pointwise2DScalar, SignedSigmoidRoundsBeforeOddZeroPoint) {
    std::array<int8_t, 256> input{}, fused{}, expected{};
    std::array<float, 256>  decoded{}, sigmoid{};
    for (int i = 0; i < 256; ++i) {
        input[i]   = static_cast<int8_t>(i - 128);
        decoded[i] = (input[i] - 3) * .125f;
    }
    sk::scalar::spe_unary_2d<float, float, spe_unary_op::Sigmoid>(decoded.data(), 0, sizeof(decoded), sigmoid.data(), 0,
                                                                  sizeof(sigmoid), 1, 256, nullptr);
    for (int zero : { -3, 1 }) {
        sk::scalar::spe_quantize_2d<float, int8_t>(sigmoid.data(), 0, sizeof(sigmoid), expected.data(), 0, 256, 1, 256,
                                                   1.f, zero);
        sk::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(
            input.data(), 0, 256, fused.data(), 0, 256, 1, 256, nullptr, .125f, 3, 1.f, zero);
        EXPECT_EQ(fused[131], zero);  // Sigmoid(0) = 0.5 rounds to even zero.
        EXPECT_EQ(fused, expected);
    }
}

#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, SignedSigmoidPreservesExplicitQdqRounding) {
    spe_unary_config config{};
    config.op = spe_unary_op::Sigmoid;
    for (int mode : { 0, 1 }) {
        config.precision_mode = mode;
        for (int64_t cols : { 257, 517 }) {
            constexpr int64_t   rows  = 2;
            const int64_t       pitch = cols + 7;
            std::vector<int8_t> input(rows * pitch + 5, 29), actual(rows * pitch + 5, 29), expected = actual;
            std::vector<float>  decoded(cols), sigmoid(cols);
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    input[3 + row * pitch + col] = static_cast<int8_t>(col % 256 - 128);
                }
            }
            for (const float in_scale : { 0.02f, 0.125f, 1.f }) {
                for (const int in_zero : { -48, 51 }) {
                    constexpr float out_scale = 1.f / 255.f;
                    constexpr int   out_zero  = -128;
                    actual.assign(actual.size(), 29);
                    for (int64_t row = 0; row < rows; ++row) {
                        for (int64_t col = 0; col < cols; ++col) {
                            decoded[col] = (float(input[3 + row * pitch + col]) - in_zero) * in_scale;
                        }
                        sk::rvv::spe_unary_2d<float, float, spe_unary_op::Sigmoid>(
                            decoded.data(), 0, cols * sizeof(float), sigmoid.data(), 0, cols * sizeof(float), 1, cols,
                            &config);
                        for (int64_t col = 0; col < cols; ++col) {
                            const float code = std::nearbyintf(sigmoid[col] * (1.f / out_scale)) + out_zero;
                            expected[3 + row * pitch + col] = static_cast<int8_t>(std::clamp(code, -128.f, 127.f));
                        }
                    }
                    sk::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(
                        input.data(), 3, pitch, actual.data(), 3, pitch, rows, cols, &config, in_scale, in_zero,
                        out_scale, out_zero);
                    ASSERT_EQ(actual, expected) << mode << ":" << cols << ":" << in_scale << ":" << in_zero;
                }
            }
        }
    }
}
#endif

#if defined(SPINE_KERNEL_TEST_RVV)
// Preserve the executing worker's fixed-point rounding mode. Add intentionally
// inherits vxrm; rearranging rows must neither force a mode nor change tie codes.
class ScopedVxrm {
  public:
    explicit ScopedVxrm(unsigned mode) {
        __asm__ volatile("csrr %0, vxrm" : "=r"(saved_));
        __asm__ volatile("csrw vxrm, %0" : : "r"(mode));
    }

    ~ScopedVxrm() { __asm__ volatile("csrw vxrm, %0" : : "r"(saved_)); }

    static unsigned Read() {
        unsigned value;
        __asm__ volatile("csrr %0, vxrm" : "=r"(value));
        return value;
    }

  private:
    unsigned saved_;
};

void CheckPitchedAdd(int64_t              rows,
                     int64_t              cols,
                     int64_t              lp,
                     int64_t              rp,
                     int64_t              op,
                     int                  alias,
                     std::array<float, 3> scales    = { 0.125f, 0.0625f, 0.25f },
                     bool                 all_pairs = false) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " cols=" << cols << " pitches=" << lp << "," << rp << ","
                                      << op << " alias=" << alias << " scale=" << scales[0]);
    const int64_t lo = 3, ro = alias == 3 ? lo : 5, oo = alias == 1 || alias == 3 ? lo : alias == 2 ? ro : 7;
    if (alias == 1 || alias == 3) {
        op = lp;
    }
    if (alias == 2) {
        op = rp;
    }
    if (alias == 3) {
        rp = lp;
    }
    std::vector<int8_t> lhs(lo + rows * lp + 19, -101), rhs(ro + rows * rp + 19, 83);
    std::vector<int8_t> out(oo + rows * op + 19, 27);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t index  = r * cols + c;
            lhs[lo + r * lp + c] = static_cast<int8_t>((all_pairs ? index / 256 : index * 73) % 256 - 128);
            rhs[ro + r * rp + c] = static_cast<int8_t>((all_pairs ? index : index * 31 + 97) % 256 - 128);
        }
    }
    const auto before_lhs = lhs, before_rhs = rhs;
    auto *     actual   = alias == 1 || alias == 3 ? &lhs : alias == 2 ? &rhs : &out;
    auto       expected = *actual;
    for (int64_t r = 0; r < rows; ++r) {
        // A single row exercises the non-batched path under the same vxrm.
        sk::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>(
            lhs.data(), lo + r * lp, 1, alias == 3 ? lhs.data() : rhs.data(), ro + r * rp, 1, expected.data(),
            oo + r * op, op, 1, cols, 1, cols, scales[0], -17, scales[1], 9, scales[2], 3);
    }
    const auto rounding = ScopedVxrm::Read();
    sk::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>(
        lhs.data(), lo, lp, alias == 3 ? lhs.data() : rhs.data(), ro, rp, actual->data(), oo, op, rows, cols, rows,
        cols, scales[0], -17, scales[1], 9, scales[2], 3);
    EXPECT_EQ(ScopedVxrm::Read(), rounding);
    EXPECT_EQ(*actual, expected);
    if (actual != &lhs) {
        EXPECT_EQ(lhs, before_lhs);
    }
    if (actual != &rhs) {
        EXPECT_EQ(rhs, before_rhs);
    }
}

TEST(Pointwise2DRvv, AddRowBatchIndependentPitchesAndCapacityTails) {
    const int64_t capacity = __riscv_vsetvlmax_e8m2();
    CheckPitchedAdd(67, 16, 32, 16, 48, 0);
    for (const int64_t cols :
         { int64_t{ 7 }, int64_t{ 31 }, capacity / 2 - 1, capacity / 2, capacity / 2 + 1, capacity + 3 }) {
        const int64_t batch = std::max<int64_t>(1, capacity / cols);
        CheckPitchedAdd(2 * batch + 1, cols, cols + 13, cols + 7, cols + 29, 0);
        CheckPitchedAdd(2 * batch + 2, cols, cols, cols, cols, 0);
    }
    // Large independent pitches must not be narrowed while packing rows.
    CheckPitchedAdd(3, 7, 70001, 70003, 70005, 0);
}

TEST(Pointwise2DRvv, AddRowBatchExactAliasesPreserveNeighbouringSlices) {
    for (int alias : { 1, 2, 3 }) {
        CheckPitchedAdd(37, 16, 32, 16, 48, alias);
        CheckPitchedAdd(19, 7, 20, 16, 36, alias);
    }
}

TEST(Pointwise2DRvv, AddRowBatchAllInputPairsPreserveVxrmAndShiftFallbacks_Full) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
        ScopedVxrm mode(rounding);
        // Every signed input pair, including half ties and output saturation.
        for (const auto scales : {
                 std::array<float, 3>{ .125f, .0625f, .25f  },
                  std::array<float, 3>{ .037f, .091f,  .123f }
        }) {
            CheckPitchedAdd(4096, 16, 32, 16, 48, 0, scales, true);
        }
        // Shift 31 and 0 are eligible; 32 and -1 retain floating fallback.
        for (int exponent : { -11, -10, 21, 22 }) {
            const float scale = std::ldexp(1.f, exponent);
            CheckPitchedAdd(7, 7, 20, 16, 36, 0, { scale, scale * .5f, 1.f });
        }
    }
}

TEST(Pointwise2DRvv, SwishRectangleTablePreservesAllCodesAndPitchGaps_Full) {
    for (const int64_t cols : { 7, 16, 31, 32, 64, 128, 256, 517 }) {
        for (const int64_t rows : { 1, 3, 4, 7, 8, 9, 257 }) {
            for (int encoding = 0; encoding < 3; ++encoding) {
                SCOPED_TRACE(::testing::Message() << rows << ":" << cols << ":" << encoding);
                const int64_t    ip = cols + 13, op = cols + 29;
                const float      in_scale  = encoding == 0 ? .125f : encoding == 1 ? .02f : .75f;
                const float      out_scale = encoding == 0 ? .0625f : encoding == 1 ? .037f : .25f;
                const int        in_zp = encoding == 1 ? 51 : -17, out_zp = encoding == 2 ? -29 : 5;
                spe_unary_config config{};
                config.parameters.Swish.alpha = encoding == 0 ? 1.f : encoding == 1 ? .5f : 1.75f;
                std::vector<int8_t> input(3 + rows * ip + 19, -101), actual(7 + rows * op + 19, 27);
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        input[3 + r * ip + c] = static_cast<int8_t>((r * cols + c) % 256 - 128);
                    }
                }
                const auto original   = input;
                auto       expected   = actual;
                config.precision_mode = 0;
                sk::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, expected.data(), 7, op, rows, cols, &config, in_scale, in_zp, out_scale,
                    out_zp);
                config.precision_mode = 1;
                sk::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, actual.data(), 7, op, rows, cols, &config, in_scale, in_zp, out_scale, out_zp);
                ASSERT_EQ(actual, expected);
                ASSERT_EQ(input, original);
                auto inplace_expected = input;
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        inplace_expected[3 + r * ip + c] = expected[7 + r * op + c];
                    }
                }
                sk::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, input.data(), 3, ip, rows, cols, &config, in_scale, in_zp, out_scale, out_zp);
                ASSERT_EQ(input, inplace_expected);
            }
        }
    }
}
#endif

// Independent arithmetic oracle: operand casts, division rounded to Division,
// then ties-to-even, zero-point addition and saturation. Row gaps must survive.
template <typename I, typename O, typename Division, bool RVV> void QuantizeDivisionRows() {
    constexpr int64_t rows = 3, cols = 517, ip = cols + 7, op = cols + 13;
    auto              candidate = [] {
        if constexpr (std::is_void_v<Division>) {
            return &sk::scalar::spe_quantize_2d<I, O>;
        } else {
            return &sk::scalar::spe_quantize_2d<I, O, Division>;
        }
    }();
#if defined(SPINE_KERNEL_TEST_RVV)
    if constexpr (RVV) {
        if constexpr (std::is_void_v<Division>) {
            candidate = &sk::rvv::spe_quantize_2d<I, O>;
        } else {
            candidate = &sk::rvv::spe_quantize_2d<I, O, Division>;
        }
    }
#endif
    for (const float scale : { .1f, .912125289440155f, .25f }) {
        for (const int zero : { 0, 5 }) {
            std::vector<I> input(3 + rows * ip + 11, static_cast<I>(0));
            std::vector<O> actual(5 + rows * op + 17, static_cast<O>(27)), expected = actual;
            const float    pattern[] = { .25f,
                                         -.25f,
                                         -25.99557113647461f,
                                         1.0004f,
                                         -1.0004f,
                                         15.75f,
                                         -15.75f,
                                         1000.f,
                                         -1000.f,
                                         std::numeric_limits<float>::quiet_NaN(),
                                         std::numeric_limits<float>::infinity(),
                                         -std::numeric_limits<float>::infinity() };
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    const I stored            = static_cast<I>(pattern[(row * cols + col) % std::size(pattern)]);
                    input[3 + row * ip + col] = stored;
                    const double quotient     = [&] {
                        if constexpr (std::is_void_v<Division>) {
                            return double(float(stored) * (1.f / scale));
                        } else {
                            const double lhs = static_cast<double>(static_cast<Division>(stored));
                            const double rhs = static_cast<double>(static_cast<Division>(scale));
                            return static_cast<double>(static_cast<Division>(lhs / rhs));
                        }
                    }();
                    // A composed norm/Q bridge must preserve the old wrapper's
                    // NaN -> zero point rule, including a nonzero zero point.
                    const double rounded = std::isnan(quotient) ? 0 : std::nearbyint(quotient);
                    expected[5 + row * op + col] =
                        static_cast<O>(std::clamp(rounded + zero, double(std::numeric_limits<O>::lowest()),
                                                  double(std::numeric_limits<O>::max())));
                }
            }
            const auto original = input;
            candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), op * sizeof(O), rows,
                      cols, scale, zero);
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(std::memcmp(input.data(), original.data(), input.size() * sizeof(I)), 0);
        }
    }
}

template <bool RVV> void ExplicitQuantizeDivisionMatrix() {
    QuantizeDivisionRows<_spe_fp16_, int8_t, void, RVV>();
    QuantizeDivisionRows<float, int8_t, float, RVV>();
    QuantizeDivisionRows<float, uint8_t, float, RVV>();
    QuantizeDivisionRows<_spe_fp16_, int8_t, float, RVV>();
    QuantizeDivisionRows<_spe_fp16_, uint8_t, float, RVV>();
    QuantizeDivisionRows<float, int8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<float, uint8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<_spe_fp16_, int8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<_spe_fp16_, uint8_t, _spe_fp16_, RVV>();
}

TEST(Pointwise2DScalar, ExplicitQuantizeDivisionPreservesDeclaredRoundingAndPitches) {
    ExplicitQuantizeDivisionMatrix<false>();
}
#if defined(SPINE_KERNEL_TEST_RVV)
TEST(Pointwise2DRvv, ExplicitQuantizeDivisionPreservesDeclaredRoundingAndPitches) {
    ExplicitQuantizeDivisionMatrix<true>();
}
#endif

template <typename I, typename O, bool RVV> void CheckCastPair() {
    constexpr int64_t rows = 2, cols = 19, ip = 23, op = 25;
    using IStore = std::conditional_t<std::is_same_v<I, bool>, uint8_t, I>;
    using OStore = std::conditional_t<std::is_same_v<O, bool>, uint8_t, O>;
    std::vector<IStore> input(2 + rows * ip + 7, static_cast<IStore>(0));
    std::vector<OStore> actual(3 + rows * op + 9, static_cast<OStore>(0x5a)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            IStore        raw{};
            if constexpr (std::is_same_v<I, bool>) {
                raw = static_cast<uint8_t>(idx % 4 == 0 ? 0 : (idx % 4 == 1 ? 1 : (idx % 4 == 2 ? 2 : 255)));
            } else if constexpr (std::is_signed_v<I> && std::is_integral_v<I>) {
                // Keep values representable in all target types when casting to unsigned/narrow.
                const int64_t v = std::is_unsigned_v<O> ? (idx % 17) : ((idx % 23) - 11);
                raw             = static_cast<IStore>(v);
            } else if constexpr (std::is_unsigned_v<I>) {
                raw = static_cast<IStore>(idx % 19);
            } else {
                const double v = std::is_unsigned_v<O> ? static_cast<double>(idx % 17) + 0.25 :
                                                         static_cast<double>((idx % 23) - 11) + 0.25;
                raw            = static_cast<IStore>(v);
            }
            input[2 + r * ip + c] = raw;

            OStore ref{};
            if constexpr (std::is_same_v<I, bool> && std::is_same_v<O, bool>) {
                ref = raw != 0 ? 1 : 0;
            } else if constexpr (std::is_same_v<I, bool>) {
                ref = static_cast<OStore>(raw != 0 ? 1 : 0);
            } else if constexpr (std::is_same_v<O, bool>) {
                if constexpr (std::is_same_v<I, _spe_fp16_>) {
                    ref = static_cast<float>(raw) != 0.0f ? 1 : 0;
                } else {
                    ref = raw != static_cast<I>(0) ? 1 : 0;
                }
            } else if constexpr (std::is_same_v<I, _spe_fp16_>) {
                ref = static_cast<OStore>(static_cast<float>(raw));
            } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
                ref = static_cast<_spe_fp16_>(static_cast<float>(raw));
            } else {
                ref = static_cast<OStore>(raw);
            }
            expected[3 + r * op + c] = ref;
        }
    }
    auto fn = &sk::scalar::spe_cast_2d<I, O>;
#if defined(SPINE_KERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &sk::rvv::spe_cast_2d<I, O>;
    }
#endif
    fn(input.data(), 2 * sizeof(IStore), ip * sizeof(IStore), actual.data(), 3 * sizeof(OStore), op * sizeof(OStore),
       rows, cols);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(OStore)), 0);
}

template <typename I, bool RVV> void CheckCastFromAll() {
    CheckCastPair<I, bool, RVV>();
    CheckCastPair<I, int8_t, RVV>();
    CheckCastPair<I, uint8_t, RVV>();
    CheckCastPair<I, int16_t, RVV>();
    CheckCastPair<I, uint16_t, RVV>();
    CheckCastPair<I, int32_t, RVV>();
    CheckCastPair<I, uint32_t, RVV>();
    CheckCastPair<I, int64_t, RVV>();
    CheckCastPair<I, uint64_t, RVV>();
    CheckCastPair<I, _spe_fp16_, RVV>();
    CheckCastPair<I, float, RVV>();
    CheckCastPair<I, double, RVV>();
}

template <bool RVV> void CheckFullCast2DMatrix() {
    CheckCastFromAll<bool, RVV>();
    CheckCastFromAll<int8_t, RVV>();
    CheckCastFromAll<uint8_t, RVV>();
    CheckCastFromAll<int16_t, RVV>();
    CheckCastFromAll<uint16_t, RVV>();
    CheckCastFromAll<int32_t, RVV>();
    CheckCastFromAll<uint32_t, RVV>();
    CheckCastFromAll<int64_t, RVV>();
    CheckCastFromAll<uint64_t, RVV>();
    CheckCastFromAll<_spe_fp16_, RVV>();
    CheckCastFromAll<float, RVV>();
    CheckCastFromAll<double, RVV>();
}

template <typename T, bool RVV> void CheckExtendedAbs() {
    constexpr int64_t rows = 2, cols = 21, ip = 25, op = 27;
    std::vector<T>    input(2 + rows * ip + 5, static_cast<T>(0));
    std::vector<T>    actual(3 + rows * op + 5, static_cast<T>(42)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            T             v{};
            if constexpr (std::is_same_v<T, double>) {
                v = idx == 0 ? -0.0 : (idx == 1 ? -std::numeric_limits<double>::infinity() : (idx - 10) * 1.25);
                expected[3 + r * op + c] = std::abs(v);
            } else if constexpr (std::is_signed_v<T>) {
                v       = idx == 0 ? std::numeric_limits<T>::lowest() : static_cast<T>((idx % 29) - 14);
                using U = std::make_unsigned_t<T>;
                expected[3 + r * op + c] = v < 0 ? static_cast<T>(U{ 0 } - static_cast<U>(v)) : v;
            } else {
                v                        = static_cast<T>(idx * 3 + 1);
                expected[3 + r * op + c] = v;
            }
            input[2 + r * ip + c] = v;
        }
    }
    auto fn = &sk::scalar::spe_unary_2d<T, T, spe_unary_op::Abs>;
#if defined(SPINE_KERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &sk::rvv::spe_unary_2d<T, T, spe_unary_op::Abs>;
    }
#endif
    fn(input.data(), 2 * sizeof(T), ip * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols, nullptr);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)), 0);
}

template <typename T, bool RVV> void CheckClip2D(T lo, T hi) {
    constexpr int64_t rows = 2, cols = 19, ip = 23, op = 25;
    std::vector<T>    input(2 + rows * ip + 5, static_cast<T>(0));
    std::vector<T>    actual(3 + rows * op + 5, static_cast<T>(19)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            T             v{};
            if constexpr (std::is_same_v<T, _spe_fp16_> || std::is_floating_point_v<T>) {
                v               = idx == 0 ? static_cast<T>(std::numeric_limits<double>::quiet_NaN()) :
                                             static_cast<T>((idx % 25) - 12);
                const double dv = static_cast<double>(v);
                if (std::isnan(dv)) {
                    expected[3 + r * op + c] = v;
                } else {
                    const double dlo         = static_cast<double>(lo);
                    const double dhi         = static_cast<double>(hi);
                    expected[3 + r * op + c] = static_cast<T>(std::min(std::max(dv, dlo), dhi));
                }
            } else if constexpr (std::is_signed_v<T>) {
                v                        = static_cast<T>((idx % 25) - 12);
                expected[3 + r * op + c] = std::min(std::max(v, lo), hi);
            } else {
                v                        = static_cast<T>(idx * 2);
                expected[3 + r * op + c] = std::min(std::max(v, lo), hi);
            }
            input[2 + r * ip + c] = v;
        }
    }
    auto fn = &sk::scalar::spe_clip_2d<T>;
#if defined(SPINE_KERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &sk::rvv::spe_clip_2d<T>;
    }
#endif
    fn(input.data(), 2 * sizeof(T), ip * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols, lo, hi);
    for (size_t i = 0; i < actual.size(); ++i) {
        if constexpr (std::is_same_v<T, _spe_fp16_> || std::is_floating_point_v<T>) {
            if (std::isnan(static_cast<double>(expected[i]))) {
                EXPECT_TRUE(std::isnan(static_cast<double>(actual[i])));
            } else {
                EXPECT_EQ(static_cast<double>(actual[i]), static_cast<double>(expected[i]));
            }
        } else {
            EXPECT_EQ(actual[i], expected[i]);
        }
    }
}

template <bool RVV> void CheckAllExtendedPointwise2DKernels() {
    CheckFullCast2DMatrix<RVV>();
    CheckExtendedAbs<double, RVV>();
    CheckExtendedAbs<int8_t, RVV>();
    CheckExtendedAbs<uint8_t, RVV>();
    CheckExtendedAbs<int16_t, RVV>();
    CheckExtendedAbs<uint16_t, RVV>();
    CheckExtendedAbs<int32_t, RVV>();
    CheckExtendedAbs<uint32_t, RVV>();
    CheckExtendedAbs<int64_t, RVV>();
    CheckExtendedAbs<uint64_t, RVV>();
    CheckClip2D<int8_t, RVV>(-5, 6);
    CheckClip2D<int8_t, RVV>(6, -5);  // min > max => max
    CheckClip2D<uint8_t, RVV>(4, 20);
    CheckClip2D<int16_t, RVV>(-7, 8);
    CheckClip2D<uint16_t, RVV>(3, 18);
    CheckClip2D<int32_t, RVV>(-6, 7);
    CheckClip2D<uint32_t, RVV>(5, 22);
    CheckClip2D<int64_t, RVV>(-8, 9);
    CheckClip2D<uint64_t, RVV>(2, 16);
    CheckClip2D<_spe_fp16_, RVV>(static_cast<_spe_fp16_>(-3.0f), static_cast<_spe_fp16_>(4.0f));
    CheckClip2D<_spe_fp16_, RVV>(static_cast<_spe_fp16_>(4.0f), static_cast<_spe_fp16_>(-3.0f));
    CheckClip2D<float, RVV>(-3.5f, 4.5f);
    CheckClip2D<float, RVV>(4.5f, -3.5f);
    CheckClip2D<double, RVV>(-4.5, 5.5);
    CheckClip2D<double, RVV>(5.5, -4.5);
}

TEST(Pointwise2DScalar, CastAbsClipTypeMatrix) {
    CheckAllExtendedPointwise2DKernels<false>();
}
#ifdef SPINE_KERNEL_TEST_RVV
TEST(Pointwise2DRvv, CastAbsClipTypeMatrix) {
    CheckAllExtendedPointwise2DKernels<true>();
}

TEST(Pointwise2DRvv, ClipFastPathMatchesVectorPath) {
    // The FP32 clip fast path (cols<=2) must match the vector path (cols>=3)
    // bit-for-bit, including signed zero and NaN.
    constexpr int64_t          bytes = sizeof(float);
    const float                lo = 0.0f, hi = 1.0f;  // +0.0 lower bound exercises signed zero
    const std::array<float, 7> samples = {
        -1.0f, -0.0f, 0.0f, 0.5f, 1.0f, 1.5f, std::numeric_limits<float>::quiet_NaN()
    };
    for (float x : samples) {
        std::vector<float> fast_in(1, x), fast_out(1), vec_in(3, x), vec_out(3);
        sk::rvv::spe_clip_2d<float>(fast_in.data(), 0, bytes, fast_out.data(), 0, bytes, 1, 1, lo, hi);
        sk::rvv::spe_clip_2d<float>(vec_in.data(), 0, 3 * bytes, vec_out.data(), 0, 3 * bytes, 1, 3, lo, hi);
        if (std::isnan(x)) {
            EXPECT_TRUE(std::isnan(fast_out[0]));
            EXPECT_TRUE(std::isnan(vec_out[0]));
        } else {
            EXPECT_EQ(std::memcmp(&fast_out[0], &vec_out[0], bytes), 0) << "x=" << x;
        }
    }
    // Upper-bound signed zero: +0.0 input clamped to hi=-0.0 yields -0.0.
    {
        float in[1] = { 0.0f }, out[1] = { 7.0f };
        sk::rvv::spe_clip_2d<float>(in, 0, bytes, out, 0, bytes, 1, 1, -1.0f, -0.0f);
        EXPECT_TRUE(std::signbit(out[0]));
        EXPECT_EQ(out[0], 0.0f);
    }
    // Padded stride + in-place: cols=2 hits the fast path, -0.0 maps to +0.0,
    // and the guard elements outside the row stay untouched.
    float buf[6] = { 7.0f, 7.0f, -2.0f, -0.0f, 7.0f, 7.0f };
    sk::rvv::spe_clip_2d<float>(buf, 2 * bytes, 2 * bytes, buf, 2 * bytes, 2 * bytes, 1, 2, lo, hi);
    EXPECT_EQ(buf[0], 7.0f);
    EXPECT_EQ(buf[1], 7.0f);
    EXPECT_EQ(buf[2], 0.0f);  // -2.0 clamped to the lower bound
    EXPECT_FALSE(std::signbit(buf[3]));
    EXPECT_EQ(buf[3], 0.0f);  // -0.0 -> +0.0
    EXPECT_EQ(buf[4], 7.0f);
    EXPECT_EQ(buf[5], 7.0f);
}
#endif

template <typename T, bool RVV> void CheckBroadcast(int64_t cols) {
    constexpr int64_t rows  = 37;
    const int64_t     pitch = cols + 9;
    auto              add   = &sk::scalar::spe_binary_2d_quantize<T, T, T, spe_binary_op::ADD>;
#ifdef SPINE_KERNEL_TEST_RVV
    if constexpr (RVV) {
        add = &sk::rvv::spe_binary_2d_quantize<T, T, T, spe_binary_op::ADD>;
    }
#endif
    for (auto shape : std::array<std::array<int64_t, 4>, 4>{
             { { rows, cols, 1, cols }, { rows, cols, rows, 1 }, { rows, 1, 1, cols }, { 1, cols, rows, 1 } }
    }) {
        std::vector<T> lhs(rows * pitch), rhs(rows * pitch), actual(rows * pitch, T(27)), expected = actual;
        for (size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] = T(i % 31);
            rhs[i] = T(i % 7);
        }
        const auto [lr, lc, rr, rc] = shape;
        add(lhs.data(), 3, pitch, rhs.data(), 5, pitch, actual.data(), 7, pitch, lr, lc, rr, rc, .125f, 17, .25f, 3,
            .0625f, 5);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const int x = lhs[3 + (lr == 1 ? 0 : r * pitch) + (lc == 1 ? 0 : c)];
                const int y = rhs[5 + (rr == 1 ? 0 : r * pitch) + (rc == 1 ? 0 : c)];
                expected[7 + r * pitch + c] =
                    T(std::clamp((x - 17) * 2 + (y - 3) * 4 + 5, int(std::numeric_limits<T>::min()),
                                 int(std::numeric_limits<T>::max())));
            }
        }
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DGeometry, BroadcastPreservesRepeatedInputs) {
    for (int cols : { 7, 16, 517 }) {
        CheckBroadcast<int8_t, false>(cols);
        CheckBroadcast<uint8_t, false>(cols);
#ifdef SPINE_KERNEL_TEST_RVV
        CheckBroadcast<int8_t, true>(cols);
        CheckBroadcast<uint8_t, true>(cols);
#endif
    }
}
}  // namespace

namespace {
#ifdef SPINE_KERNEL_TEST_RVV
#    define BACKENDS(name, ...) { &scalar::name<__VA_ARGS__>, &rvv::name<__VA_ARGS__> }
#else
#    define BACKENDS(name, ...) { &scalar::name<__VA_ARGS__> }
#endif

TEST(Pointwise2DGeometry, PerAxisQdqUsesOneEncodingPerPitchedRow) {
    // The two rows deliberately have equal real values but different encodings.
    std::array<_spe_fp16_, 8> x{ _spe_fp16_(1), _spe_fp16_(-2), _spe_fp16_(0), _spe_fp16_(99),
                                 _spe_fp16_(1), _spe_fp16_(-2), _spe_fp16_(0), _spe_fp16_(99) };
    constexpr float           scales[] = { .5f, .25f };
    constexpr int             zeros[]  = { 3, -3 };
    for (auto quantize : BACKENDS(spe_quantize_2d, _spe_fp16_, int8_t, float)) {
        std::array<int8_t, 10> q{};
        q.fill(77);
        for (int r = 0; r < 2; ++r) {
            quantize(x.data(), 8 * r, 8, q.data(), 1 + 5 * r, 5, 1, 3, scales[r], zeros[r]);
        }
        EXPECT_EQ(q, (std::array<int8_t, 10>{ 77, 5, -1, 3, 77, 77, 1, -11, -3, 77 }));
        for (auto dequantize : BACKENDS(spe_dequantize_2d, int8_t, float)) {
            std::array<float, 8> y{};
            y.fill(99);
            for (int r = 0; r < 2; ++r) {
                dequantize(q.data(), 1 + 5 * r, 5, y.data(), 16 * r, 16, 1, 3, scales[r], zeros[r]);
            }
            EXPECT_EQ(y, (std::array<float, 8>{ 1, -2, 0, 99, 1, -2, 0, 99 }));
        }
    }
}

TEST(Pointwise2DGeometry, ConvReductionAccumulatesThenClipsInPlace) {
    float x[] = { 1, 2, -3, 100, 4, -5, 6, 100 };
    float w   = 2.f;
    for (auto fma : BACKENDS(spe_binary_2d, float, float, float, spe_binary_op::MUL_ADD)) {
        std::array<float, 8> y{ 1, 1, 1, 99, 1, 1, 1, 99 };
        fma(x, 0, 16, &w, 0, 4, y.data(), 0, 16, 2, 3, 1, 1);
        EXPECT_EQ(y, (std::array<float, 8>{ 3, 5, -5, 99, 9, -9, 13, 99 }));
        for (auto clip : BACKENDS(spe_clip_2d, float)) {
            auto out = y;
            clip(out.data(), 0, 16, out.data(), 0, 16, 2, 3, -6, 6);
            EXPECT_EQ(out, (std::array<float, 8>{ 3, 5, -5, 99, 6, -6, 6, 99 }));
        }
    }
}

TEST(Pointwise2DGeometry, PreluKeepsDataAndSlopeRoles) {
    int8_t x[]      = { -8, 4 };
    int8_t slopes[] = { 42, 1, 2, 4 };
    for (auto prelu : BACKENDS(spe_binary_2d_quantize, int8_t, int8_t, int8_t, spe_binary_op::PReLU)) {
        std::array<int8_t, 8> out{};
        prelu(x, 0, 1, slopes, 1, 3, out.data(), 0, 4, 2, 1, 1, 3, 1.f, 0, .25f, 0, 1.f, 0);
        EXPECT_EQ(out, (std::array<int8_t, 8>{ -2, -4, -8, 0, 4, 4, 4, 0 }));
    }
    float input[] = { -8, -8, -8, 4, 4, 4 }, alpha[] = { .25f, .5f, 1.f };
    for (auto prelu : BACKENDS(spe_binary_2d, float, float, float, spe_binary_op::PReLU)) {
        std::array<float, 6> out{};
        prelu(input, 0, 12, alpha, 0, 12, out.data(), 0, 12, 2, 3, 1, 3);
        EXPECT_EQ(out, (std::array<float, 6>{ -2, -4, -8, 4, 4, 4 }));
    }
}

TEST(Pointwise2DGeometry, QuantizedReluClampsAtTheOutputZeroPoint) {
    std::array<int8_t, 8> x{ -128, -1, 0, 42, 1, 15, 127, 42 };
    for (auto relu : BACKENDS(spe_unary_2d_quantize, int8_t, int8_t, spe_unary_op::Relu)) {
        std::array<int8_t, 8> y{};
        relu(x.data(), 0, 4, y.data(), 0, 4, 2, 3, nullptr, 1.f, -1, .5f, 3);
        EXPECT_EQ(y, (std::array<int8_t, 8>{ 3, 3, 5, 0, 7, 35, 127, 0 }));
    }
}

template <class T> void CheckRequantizeLimits() {
    // Beyond 255 every nonzero centered code saturates. The zero code must
    // still map exactly to the output zero point, even if the ratio overflows.
    for (auto run : BACKENDS(spe_requantize_2d, T, T)) {
        for (float scale : { 1e9f, std::numeric_limits<float>::max() }) {
            std::array<T, 8> values{ 125, 126, 127, 42, 127, 126, 125, 42 };
            run(values.data(), 0, 4, values.data(), 0, 4, 2, 3, scale, 126, .5f, 37);
            constexpr T lo = std::numeric_limits<T>::lowest(), hi = std::numeric_limits<T>::max();
            EXPECT_EQ(values, (std::array<T, 8>{ lo, 37, hi, 42, hi, 37, lo, 42 }));
        }
    }
}

TEST(Pointwise2DGeometry, LargeRequantizeRatiosPreserveRealZero) {
    CheckRequantizeLimits<int8_t>();
    CheckRequantizeLimits<uint8_t>();
}

TEST(Pointwise2DGeometry, DequantizeCentersBeforeLosingInt32LowBits) {
    constexpr int32_t lo = std::numeric_limits<int32_t>::lowest(), hi = std::numeric_limits<int32_t>::max();
    for (auto run : BACKENDS(spe_dequantize_2d, int32_t, float)) {
        std::array<int32_t, 8> x{ hi - 2, hi - 1, hi, lo, lo, lo + 1, lo + 2, hi };
        std::array<float, 8>   y{};
        run(x.data(), 0, 16, y.data(), 0, 16, 1, 4, .5f, hi - 1);
        run(x.data(), 16, 16, y.data(), 16, 16, 1, 4, .5f, lo + 1);
        EXPECT_EQ(y, (std::array<float, 8>{ -.5f, 0, .5f, -0x1p31f, -.5f, 0, .5f, 0x1p31f }));
    }
}

TEST(Pointwise2DGeometry, UnsignedDequantizeToHalfUsesBytePitchesAndTails) {
    constexpr int        rows = 3, cols = 259, ip = cols + 3, op = cols + 7;
    std::vector<uint8_t> x(rows * ip);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = uint8_t(i);
    }
    for (auto run : BACKENDS(spe_dequantize_2d, uint8_t, _spe_fp16_)) {
        std::vector<_spe_fp16_> y(rows * op, _spe_fp16_(99));
        run(x.data(), 1, ip, y.data(), 2, op * 2, rows, cols, .125f, 193);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < op; ++c) {
                const float ref = (c > 0 && c <= cols) ? (int(x[r * ip + c]) - 193) * .125f : 99.f;
                EXPECT_EQ(float(y[r * op + c]), ref);
            }
        }
    }
}

#undef BACKENDS
}  // namespace
