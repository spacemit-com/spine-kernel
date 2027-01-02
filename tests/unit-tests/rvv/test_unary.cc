// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <riscv_vector.h>
#include <vector>

namespace mlir::speir::spekernel {
namespace test {
namespace {

template <typename T> uint32_t UnaryBits(T value) {
    if constexpr (sizeof(T) == 2) {
        uint16_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    } else {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
}

template <typename T> uint64_t UnaryOrderedBits(T value) {
    const uint64_t sign = uint64_t{ 1 } << (sizeof(T) * 8 - 1);
    const uint64_t bits = UnaryBits(value);
    return (bits & sign) ? sign - (bits & (sign - 1)) : sign + bits;
}

template <typename T> uint64_t UnarySteps(T a, T b) {
    const auto ka = UnaryOrderedBits(a), kb = UnaryOrderedBits(b);
    return ka > kb ? ka - kb : kb - ka;
}

// Explicit neighbor selection avoids a long-double -> float -> half double
// rounding at half midpoints. The native cast only supplies a nearby candidate.
_spe_fp16_ NearestUnaryHalf(long double value) {
    _spe_fp16_     best     = static_cast<_spe_fp16_>(value);
    const uint16_t initial  = static_cast<uint16_t>(UnaryBits(best));
    long double    distance = std::fabs(value - static_cast<long double>(best));
    for (int delta : { -1, 1 }) {
        const uint16_t bits = static_cast<uint16_t>(initial + delta);
        _spe_fp16_     candidate;
        std::memcpy(&candidate, &bits, sizeof(bits));
        if (!std::isfinite(static_cast<float>(candidate))) {
            continue;
        }
        const auto next_distance = std::fabs(value - static_cast<long double>(candidate));
        if (next_distance < distance || (next_distance == distance && (bits & 1) == 0)) {
            best     = candidate;
            distance = next_distance;
        }
    }
    return best;
}

template <typename T> T IndependentUnaryReference(T input, bool swish, float alpha, bool staged_alpha) {
    const long double x = static_cast<long double>(input);
    long double       z = x;
    if (swish) {
        if (staged_alpha) {
            const volatile float product = static_cast<float>(input) * alpha;
            z                            = static_cast<long double>(product);
        } else {
            z = x * static_cast<long double>(alpha);
        }
    }
    const long double e       = std::exp(-std::fabs(z));
    const long double sigmoid = z >= 0 ? 1.0L / (1.0L + e) : e / (1.0L + e);
    long double       value   = swish ? x * sigmoid : sigmoid;
    if constexpr (sizeof(T) == 2) {
        if (swish) {
            value = std::max(-65504.0L, std::min(65504.0L, value));
        }
        return NearestUnaryHalf(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T, spe_unary_op op>
void CheckUnaryPrecision(const std::vector<T> & values,
                         bool                   inplace      = false,
                         float                  alpha        = 1.0f,
                         bool                   staged_alpha = false) {
    unsigned long frm;
    asm volatile("csrr %0, frm" : "=r"(frm));
    ASSERT_EQ(frm, 0UL) << "This numerical contract is qualified under observed RNE";
    auto             function = &rvv::spe_unary_2d<T, T, op>;
    constexpr size_t guard = 16, input_offset = guard + 3, output_offset = guard + 5;
    const T          sentinel = static_cast<T>(-13.25f);
    std::vector<T>   input(values.size() + input_offset + guard, sentinel);
    std::vector<T>   output(values.size() + output_offset + guard, sentinel);
    std::copy(values.begin(), values.end(), input.begin() + input_offset);
    spe_unary_config config{};
    config.op                       = op;
    config.parameters.Swish.alpha   = alpha;
    config.precision_mode           = 1;
    auto &       destination        = inplace ? input : output;
    const size_t destination_offset = inplace ? input_offset : output_offset;
    function(input.data(), input_offset * sizeof(T), values.size() * sizeof(T), destination.data(),
             destination_offset * sizeof(T), values.size() * sizeof(T), 1, values.size(), &config);
    for (size_t i = 0; i < input.size(); ++i) {
        if (i < input_offset || i >= input_offset + values.size()) {
            EXPECT_EQ(UnaryBits(input[i]), UnaryBits(sentinel));
        } else if (!inplace) {
            EXPECT_EQ(UnaryBits(input[i]), UnaryBits(values[i - input_offset]));
        }
    }
    for (size_t i = 0; i < output.size(); ++i) {
        if (inplace || i < output_offset || i >= output_offset + values.size()) {
            EXPECT_EQ(UnaryBits(output[i]), UnaryBits(sentinel));
        }
    }
    constexpr bool swish       = op != spe_unary_op::Sigmoid;
    const uint64_t limit       = sizeof(T) == 2 ? 1 : (swish ? 5 : 4);
    uint64_t       worst       = 0;
    size_t         worst_index = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const T actual = destination[destination_offset + i];
        ASSERT_TRUE(std::isfinite(static_cast<float>(actual)));
        const T    reference = IndependentUnaryReference(values[i], swish, alpha, staged_alpha);
        const auto steps     = UnarySteps(actual, reference);
        if (steps > worst) {
            worst       = steps;
            worst_index = i;
        }
    }
    EXPECT_LE(worst, limit) << "size=" << values.size() << " inplace=" << inplace
                            << " input=" << (values.empty() ? 0.0f : static_cast<float>(values[worst_index]))
                            << " staged_alpha=" << staged_alpha;
}

std::vector<float> OrdinaryUnaryInputs() {
    std::vector<float> values;
    for (int i = -1024; i <= 1024; ++i) {
        values.push_back(i * (18.0f / 1024.0f));
    }
    for (int k = -24; k <= 24; ++k) {
        const float boundary = static_cast<float>(k * std::log(2.0L));
        values.push_back(std::nextafter(boundary, -std::numeric_limits<float>::infinity()));
        values.push_back(boundary);
        values.push_back(std::nextafter(boundary, std::numeric_limits<float>::infinity()));
    }
    values.insert(values.end(), { -2.47265625f, -1.73828125f, -4.09375f, -2.716796875f, -3.697265625f, -2.419921875f,
                                  -2.37890625f, -3.529296875f, -.13330078125f, -.51611328125f, -.356201171875f,
                                  -1.8046875f, .9921875f, 2.478515625f, -1.5205078125f });
    return values;
}

template <typename T> void CheckUnaryTails() {
    const auto source = OrdinaryUnaryInputs();
    for (int64_t size : { 0, 1, 7, 8, 31, 32, 127, 128, 129, 255, 256, 257, 513 }) {
        std::vector<T> values;
        for (int64_t i = 0; i < size; ++i) {
            values.push_back(static_cast<T>(source[(i * 37 + 713) % source.size()]));
        }
        for (bool inplace : { false, true }) {
            CheckUnaryPrecision<T, spe_unary_op::Sigmoid>(values, inplace);
            CheckUnaryPrecision<T, spe_unary_op::Swish>(values, inplace);
        }
    }
}

template <typename T, spe_unary_op op> void CheckCurrentUnaryExceptionalPolicy() {
    auto             function = &rvv::spe_unary_2d<T, T, op>;
    const T          inf      = static_cast<T>(std::numeric_limits<float>::infinity());
    std::vector<T>   input{ static_cast<T>(std::numeric_limits<float>::quiet_NaN()), inf, static_cast<T>(-inf),
                          static_cast<T>(-90) };
    std::vector<T>   output(input.size());
    spe_unary_config config{};
    config.op                     = op;
    config.parameters.Swish.alpha = 1.0f;
    function(input.data(), 0, input.size() * sizeof(T), output.data(), 0, output.size() * sizeof(T), 1, input.size(),
             &config);
    // These assertions document existing policy, not IEEE/math conformance.
    if constexpr (op == spe_unary_op::Sigmoid) {
        EXPECT_EQ(static_cast<float>(output[0]), 0.0f);  // Existing NaN suppression.
        EXPECT_EQ(static_cast<float>(output[1]), 1.0f);
        EXPECT_EQ(static_cast<float>(output[2]), 0.0f);
    } else if constexpr (sizeof(T) == 2) {
        EXPECT_EQ(static_cast<float>(output[0]), -65504.0f);
        EXPECT_EQ(static_cast<float>(output[1]), 65504.0f);
        EXPECT_EQ(static_cast<float>(output[2]), -65504.0f);
    } else {
        EXPECT_TRUE(std::isnan(output[0]));
        EXPECT_TRUE(std::isinf(output[1]) && output[1] > 0);
        EXPECT_TRUE(std::isnan(output[2]));
    }
    EXPECT_EQ(static_cast<float>(output[3]), 0.0f);  // Existing tiny-tail flush.
    if constexpr (op == spe_unary_op::Swish) {
        EXPECT_TRUE(std::signbit(static_cast<float>(output[3])));
    }
}

}  // namespace

TEST(RvvUnaryPrecisionTest, FiniteHalfUsesIndependentNearestHalfReference) {
    EXPECT_EQ(UnaryBits(NearestUnaryHalf(0.5007324213511315014187277847048547L)), 0x3801U);
    std::vector<_spe_fp16_> values;
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        const uint16_t encoded = static_cast<uint16_t>(bits);
        if ((encoded & 0x7c00) == 0x7c00) {
            continue;
        }
        _spe_fp16_ value;
        std::memcpy(&value, &encoded, sizeof(value));
        values.push_back(value);
    }
    ASSERT_EQ(values.size(), 63488U);
    CheckUnaryPrecision<_spe_fp16_, spe_unary_op::Sigmoid>(values);
    CheckUnaryPrecision<_spe_fp16_, spe_unary_op::Swish>(values);
}

TEST(RvvUnaryPrecisionTest, OrdinaryFloatRangeReductionAndReciprocal) {
    const auto values = OrdinaryUnaryInputs();
    CheckUnaryPrecision<float, spe_unary_op::Sigmoid>(values);
    CheckUnaryPrecision<float, spe_unary_op::Swish>(values);
}

TEST(RvvUnaryPrecisionTest, ContiguousOffsetsInPlaceAndVectorTails) {
    CheckUnaryTails<_spe_fp16_>();
    CheckUnaryTails<float>();
}

TEST(RvvUnaryPrecisionTest, QuickGeluKeepsF32ProductStaging) {
    std::vector<float> values;
    for (int i = -512; i <= 512; ++i) {
        values.push_back(i * (10.5f / 512));
    }
    values.push_back(-10.356689453125f);
    CheckUnaryPrecision<float, spe_unary_op::GeluErf>(values, false, 1.702f, true);
    std::vector<_spe_fp16_> half;
    half.reserve(values.size());
    for (const float value : values) {
        half.push_back(static_cast<_spe_fp16_>(value));
    }
    CheckUnaryPrecision<_spe_fp16_, spe_unary_op::GeluErf>(half, false, 1.702f, true);
    // A staged-product pass is not the general-alpha mathematical accuracy goal.
    const float x            = -10.356689453125f;
    const auto  mathematical = IndependentUnaryReference(x, true, 1.702f, false);
    const auto  staged       = IndependentUnaryReference(x, true, 1.702f, true);
    EXPECT_GT(UnarySteps(mathematical, staged), 5U);
}

TEST(RvvUnaryPrecisionTest, CurrentExceptionalAndTinyTailPolicyIsUnchanged) {
    CheckCurrentUnaryExceptionalPolicy<_spe_fp16_, spe_unary_op::Sigmoid>();
    CheckCurrentUnaryExceptionalPolicy<_spe_fp16_, spe_unary_op::Swish>();
    CheckCurrentUnaryExceptionalPolicy<float, spe_unary_op::Sigmoid>();
    CheckCurrentUnaryExceptionalPolicy<float, spe_unary_op::Swish>();
}

TEST(RvvUnaryPrecisionTest, TanhFloatPrecisionNearZeroClampAndSpecials) {
    unsigned long frm;
    asm volatile("csrr %0, frm" : "=r"(frm));
    ASSERT_EQ(frm, 0UL) << "This numerical contract is qualified under observed RNE";

    std::vector<float> values;
    values.reserve(4096);
    for (int i = -1024; i <= 1024; ++i) {
        values.push_back(i * (12.0f / 1024.0f));
    }
    for (int i = -256; i <= 256; ++i) {
        values.push_back(i * 1e-6f);
        values.push_back(9.0f + i * 2e-4f);
        values.push_back(-9.0f + i * 2e-4f);
    }
    values.push_back(1e-30f);
    values.push_back(-1e-30f);

    std::vector<float> output(values.size());
    spe_unary_config   config{};
    config.op = spe_unary_op::Tanh;
    rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>(values.data(), 0, values.size() * sizeof(float), output.data(),
                                                        0, values.size() * sizeof(float), 1, values.size(), &config);

    uint64_t worst_ulp = 0;
    double   worst_abs = 0.0;
    float    worst_x   = 0.0f;
    for (size_t i = 0; i < values.size(); ++i) {
        const float actual = output[i];
        ASSERT_TRUE(std::isfinite(actual));
        const double ref_d = std::tanh(static_cast<double>(values[i]));
        const float  ref_f = static_cast<float>(ref_d);
        const double abs_e = std::fabs(static_cast<double>(actual) - ref_d);
        const auto   ulp_e = UnarySteps(actual, ref_f);
        if (abs_e > worst_abs) {
            worst_abs = abs_e;
        }
        if (ulp_e > worst_ulp) {
            worst_ulp = ulp_e;
            worst_x   = values[i];
        }
    }
    EXPECT_LE(worst_abs, 5e-7) << "worst_abs=" << worst_abs;
    EXPECT_LE(worst_ulp, 5U) << "worst_ulp=" << worst_ulp << " at x=" << worst_x;

    // Special and tiny-intermediate values: signed zeros, subnormals, FLT_MIN
    // (where alpha_1 * FLT_MIN becomes subnormal identically to the base kernel),
    // infinities, and existing NaN clamp policy.
    const float        inf  = std::numeric_limits<float>::infinity();
    const float        qnan = std::numeric_limits<float>::quiet_NaN();
    const float        dmin = std::numeric_limits<float>::denorm_min();
    const float        fmin = std::numeric_limits<float>::min();
    std::vector<float> specials{ 0.0f, -0.0f, dmin, -dmin, fmin, -fmin, inf, -inf, qnan };
    std::vector<float> special_out(specials.size());
    rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>(specials.data(), 0, specials.size() * sizeof(float),
                                                        special_out.data(), 0, specials.size() * sizeof(float), 1,
                                                        specials.size(), &config);
    EXPECT_EQ(UnaryBits(special_out[0]), UnaryBits(0.0f));
    EXPECT_EQ(UnaryBits(special_out[1]), UnaryBits(-0.0f));
    EXPECT_EQ(UnaryBits(special_out[2]), UnaryBits(0.0f));   // Existing subnormal flush with sign.
    EXPECT_EQ(UnaryBits(special_out[3]), UnaryBits(-0.0f));  // Existing subnormal flush with sign.
    EXPECT_EQ(UnaryBits(special_out[4]), 0x0080001cU);       // Matches base vfdiv subnormal-intermediate rounding.
    EXPECT_EQ(UnaryBits(special_out[5]), 0x8080001cU);
    EXPECT_LE(UnarySteps(special_out[6], 1.0f), 1U);
    EXPECT_LE(UnarySteps(special_out[7], -1.0f), 1U);
    EXPECT_LE(UnarySteps(special_out[8], -1.0f), 1U);  // Existing vfmax(NaN, -9.0f) suppression.
}

TEST(RvvUnaryPrecisionTest, TanhFloatBoundaryWidthsPaddedRowsAndInPlace) {
    const auto       source = OrdinaryUnaryInputs();
    spe_unary_config config{};
    config.op = spe_unary_op::Tanh;

    for (int64_t width : { 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257 }) {
        constexpr int64_t rows        = 2;
        constexpr size_t  guard       = 16;
        constexpr size_t  in_offset   = guard + 3;
        constexpr size_t  out_offset  = guard + 5;
        constexpr size_t  row_pad     = 7;
        const size_t      row_elems   = static_cast<size_t>(width) + row_pad;
        const int64_t     row_stride  = static_cast<int64_t>(row_elems * sizeof(float));
        const float       sentinel    = -13.25f;
        const size_t      in_buf_len  = in_offset + rows * row_elems + guard;
        const size_t      out_buf_len = out_offset + rows * row_elems + guard;

        std::vector<float> orig_in(in_buf_len, sentinel);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < width; ++c) {
                orig_in[in_offset + static_cast<size_t>(r) * row_elems + static_cast<size_t>(c)] =
                    source[(r * 131 + c * 37 + 17) % source.size()];
            }
        }

        for (bool inplace : { false, true }) {
            std::vector<float> in_buf = orig_in;
            std::vector<float> out_buf(out_buf_len, sentinel);
            auto &             dst_buf = inplace ? in_buf : out_buf;
            const size_t       dst_off = inplace ? in_offset : out_offset;

            rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>(
                in_buf.data(), static_cast<int64_t>(in_offset * sizeof(float)), row_stride, dst_buf.data(),
                static_cast<int64_t>(dst_off * sizeof(float)), row_stride, rows, width, &config);

            for (size_t idx = 0; idx < in_buf.size(); ++idx) {
                bool in_active = false;
                for (int64_t r = 0; r < rows; ++r) {
                    const size_t row_start = in_offset + static_cast<size_t>(r) * row_elems;
                    if (idx >= row_start && idx < row_start + static_cast<size_t>(width)) {
                        in_active = true;
                        break;
                    }
                }
                if (!in_active) {
                    EXPECT_EQ(UnaryBits(in_buf[idx]), UnaryBits(sentinel))
                        << "width=" << width << " inplace=" << inplace << " in_idx=" << idx;
                } else if (!inplace) {
                    EXPECT_EQ(UnaryBits(in_buf[idx]), UnaryBits(orig_in[idx]));
                }
            }

            if (!inplace) {
                for (size_t idx = 0; idx < out_buf.size(); ++idx) {
                    bool out_active = false;
                    for (int64_t r = 0; r < rows; ++r) {
                        const size_t row_start = out_offset + static_cast<size_t>(r) * row_elems;
                        if (idx >= row_start && idx < row_start + static_cast<size_t>(width)) {
                            out_active = true;
                            break;
                        }
                    }
                    if (!out_active) {
                        EXPECT_EQ(UnaryBits(out_buf[idx]), UnaryBits(sentinel))
                            << "width=" << width << " out_idx=" << idx;
                    }
                }
            }

            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < width; ++c) {
                    const float x   = orig_in[in_offset + static_cast<size_t>(r) * row_elems + static_cast<size_t>(c)];
                    const float got = dst_buf[dst_off + static_cast<size_t>(r) * row_elems + static_cast<size_t>(c)];
                    const float ref = static_cast<float>(std::tanh(static_cast<double>(x)));
                    EXPECT_LE(UnarySteps(got, ref), 5U) << "width=" << width << " inplace=" << inplace << " x=" << x;
                }
            }
        }
    }
}

TEST(RvvUnaryPrecisionTest, TanhFloatMainLoopTailAndMidShortParity) {
    // Repeat a 32-element pattern containing all 9 special/exceptional inputs
    // plus an ordinary sweep across main loop (4-way m1), tail (m1), and
    // mid-short/narrow (m2) widths to verify bit-exact parity across all paths.
    constexpr size_t   kPatternLen = 32;
    const float        inf         = std::numeric_limits<float>::infinity();
    const float        qnan        = std::numeric_limits<float>::quiet_NaN();
    const float        dmin        = std::numeric_limits<float>::denorm_min();
    const float        fmin        = std::numeric_limits<float>::min();
    std::vector<float> pattern(kPatternLen);
    for (size_t i = 0; i < kPatternLen; ++i) {
        pattern[i] = -9.5f + static_cast<float>(i) * (19.0f / static_cast<float>(kPatternLen - 1));
    }
    pattern[0]  = 0.0f;
    pattern[1]  = -0.0f;
    pattern[2]  = dmin;
    pattern[3]  = -dmin;
    pattern[4]  = fmin;
    pattern[5]  = -fmin;
    pattern[6]  = inf;
    pattern[7]  = -inf;
    pattern[8]  = qnan;
    pattern[15] = -9.0f;
    pattern[16] = 9.0f;

    spe_unary_config config{};
    config.op = spe_unary_op::Tanh;

    std::vector<float> ref_single(kPatternLen);
    rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>(pattern.data(), 0, kPatternLen * sizeof(float),
                                                        ref_single.data(), 0, kPatternLen * sizeof(float), 1,
                                                        kPatternLen, &config);

    const size_t        vlmax_m1 = __riscv_vsetvlmax_e32m1();
    std::vector<size_t> widths{ 63, 65, 127, 160, 191, 2 * vlmax_m1, 6 * vlmax_m1 - 1 };
    for (size_t width : widths) {
        std::vector<float> in(width), out(width);
        for (size_t i = 0; i < width; ++i) {
            in[i] = pattern[i % kPatternLen];
        }
        rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>(in.data(), 0, width * sizeof(float), out.data(), 0,
                                                            width * sizeof(float), 1, static_cast<int64_t>(width),
                                                            &config);
        for (size_t i = 0; i < width; ++i) {
            EXPECT_EQ(UnaryBits(out[i]), UnaryBits(ref_single[i % kPatternLen]))
                << "parity mismatch at width=" << width << " idx=" << i;
        }
    }
}

}  // namespace test
}  // namespace mlir::speir::spekernel
