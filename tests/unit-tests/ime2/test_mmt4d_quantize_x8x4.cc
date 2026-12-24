// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel::test {
namespace {

constexpr int64_t kMb                = 16;
constexpr int64_t kNb                = 32;
constexpr int64_t kKb                = 16;
constexpr int64_t kLhsTileBytes      = kMb * kKb;
constexpr int64_t kRhsTileBytes      = kNb * kKb / 2;
constexpr size_t  kEpilogue          = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
constexpr float   kRequantMultiplier = 2.0f;
constexpr int32_t kOutputZeroPoint   = -3;
constexpr float   kClipMin           = -4.0f;
constexpr float   kClipMax           = 5.0f;
constexpr int8_t  kOutputSentinel    = static_cast<int8_t>(-91);

struct X8X4Case {
    int64_t m;
    int64_t n;
    int64_t k;
    bool    use_cols_sum;
};

void store_s4_paired_n(int8_t * tile, int64_t n, int64_t k, int32_t value) {
    auto &        byte   = tile[(n / 2) * kKb + k];
    const uint8_t nibble = static_cast<uint8_t>(value) & 0x0F;
    if ((n & 1) == 0) {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0xF0) | nibble);
    } else {
        byte = static_cast<int8_t>((static_cast<uint8_t>(byte) & 0x0F) | (nibble << 4));
    }
}

int64_t paired_n_parameter_index(int64_t n) {
    const int64_t tile_base = (n / kNb) * kNb;
    const int64_t local_n   = n % kNb;
    const int64_t group     = (local_n / 16) * 2 + (local_n & 1);
    return tile_base + group * 8 + (local_n % 16) / 2;
}

SpineCoreInfo ime2_core_info() {
    SpineCoreInfo core_info;
    core_info.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 1;
    core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    return core_info;
}

int64_t output_index(int64_t mi, int64_t ni, int64_t nc) {
    return (mi / kMb) * kMb * nc * kNb + (mi % kMb) * nc * kNb + (ni / kNb) * kNb + ni % kNb;
}

void run_x8x4_case(const X8X4Case & test_case) {
    const int64_t m  = test_case.m;
    const int64_t n  = test_case.n;
    const int64_t k  = test_case.k;
    const int64_t mc = (m + kMb - 1) / kMb;
    const int64_t nc = (n + kNb - 1) / kNb;
    const int64_t kc = (k + kKb - 1) / kKb;

    const int32_t lhs_zero_point = test_case.use_cols_sum ? 5 : 0;

    // Padding uses quantized zero: lhs uses its per-tensor zero point and
    // symmetric s4 weights use zero.
    std::vector<int8_t> lhs(mc * kc * kLhsTileBytes, static_cast<int8_t>(lhs_zero_point));
    std::vector<int8_t> rhs(nc * kc * kRhsTileBytes, 0);
    std::vector<int8_t> logical_lhs(m * k);
    std::vector<int8_t> logical_rhs(n * k);

    for (int64_t mi = 0; mi < m; ++mi) {
        for (int64_t ki = 0; ki < k; ++ki) {
            const int32_t centered   = static_cast<int32_t>((7 * mi + 3 * ki + 1) % 9) - 4;
            const int8_t  value      = static_cast<int8_t>(centered + lhs_zero_point);
            logical_lhs[mi * k + ki] = value;

            auto * lhs_row    = lhs.data() + ((mi / kMb) * kc + ki / kKb) * kLhsTileBytes + (mi % kMb) * kKb;
            lhs_row[ki % kKb] = value;
        }
    }

    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ki = 0; ki < k; ++ki) {
            const int8_t value       = static_cast<int8_t>((5 * ni + 7 * ki + 3) % 16 - 8);
            logical_rhs[ni * k + ki] = value;

            auto * rhs_tile = rhs.data() + ((ni / kNb) * kc + ki / kKb) * kRhsTileBytes;
            store_s4_paired_n(rhs_tile, ni % kNb, ki % kKb, value);
        }
    }

    std::vector<float>   dequant_multiplier(nc * kNb);
    std::vector<float>   bias(nc * kNb);
    std::vector<int32_t> cols_sum(nc * kNb, 0);
    for (int64_t ni = 0; ni < nc * kNb; ++ni) {
        dequant_multiplier[ni] = 0.03125f * static_cast<float>(ni % 3 + 1);
        bias[ni]               = 0.25f * static_cast<float>(ni % 5 - 2);
        if (test_case.use_cols_sum && ni < n) {
            int32_t weight_sum = 0;
            for (int64_t ki = 0; ki < k; ++ki) {
                weight_sum += logical_rhs[ni * k + ki];
            }
            cols_sum[ni] = -lhs_zero_point * weight_sum;
        }
    }

    std::vector<float>   packed_dequant_multiplier(nc * kNb);
    std::vector<float>   packed_bias(nc * kNb);
    std::vector<int32_t> packed_cols_sum(nc * kNb);
    for (int64_t ni = 0; ni < nc * kNb; ++ni) {
        const int64_t packed_index              = paired_n_parameter_index(ni);
        packed_dequant_multiplier[packed_index] = dequant_multiplier[ni];
        packed_bias[packed_index]               = bias[ni];
        packed_cols_sum[packed_index]           = cols_sum[ni];
    }

    const int64_t       out_size = mc * kMb * nc * kNb;
    std::vector<int8_t> expected(out_size, kOutputSentinel);
    for (int64_t mi = 0; mi < m; ++mi) {
        for (int64_t ni = 0; ni < n; ++ni) {
            int32_t accumulator = 0;
            for (int64_t ki = 0; ki < k; ++ki) {
                accumulator +=
                    static_cast<int32_t>(logical_lhs[mi * k + ki]) * static_cast<int32_t>(logical_rhs[ni * k + ki]);
            }
            accumulator += test_case.use_cols_sum ? cols_sum[ni] : 0;

            float real_value = static_cast<float>(accumulator) * dequant_multiplier[ni] + bias[ni];
            real_value       = std::clamp(real_value, kClipMin, kClipMax);
            int32_t quantized =
                static_cast<int32_t>(std::nearbyintf(real_value * kRequantMultiplier)) + kOutputZeroPoint;
            quantized = std::clamp<int32_t>(quantized, static_cast<int32_t>(numeric_limits_min<int8_t>()),
                                            static_cast<int32_t>(numeric_limits_max<int8_t>()));
            expected[output_index(mi, ni, nc)] = static_cast<int8_t>(quantized);
        }
    }

    spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4D.rows_sum                   = nullptr;
    epilogue.parameters.MMT4D.rows_sum_stride_0          = 0;
    epilogue.parameters.MMT4D.rows_sum_stride_1          = 0;
    epilogue.parameters.MMT4D.cols_sum                   = test_case.use_cols_sum ? packed_cols_sum.data() : nullptr;
    epilogue.parameters.MMT4D.cols_sum_stride_0          = kNb * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = packed_dequant_multiplier.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = kNb * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = 0;
    epilogue.parameters.MMT4DX4.rq_multiplier            = kRequantMultiplier;
    epilogue.parameters.MMT4DX4.output_zero_point        = kOutputZeroPoint;
    epilogue.parameters.AddBias.bias                     = packed_bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = kNb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1            = sizeof(float);
    epilogue.parameters.MinMaxClip.min_value             = numeric_limits_min<int8_t>();
    epilogue.parameters.MinMaxClip.max_value             = numeric_limits_max<int8_t>();
    epilogue.parameters.MinMaxClip.f_min_value           = kClipMin;
    epilogue.parameters.MinMaxClip.f_max_value           = kClipMax;

    const std::array<int64_t, 2> lhs_stride = { kc * kLhsTileBytes, kLhsTileBytes };
    const std::array<int64_t, 2> rhs_stride = { kc * kRhsTileBytes, kRhsTileBytes };
    const std::array<int64_t, 2> out_stride = { kMb * nc * kNb, nc * kNb };

    using Lhs        = ConstPackedPtr<int8_t, Tile2D<16, 16>>;
    using Rhs        = ConstPackedPtr<int4x2_t, Tile2D<16, 16>, RowMajor, alignof(int4x2_t), Axis::R>;
    using Out        = PackedPtr<int8_t, Tile2D<1, 1>>;
    auto ime2_func   = get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(ime2_core_info().arch_info.value, kEpilogue);
    auto scalar_func = get_spe_mmt4d_quantize_function_v2<Lhs, Rhs, Out>(SpineCoreInfo().arch_info.value, kEpilogue);
    ASSERT_TRUE(ime2_func);
    ASSERT_TRUE(scalar_func);

    std::vector<int8_t> ime2_out(out_size, kOutputSentinel);
    std::vector<int8_t> scalar_out(out_size, kOutputSentinel);
    scalar_func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, scalar_out.data(), 0, out_stride, m, n, k, 0, 0,
                &epilogue);
    ime2_func(lhs.data(), 0, lhs_stride, rhs.data(), 0, rhs_stride, ime2_out.data(), 0, out_stride, m, n, k, 0, 0,
              &epilogue);

    EXPECT_EQ(scalar_out, expected);
    EXPECT_EQ(ime2_out, expected);
    EXPECT_EQ(ime2_out, scalar_out);
}

class Ime2Mmt4dQuantizeX8X4Test : public ::testing::TestWithParam<X8X4Case> {};

TEST_P(Ime2Mmt4dQuantizeX8X4Test, MatchesIndependentExactReference) {
    run_x8x4_case(GetParam());
}

std::string x8x4_case_name(const ::testing::TestParamInfo<X8X4Case> & info) {
    const auto & test_case = info.param;
    return "M" + std::to_string(test_case.m) + "_N" + std::to_string(test_case.n) + "_K" + std::to_string(test_case.k) +
           (test_case.use_cols_sum ? "_ColsSum" : "_NoColsSum");
}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2Mmt4dQuantizeX8X4Test,
                         ::testing::Values(X8X4Case{ 1, 1, 1, true },
                                           X8X4Case{ 3, 5, 7, false },
                                           X8X4Case{ 16, 32, 16, true },
                                           X8X4Case{ 17, 33, 17, true },
                                           X8X4Case{ 5, 35, 33, true }),
                         x8x4_case_name);

}  // namespace
}  // namespace mlir::speir::spekernel::test
