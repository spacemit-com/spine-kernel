// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d_quantize.cc
 * @brief IME2 quantized MMT4D test suite.
 *
 * Tests quantized MMT4D for IME2 with int8 inputs and int8/float16 outputs.
 * Covers per-channel requantization with bias, min/max clipping, and various
 * epilogue configurations. Validates against scalar reference.
 */

#include <algorithm>
#include <array>

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

TEST(Ime2Mmt4dQuantize, SinglePanelRequantHonorsRowCorrections) {
    using Block                    = spe_kernel_block_m16n32k16;
    constexpr int64_t           mb = Block::mb, nb = Block::nb, kb = Block::kb;
    std::array<int8_t, mb * kb> lhs{};
    std::array<int8_t, nb * kb> rhs{};
    std::array<int32_t, mb>     rows{ -kb, -2 * kb };
    std::array<int32_t, nb>     cols{};
    std::array<float, nb>       scale{}, bias{};
    std::fill_n(lhs.begin(), kb, 1);
    std::fill_n(lhs.begin() + kb, kb, 2);
    rhs.fill(1);
    scale.fill(1.f);
    bias.fill(1.f);

    // A unit RHS zero point cancels both dot products before the unit bias.
    // Both variants are eligible for the single-panel specialization.
    spe_epilogue_params_t<float> epilogue{};
    auto &                       p = epilogue.parameters;
    p.AddBias.bias                 = bias.data();
    p.MMT4D.cols_sum               = cols.data();
    p.ReQuantAndDeQuant.scale      = scale.data();
    p.ReQuantAndDeQuant.zero_point = 0;
    p.MinMaxClip.min_value         = -128;
    p.MinMaxClip.max_value         = 127;
    for (bool corrected : { false, true }) {
        SCOPED_TRACE(corrected);
        std::array<int8_t, mb * nb> output{};
        p.MMT4D.rows_sum = corrected ? rows.data() : nullptr;
        ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, Block, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            lhs.data(), 0, { mb * kb, mb * kb }, rhs.data(), 0, { nb * kb, nb * kb }, output.data(), 0, { mb * nb, nb },
            2, 1, kb, 0, 0, &epilogue);
        EXPECT_EQ(output[0], corrected ? 1 : kb + 1);
        EXPECT_EQ(output[nb], corrected ? 1 : 2 * kb + 1);
    }
}

TEST(Ime2Mmt4dQuantize, SinglePanelEmptyOutputDoesNotReadOperands) {
    using Block = spe_kernel_block_m16n32k16;
    for (const int64_t m : { 0, 1 }) {
        ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, Block, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            nullptr, 0, {}, nullptr, 0, {}, nullptr, 0, {}, m, 1 - m, Block::kb, 0, 0, nullptr);
    }
}

TEST(Ime2Mmt4dQuantize, SinglePanelBroadcastsCorrectionsAcrossPartialTiles) {
    using Block                           = spe_kernel_block_m16n32k16;
    constexpr int64_t                  mb = Block::mb, nb = Block::nb, kb = Block::kb;
    constexpr int64_t                  m = mb + 3, n = nb + 5, pitch = n + 7;
    constexpr int64_t                  row_pitch = mb + 3;
    std::array<int8_t, 2 * mb * kb>    lhs{};
    std::array<int8_t, 2 * nb * kb>    rhs{};
    std::array<int32_t, 3 * row_pitch> rows{};
    std::array<int32_t, 3 * nb>        cols{};
    std::array<float, 3 * nb>          scale{}, bias{};
    // Nonzero metadata origins and a padded row stride distinguish a new M
    // block from the next N panel, which must reuse the first row correction.
    for (int64_t i = 0; i < m; ++i) {
        lhs[i * kb]                             = i % 3 - 1;
        rows[(1 + i / mb) * row_pitch + i % mb] = i - 9;
    }
    for (int64_t j = 0; j < n; ++j) {
        rhs[j * kb]   = j % 5 - 2;
        cols[nb + j]  = j - 18;
        scale[nb + j] = 1 + j % 2;
        bias[nb + j]  = j % 7;
    }
    spe_epilogue_params_t<float> epilogue{};
    auto &                       p     = epilogue.parameters;
    p.MMT4D.rows_sum_stride_0          = row_pitch * sizeof(int32_t);
    p.MMT4D.cols_sum                   = cols.data();
    p.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
    p.AddBias.bias                     = bias.data();
    p.AddBias.bias_stride_0            = nb * sizeof(float);
    p.ReQuantAndDeQuant.scale          = scale.data();
    p.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
    p.ReQuantAndDeQuant.zero_point     = 0;
    p.MinMaxClip.min_value             = -128;
    p.MinMaxClip.max_value             = 127;
    for (bool corrected : { false, true }) {
        SCOPED_TRACE(corrected);
        std::array<int8_t, m * pitch> output;
        output.fill(-99);
        p.MMT4D.rows_sum = corrected ? rows.data() : nullptr;
        ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, Block, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            lhs.data(), 0, { mb * kb, mb * kb }, rhs.data(), 0, { nb * kb, nb * kb }, output.data(), 0,
            { mb * pitch, pitch }, m, n, kb - 1, mb, nb, &epilogue);
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < pitch; ++j) {
                const auto acc = (i % 3 - 1) * (j % 5 - 2) + (j - 18) + (corrected ? i - 9 : 0);
                ASSERT_EQ(output[i * pitch + j], j < n ? acc * (1 + j % 2) + j % 7 : -99) << i << "," << j;
            }
        }
    }
}

/**
 * @brief Test fixture for IME2 MMT4D quantized matrix multiplication.
 *
 * This test validates the mmt4d_quantize kernel for IME2 architecture with:
 * - Fixed kernel block size: mb=16, nb=32, kb=16
 * - Multiple data type combinations (s8s8s8, u8u8u8, s8s8s32, s8s8f32)
 * - Various epilogue configurations (requant, dequant, bias, none)
 *
 * The test compares IME2 implementation against scalar reference implementation.
 */
template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type,
          bool   has_row_sum,
          bool   has_bias>
class Ime2Mmt4dQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K;
        std::tie(M, N, K) = GetParam();

        using BIAS_SCALE_TYPE = EpilogueScaleType<epilogue_type>;

        // Extract kernel block dimensions: mb=16, nb=32, kb=16
        int64_t mb = kernel_block::mb;
        int64_t nb = kernel_block::nb;
        int64_t kb = kernel_block::kb;

        // Calculate tiling dimensions
        int64_t kc = std::ceil(static_cast<double>(K) / kb);
        int64_t mc = std::ceil(static_cast<double>(M) / mb);
        int64_t nc = std::ceil(static_cast<double>(N) / nb);

        int64_t lhs_offset = 0;
        int64_t rhs_offset = 0;
        int64_t out_offset = 0;

        // Calculate tensor sizes
        int64_t lhs_size = mc * mb * kc * kb;
        int64_t rhs_size = nc * nb * kc * kb;
        int64_t out_size = mc * mb * nc * nb;

        // Generate quantization scales
        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

        // Set zero points (currently fixed for stability)
        int32_t lhs_zero_point = 8;
        int32_t rhs_zero_point = 0;
        int32_t out_zero_point = 8;

        // Generate test data
        std::vector<int32_t>         rows_sum          = std::move(generateRandomNumbers<int32_t>(mc * mb));
        std::vector<int32_t>         cols_sum          = std::move(generateRandomNumbers<int32_t>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> scale             = std::move(generateRandomNumbers<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> bias              = std::move(generateRandomNumbers<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<lhs_type>        lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type>        rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));

        if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT) {
            std::fill(scale.begin(), scale.end(), static_cast<BIAS_SCALE_TYPE>(0.001f));
            out_scale = 1.25f;
        }

        if constexpr (std::is_same_v<out_type, _spe_fp16_> &&
                      epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            for (size_t i = 0; i < scale.size(); ++i) {
                scale[i] = static_cast<BIAS_SCALE_TYPE>(0.0005f + static_cast<float>(i % 8) * 0.0001f);
            }
        }

        std::vector<out_type> out_tensor_values(out_size, 0);
        std::vector<out_type> ref_tensor_values(out_size, 0);

        // Configure epilogue parameters
        spe_epilogue_params_t<float> epilogue;

        // Configure row sum (for asymmetric quantization)
        if constexpr (has_row_sum) {
            epilogue.parameters.MMT4D.rows_sum          = rows_sum.data();
            epilogue.parameters.MMT4D.rows_sum_stride_0 = mb * sizeof(int32_t);
            epilogue.parameters.MMT4D.rows_sum_stride_1 = sizeof(int32_t);
        } else {
            epilogue.parameters.MMT4D.rows_sum          = nullptr;
            epilogue.parameters.MMT4D.rows_sum_stride_0 = 0;
            epilogue.parameters.MMT4D.rows_sum_stride_1 = 0;
        }

        // Configure column sum and quantization parameters
        epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
        epilogue.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
        epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int32_t);
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = lhs_zero_point;
        epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.InplaceAddOrMul.rhs_zero_point   = 4;
        epilogue.parameters.InplaceAddOrMul.rhs_scale        = 1.1f;
        epilogue.parameters.InplaceAddOrMul.out_zero_point   = out_zero_point;
        epilogue.parameters.InplaceAddOrMul.out_scale        = out_scale;

        epilogue.parameters.FuseActivationQuant.out_zero_point = out_zero_point;
        epilogue.parameters.FuseActivationQuant.out_scale      = out_scale;
        epilogue.parameters.PReLU.alpha                        = 0.25f;

        // Configure bias addition
        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = reinterpret_cast<float *>(bias.data());
            epilogue.parameters.AddBias.bias_stride_0 = nb * sizeof(BIAS_SCALE_TYPE);
            epilogue.parameters.AddBias.bias_stride_1 = sizeof(BIAS_SCALE_TYPE);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
            epilogue.parameters.AddBias.bias_stride_1 = 0;
        }

        // Configure min/max clipping bounds
        epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(numeric_limits_min<out_type>());
        epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(numeric_limits_max<out_type>());
        if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT) {
            epilogue.parameters.MinMaxClip.f_min_value = -24.0f;
            epilogue.parameters.MinMaxClip.f_max_value = 24.0f;
        } else if constexpr (std::is_same_v<out_type, _spe_fp16_> &&
                             epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            epilogue.parameters.MinMaxClip.f_min_value = -128.0f;
            epilogue.parameters.MinMaxClip.f_max_value = 127.0f;
        } else {
            epilogue.parameters.MinMaxClip.f_min_value = numeric_limits_min<float>();
            epilogue.parameters.MinMaxClip.f_max_value = numeric_limits_max<float>();
        }

        // Configure tensor strides
        std::array<int64_t, 2> lhs_stride = { kc * mb * kb * sizeof(lhs_type), mb * kb * sizeof(lhs_type) };
        std::array<int64_t, 2> rhs_stride = { kc * nb * kb * sizeof(rhs_type), nb * kb * sizeof(rhs_type) };
        std::array<int64_t, 2> out_stride = { mb * nc * nb * sizeof(out_type), nc * nb * sizeof(out_type) };

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                      = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        auto self_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
            core_info_ime2.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
            blockwise_output, epilogue_type);

        auto ref_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
            core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
            blockwise_output, epilogue_type);

        // Execute reference and target implementations
        ref_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                 ref_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
        self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                  out_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);

        // Verify results match
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

/**
 * @brief Generate comprehensive test cases for high coverage with mb=16, nb=32, kb=16.
 *
 * Test case selection strategy covering all M/N/K vs mb/nb/kb combinations:
 *
 * Coverage matrix (M vs mb, N vs nb, K vs kb):
 * - All dimensions less than block size (< < <)
 * - Single dimension equals block size (= < <, < = <, < < =)
 * - Single dimension greater than block size (> < <, < > <, < < >)
 * - Two dimensions equal block size (= = <, = < =, < = =)
 * - All dimensions equal block size (= = =)
 * - Partial blocks: remainder = 1, half, block-1
 * - Multiple blocks: 2x block size
 * - Cross-dimension edge cases
 */
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_mmt4d_quantize_cases() {
    // Kernel block dimensions: mb=16, nb=32, kb=16
    return {
        // ===== Category 1: All dimensions less than block size (< < <) =====
        { 1,  1,  1  }, // Minimum values
        { 8,  16, 8  }, // M<mb, N<nb, K<kb - typical small case
        { 15, 31, 15 }, // M=mb-1, N=nb-1, K=kb-1 - just below block size

        // ===== Category 2: Single dimension equals block size =====
        { 16, 8,  8  }, // M=mb, N<nb, K<kb (= < <)
        { 8,  32, 8  }, // M<mb, N=nb, K<kb (< = <)
        { 8,  16, 16 }, // M<mb, N<nb, K=kb (< < =)

        // ===== Category 3: Single dimension greater than block size (2x) =====
        { 32, 8,  8  }, // M>mb (2x), N<nb, K<kb (> < <)
        { 8,  64, 8  }, // M<mb, N>nb (2x), K<kb (< > <)
        { 8,  16, 32 }, // M<mb, N<nb, K>kb (2x) (< < >)

        // ===== Category 4: Two dimensions equal block size =====
        { 16, 32, 8  }, // M=mb, N=nb, K<kb (= = <)
        { 16, 8,  16 }, // M=mb, N<nb, K=kb (= < =)
        { 8,  32, 16 }, // M<mb, N=nb, K=kb (< = =)

        // ===== Category 5: All dimensions equal block size (= = =) =====
        { 16, 32, 16 }, // M=mb, N=nb, K=kb - exact match

        // ===== Category 6: Partial blocks with different remainders =====
        { 17, 33, 17 }, // Remainder = 1 for all dimensions
        { 24, 48, 24 }, // Remainder = half block (8, 16, 8)
        { 31, 63, 31 }, // Remainder = block-1 (15, 31, 15)

        // ===== Category 7: Mixed partial/exact/multiple blocks =====
        { 32, 32, 16 }, // M>mb (2x), N=nb, K=kb (> = =)
        { 16, 64, 16 }, // M=mb, N>nb (2x), K=kb (= > =)
        { 16, 32, 32 }, // M=mb, N=nb, K>kb (2x) (= = >)

        // ===== Category 8: Cross-dimension edge cases =====
        { 1,  32, 16 }, // M=min, N=nb, K=kb
        { 16, 1,  16 }, // M=mb, N=min, K=kb
        { 16, 32, 1  }, // M=mb, N=nb, K=min
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_mmt4d_quantize_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test coverage matrix (27 suites):
 * - Row sum: r0 (no), r1 (yes)
 * - Bias: b0 (no), b1 (yes)
 * - Data types: s8s8s8, u8u8u8, s8s8s32, s8s8f32, s8s8f16
 * - Epilogue types: REQUANT, PReLU_REQUANT, INPLACE_ADD_REQUANT, DEQUANT, NONE
 */
#define REGISTER_MMT4D_QUANTIZE_TEST(NAME, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE,       \
                                     ROWSUM_NULL, BIAS_NULL)                                                      \
    using Ime2Mmt4dQuantize_##NAME = Ime2Mmt4dQuantizeTest<LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, \
                                                           EPILOGUE, ROWSUM_NULL, BIAS_NULL>;                     \
    TEST_P(Ime2Mmt4dQuantize_##NAME, _) {}                                                                        \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Mmt4dQuantize_##NAME,                                                 \
                             ::testing::ValuesIn(ime2_generate_mmt4d_quantize_cases()),                           \
                             ime2_generate_mmt4d_quantize_cases_name);

// r0_b0: no row sum, no bias
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_inplace_add_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             false,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n32k16_bias_clip_rq_r0_b0,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n32k16_none_r0_b0,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_NONE,
                             false,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m16n32k16_bias_clip_dq_r0_b0,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m16n32k16_bias_clip_dq_r0_b0,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             false);

// r0_b1: no row sum, with bias
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_prelu_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT,
                             false,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_inplace_add_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             false,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n32k16_bias_clip_rq_r0_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n32k16_none_r0_b1,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_NONE,
                             false,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m16n32k16_bias_clip_dq_r0_b1,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m16n32k16_bias_clip_dq_r0_b1,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             true);

// r1_b1: with row sum, with bias
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_prelu_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT,
                             true,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_inplace_add_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             true,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n32k16_bias_clip_rq_r1_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n32k16_none_r1_b1,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_NONE,
                             true,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m16n32k16_bias_clip_dq_r1_b1,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             true);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m16n32k16_bias_clip_dq_r1_b1,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             true);

// r1_b0: with row sum, no bias
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r1_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_inplace_add_clip_rq_r1_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             true,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n32k16_bias_clip_rq_r1_b0,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n32k16_none_r1_b0,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_NONE,
                             true,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m16n32k16_bias_clip_dq_r1_b0,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             false);
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m16n32k16_bias_clip_dq_r1_b0,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             false);

// Swish activation tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_swish_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n32k16,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT,
                             false,
                             true);
}  // namespace test
}  // namespace mlir::speir::spekernel
