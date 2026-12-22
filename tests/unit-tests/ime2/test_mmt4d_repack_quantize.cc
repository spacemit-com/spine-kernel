// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d_repack_quantize.cc
 * @brief IME2 repack quantized MMT4D test suite.
 *
 * Tests quantized MMT4D with output repacking for IME2. Covers per-channel
 * requantization with int8 output, bias addition, and min/max clipping.
 * Validates against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 MMT4D repack quantized matrix multiplication.
 *
 * This test validates the mmt4d_repack_quantize kernel for IME2 architecture with:
 * - Fixed kernel block size: mb=16, nb=32, kb=16
 * - Output repacking to 8x8 format (aligned to 8)
 * - Multiple data type combinations (s8s8s8, s8s8f32)
 * - Various epilogue configurations (requant, dequant, bias)
 *
 * The test compares IME2 implementation against scalar reference implementation.
 * Note: Output uses 8x8 packing, different from kernel block size 16x32.
 */
template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          size_t epilogue_type,
          bool   has_row_sum,
          bool   has_bias>
class Ime2Mmt4dRepackQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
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
        int64_t nk_div = nb / kb;
        int64_t kc     = std::ceil(static_cast<double>(K) / kb);
        int64_t mc     = std::ceil(static_cast<double>(M) / mb);
        int64_t nc     = std::ceil(static_cast<double>(N) / nb);

        int64_t lhs_offset = 0;
        int64_t rhs_offset = 0;
        int64_t out_offset = 0;

        // Calculate tensor sizes
        int64_t lhs_size = mc * mb * kc * kb;
        int64_t rhs_size = nc * nb * kc * kb;
        int64_t out_size = M * N;

        // Generate quantization scales
        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

        // Generate test data
        std::vector<int32_t>         rows_sum          = std::move(generateRandomNumbers<int32_t>(mc * mb));
        std::vector<int32_t>         cols_sum          = std::move(generateRandomNumbers<int32_t>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> scale             = std::move(generateRandomNumbers<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> bias              = std::move(generateRandomNumbers<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<lhs_type>        lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type>        rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));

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
        epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int8_t);
        epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = 4;
        epilogue.parameters.InplaceAddOrMul.rhs_zero_point   = 4;
        epilogue.parameters.InplaceAddOrMul.rhs_scale        = 1.1f;
        epilogue.parameters.InplaceAddOrMul.out_zero_point   = 2;
        epilogue.parameters.InplaceAddOrMul.out_scale        = 1.2f;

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
        epilogue.parameters.MinMaxClip.min_value   = static_cast<int32_t>(numeric_limits_min<out_type>());
        epilogue.parameters.MinMaxClip.max_value   = static_cast<int32_t>(numeric_limits_max<out_type>());
        epilogue.parameters.MinMaxClip.f_min_value = static_cast<int32_t>(numeric_limits_min<float>());
        epilogue.parameters.MinMaxClip.f_max_value = static_cast<int32_t>(numeric_limits_max<float>());

        // Configure tensor strides
        std::array<int64_t, 2> lhs_stride = { static_cast<int64_t>(kc * mb * kb * sizeof(lhs_type)),
                                              static_cast<int64_t>(mb * kb * sizeof(lhs_type)) };
        std::array<int64_t, 2> rhs_stride = { static_cast<int64_t>(kc * nb * kb * sizeof(rhs_type)),
                                              static_cast<int64_t>(nb * kb * sizeof(rhs_type)) };
        int64_t                nc_out     = N / 8;
        std::array<int64_t, 2> out_stride = { static_cast<int64_t>(nc_out * 8 * 8 * sizeof(out_type)),
                                              static_cast<int64_t>(8 * 8 * sizeof(out_type)) };

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                      = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        auto self_func = mlir::speir::spekernel::get_spe_mmt4d_repack_quantize_function(
            core_info_ime2.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
            epilogue_type);

        auto ref_func = mlir::speir::spekernel::get_spe_mmt4d_repack_quantize_function(
            core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
            epilogue_type);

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
 * Special considerations:
 * - M and N are multiples of 8 for the packed output tiles.
 * - Kernel block is 16x32x16, need to cover <, =, > block size
 *
 * Coverage strategy:
 * - Category 1: Small shapes with K < kb
 * - Category 2: Single dimension equals block size (= < <, < = <, < < =)
 * - Category 3: Single dimension greater than block size (> < <, < > <, < < >)
 * - Category 4: Two dimensions equal block size (= = <, = < =, < = =)
 * - Category 5: All dimensions equal block size (= = =)
 * - Category 6: K tails of 1, half a block, and one less than a block
 * - Category 7: 8x8 output tile boundaries
 * - Category 8: Large sizes for performance validation
 */
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_mmt4d_repack_quantize_cases() {
    // Kernel block dimensions: mb=16, nb=32, kb=16
    return {
        // ===== Category 1: Small shapes with K < kb =====
        { 8,   8,   8   }, // M<mb, N<nb, K<kb - aligned to 8
        { 8,   8,   7   },
        { 16,  32,  15  },

        // ===== Category 2: Single dimension equals block size =====
        { 16,  8,   8   }, // M=mb, N<nb, K<kb (= < <)
        { 8,   32,  8   }, // M<mb, N=nb, K<kb (< = <)
        { 8,   8,   16  }, // M<mb, N<nb, K=kb (< < =)

        // ===== Category 3: Single dimension greater than block size (2x) =====
        { 32,  8,   8   }, // M>mb (2x), N<nb, K<kb (> < <)
        { 8,   64,  8   }, // M<mb, N>nb (2x), K<kb (< > <)
        { 8,   8,   32  }, // M<mb, N<nb, K>kb (2x) (< < >)

        // ===== Category 4: Two dimensions equal block size =====
        { 16,  32,  8   }, // M=mb, N=nb, K<kb (= = <)
        { 16,  8,   16  }, // M=mb, N<nb, K=kb (= < =)
        { 8,   32,  16  }, // M<mb, N=nb, K=kb (< = =)

        // ===== Category 5: All dimensions equal block size (= = =) =====
        { 16,  32,  16  }, // M=mb, N=nb, K=kb - exact match

        // ===== Category 6: Partial blocks with different remainders =====
        { 24,  40,  17  }, // K=kb+1
        { 24,  48,  24  }, // Remainder = half block (8, 16, 8)
        { 32,  64,  31  }, // K=2*kb-1

        // ===== Category 7: 8x8 packing edge cases =====
        { 8,   16,  16  },
        { 16,  16,  16  },
        { 16,  24,  16  },
        { 24,  40,  16  },

        // ===== Category 8: Large sizes for performance validation =====
        { 64,  64,  32  },
        { 128, 128, 64  },
        { 512, 512, 256 }
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_mmt4d_repack_quantize_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test coverage matrix (12 suites):
 * - Row sum: r0 (no), r1 (yes)
 * - Bias: b0 (no), b1 (yes)
 * - Epilogue types: REQUANT, INPLACE_ADD_REQUANT, DEQUANT
 */
#define REGISTER_MMT4D_REPACK_QUANTIZE_TEST(NAME, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, EPILOGUE, ROWSUM_NULL, \
                                            BIAS_NULL)                                                               \
    using Ime2Mmt4dRepackQuantize_##NAME =                                                                           \
        Ime2Mmt4dRepackQuantizeTest<LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, EPILOGUE, ROWSUM_NULL, BIAS_NULL>;   \
    TEST_P(Ime2Mmt4dRepackQuantize_##NAME, _) {}                                                                     \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Mmt4dRepackQuantize_##NAME,                                              \
                             ::testing::ValuesIn(ime2_generate_mmt4d_repack_quantize_cases()),                       \
                             ime2_generate_mmt4d_repack_quantize_cases_name);

// r0_b0: No row sum, no bias
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_inplace_add_rq_r0_b0,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                    false,
                                    false);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r0_b0,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                    false,
                                    false);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8f32_m16n32k16_dq_bias_clip_r0_b0,
                                    int8_t,
                                    int8_t,
                                    float,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                    false,
                                    false);

// r0_b1: No row sum, with bias
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_inplace_add_rq_r0_b1,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                    false,
                                    true);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r0_b1,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                    false,
                                    true);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8f32_m16n32k16_dq_bias_clip_r0_b1,
                                    int8_t,
                                    int8_t,
                                    float,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                    false,
                                    true);

// r1_b1: With row sum, with bias
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_inplace_add_rq_r1_b1,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                    true,
                                    true);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r1_b1,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                    true,
                                    true);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8f32_m16n32k16_dq_bias_clip_r1_b1,
                                    int8_t,
                                    int8_t,
                                    float,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                    true,
                                    true);

// r1_b0: With row sum, no bias
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_inplace_add_rq_r1_b0,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                    true,
                                    false);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8s8_m16n32k16_bias_clip_rq_r1_b0,
                                    int8_t,
                                    int8_t,
                                    int8_t,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                    true,
                                    false);
REGISTER_MMT4D_REPACK_QUANTIZE_TEST(s8s8f32_m16n32k16_dq_bias_clip_r1_b0,
                                    int8_t,
                                    int8_t,
                                    float,
                                    spe_kernel_block_m16n32k16,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                    true,
                                    false);

}  // namespace test
}  // namespace mlir::speir::spekernel
