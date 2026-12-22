// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d_quantize_hp.cc
 * @brief IME2 high-precision quantized MMT4D test suite.
 *
 * Tests high-precision quantized MMT4D for IME2 with additional inplace
 * add/requantize epilogue types. Validates int8 and float16 outputs with bias
 * and min/max clipping against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename  lhs_type,
          typename  rhs_type,
          typename  out_type,
          typename  kernel_block,
          bool      blockwise_output,
          size_t    epilogue_type,
          bool      has_row_sum,
          bool      has_bias>
class Ime2Mmt4dQuantizeHpTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K;
        std::tie(M, N, K) = GetParam();

        using BIAS_SCALE_TYPE = EpilogueScaleType<epilogue_type>;

        // Extract kernel block dimensions: mb=32, nb=32, kb=16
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
        int64_t out_size = M * N;

        // Generate quantization scales
        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

        // Generate test data
        std::vector<int32_t>         rows_sum          = std::move(generateRandomNumbersHP<int32_t>(mc * mb));
        std::vector<int32_t>         cols_sum          = std::move(generateRandomNumbersHP<int32_t>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> scale             = std::move(generateRandomNumbersHP<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> bias              = std::move(generateRandomNumbersHP<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<lhs_type>        lhs_tensor_values = std::move(generateRandomNumbersHP<lhs_type>(lhs_size));
        std::vector<rhs_type>        rhs_tensor_values = std::move(generateRandomNumbersHP<rhs_type>(rhs_size));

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
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = 1;
        epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(BIAS_SCALE_TYPE);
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
        epilogue.parameters.MinMaxClip.f_min_value = numeric_limits_min<float>();
        epilogue.parameters.MinMaxClip.f_max_value = numeric_limits_max<float>();

        // Configure tensor strides
        std::array<int64_t, 2> lhs_stride = { kc * mb * kb * sizeof(lhs_type), mb * kb * sizeof(lhs_type) };
        std::array<int64_t, 2> rhs_stride = { kc * nb * kb * sizeof(rhs_type), nb * kb * sizeof(rhs_type) };
        std::array<int64_t, 2> out_stride = { mb * N * sizeof(out_type), N * sizeof(out_type) };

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
 * @brief Generate comprehensive test cases for high coverage with mb=32, nb=32, kb=16.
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
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_mmt4d_quantize_hp_cases() {
    // Kernel block dimensions: mb=32, nb=32, kb=16
    return {
        // ===== Category 1: All dimensions less than block size (< < <) =====
        { 1,  1,  1  }, // Minimum values
        { 16, 16, 8  }, // M<mb, N<nb, K<kb - typical small case
        { 31, 31, 15 }, // M=mb-1, N=nb-1, K=kb-1 - just below block size

        // ===== Category 2: Single dimension equals block size =====
        { 32, 16, 8  }, // M=mb, N<nb, K<kb (= < <)
        { 16, 32, 8  }, // M<mb, N=nb, K<kb (< = <)
        { 16, 16, 16 }, // M<mb, N<nb, K=kb (< < =)

        // ===== Category 3: Single dimension greater than block size (2x) =====
        { 64, 16, 8  }, // M>mb (2x), N<nb, K<kb (> < <)
        { 16, 64, 8  }, // M<mb, N>nb (2x), K<kb (< > <)
        { 16, 16, 32 }, // M<mb, N<nb, K>kb (2x) (< < >)

        // ===== Category 4: Two dimensions equal block size =====
        { 32, 32, 8  }, // M=mb, N=nb, K<kb (= = <)
        { 32, 16, 16 }, // M=mb, N<nb, K=kb (= < =)
        { 16, 32, 16 }, // M<mb, N=nb, K=kb (< = =)

        // ===== Category 5: All dimensions equal block size (= = =) =====
        { 32, 32, 16 }, // M=mb, N=nb, K=kb - exact match

        // ===== Category 6: Partial blocks with different remainders =====
        { 33, 33, 17 }, // Remainder = 1 for all dimensions
        { 48, 48, 24 }, // Remainder = half block (16, 16, 8)
        { 63, 63, 31 }, // Remainder = block-1 (31, 31, 15)

        // ===== Category 7: Mixed partial/exact/multiple blocks =====
        { 64, 32, 16 }, // M>mb (2x), N=nb, K=kb (> = =)
        { 32, 64, 16 }, // M=mb, N>nb (2x), K=kb (= > =)
        { 32, 32, 32 }, // M=mb, N=nb, K>kb (2x) (= = >)
        { 64, 64, 32 }, // M=2xmb, N=2xnb, K=2xkb - all 2x

        // ===== Category 8: Cross-dimension edge cases =====
        { 1,  32, 16 }, // M=min, N=nb, K=kb
        { 32, 1,  16 }, // M=mb, N=min, K=kb
        { 32, 32, 1  }, // M=mb, N=nb, K=min
        { 64, 1,  1  }, // M>mb, N=min, K=min
        { 1,  64, 1  }, // M=min, N>nb, K=min
        { 1,  1,  32 }, // M=min, N=min, K>kb
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_mmt4d_quantize_hp_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test coverage matrix (4 suites):
 * - Suite 1: bias enabled, no row sum, standard requant epilogue (r0_b1)
 * - Suite 2: both bias and row sum enabled, standard requant epilogue (r1_b1)
 * - Suite 3: no bias, no row sum, inplace add requant epilogue (r0_b0)
 * - Suite 4: both enabled, inplace add requant epilogue (r1_b1)
 */
#define REGISTER_MMT4D_QUANTIZE_HP_TEST(NAME, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE,        \
                                        ROWSUM_NULL, BIAS_NULL)                                                       \
    using Ime2Mmt4dQuantizeHp_##NAME = Ime2Mmt4dQuantizeHpTest<LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, \
                                                               EPILOGUE, ROWSUM_NULL, BIAS_NULL>;                     \
    TEST_P(Ime2Mmt4dQuantizeHp_##NAME, _) {}                                                                          \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Mmt4dQuantizeHp_##NAME,                                                   \
                             ::testing::ValuesIn(ime2_generate_mmt4d_quantize_hp_cases()),                            \
                             ime2_generate_mmt4d_quantize_hp_cases_name);

// Suite 1: Bias enabled, no row sum, standard requantization epilogue
REGISTER_MMT4D_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_bias_rq_r0_b1,
                                int8_t,
                                int8_t,
                                int8_t,
                                spe_kernel_block_m32n32k16,
                                false,
                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                false,
                                true);

// Suite 2: Both bias and row sum enabled, standard requantization epilogue
REGISTER_MMT4D_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_bias_rq_r1_b1,
                                int8_t,
                                int8_t,
                                int8_t,
                                spe_kernel_block_m32n32k16,
                                false,
                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                true,
                                true);

// Suite 3: No bias, no row sum, inplace add requantization epilogue
REGISTER_MMT4D_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_inplace_rq_r0_b0,
                                int8_t,
                                int8_t,
                                int8_t,
                                spe_kernel_block_m32n32k16,
                                false,
                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                false,
                                false);

// Suite 4: Both bias and row sum enabled, inplace add requantization epilogue
REGISTER_MMT4D_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_inplace_rq_r1_b1,
                                int8_t,
                                int8_t,
                                int8_t,
                                spe_kernel_block_m32n32k16,
                                false,
                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                true,
                                true);

}  // namespace test
}  // namespace mlir::speir::spekernel
