// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d.cc
 * @brief IME2 MMT4D matrix multiplication test suite.
 *
 * Tests the MMT4D (tiled matrix-matrix transpose multiplication) kernel for the
 * IME2 accelerator with float32 and float16 types. Covers various M, N, K
 * dimensions including sub-block, exact-block, and multi-block cases. Compares
 * IME2 output against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 MMT4D matrix multiplication.
 *
 * This test validates the mmt4d kernel for IME2 architecture with:
 * - Fixed kernel block size: mb=16, nb=32, kb=8
 * - VLENB=128 (vector register length in bytes)
 * - FP16 input/output types (f16f16f16)
 * - Various epilogue configurations (bias, min/max clip, mulscalar, none)
 *
 * The test compares IME2 implementation against scalar reference implementation.
 * Note: Requires __riscv_vlenb() == 128, otherwise test is skipped.
 */
template <int64_t vlenb,
          typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type,
          bool   has_bias>
class Ime2Mmt4dTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K;
        std::tie(M, N, K) = GetParam();

        using BIAS_TYPE = EpilogueBiasType<epilogue_type>;

        // Extract kernel block dimensions: mb=16, nb=32, kb=8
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

        // Generate quantization scales (for random data generation)
        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

        // Set zero points (currently fixed for stability)
        uint8_t lhs_zero_point = 0;
        uint8_t rhs_zero_point = 0;
        uint8_t out_zero_point = 0;

        // Generate test data
        std::vector<BIAS_TYPE> bias              = std::move(generateRandomNumbers<BIAS_TYPE>(nc * nb));
        std::vector<lhs_type>  lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type>  rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));
        std::vector<out_type>  out_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        std::vector<out_type>  ref_tensor_values = out_tensor_values;

        // Configure epilogue parameters
        spe_epilogue_params_t<float> epilogue;

        // Configure bias addition
        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = reinterpret_cast<float *>(bias.data());
            epilogue.parameters.AddBias.bias_stride_0 = nb * sizeof(BIAS_TYPE);
            epilogue.parameters.AddBias.bias_stride_1 = sizeof(BIAS_TYPE);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
            epilogue.parameters.AddBias.bias_stride_1 = 0;
        }
        epilogue.parameters.MulScalar.mul_scalar = 1.2f;
        epilogue.parameters.LeakyRelu.alpha      = 0.25f;
        epilogue.parameters.PReLU.alpha          = 0.25f;

        // Configure min/max clipping bounds
        epilogue.parameters.MinMaxClip.f_min_value = static_cast<float>(numeric_limits_min<float>());
        epilogue.parameters.MinMaxClip.f_max_value = static_cast<float>(numeric_limits_max<float>());

        // Configure tensor strides
        std::array<int64_t, 2> lhs_stride = { kc * mb * kb * sizeof(lhs_type), mb * kb * sizeof(lhs_type) };
        std::array<int64_t, 2> rhs_stride = { kc * nb * kb * sizeof(rhs_type), nb * kb * sizeof(rhs_type) };
        std::array<int64_t, 2> out_stride = { mb * nc * nb * sizeof(out_type), nc * nb * sizeof(out_type) };

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                      = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_ime2.arch_info.fields.vector_info              = __riscv_vsetvl_e8m1(1024);
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Skip test if VLENB doesn't match
        if (__riscv_vlenb() == vlenb) {
            // Get kernel functions
            auto self_func = mlir::speir::spekernel::get_spe_mmt4d_function(
                core_info_ime2.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
                blockwise_output, epilogue_type);

            auto ref_func = mlir::speir::spekernel::get_spe_mmt4d_function(
                core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
                blockwise_output, epilogue_type);

            ASSERT_NE(self_func, nullptr);
            ASSERT_NE(ref_func, nullptr);

            // Execute reference and target implementations
            ref_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                     ref_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
            self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset,
                      rhs_stride, out_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);

            // Verify results match
            CheckValue(out_tensor_values, ref_tensor_values);
        } else {
            GTEST_SKIP() << "__riscv_vlenb() = " << __riscv_vlenb() << ", expected " << vlenb << "\n";
        }
    }
};

/**
 * @brief Generate comprehensive test cases for high coverage with mb=16, nb=32, kb=8.
 *
 * Coverage strategy covering all M/N/K vs mb/nb/kb combinations:
 * - Category 1: All dimensions less than block size (< < <)
 * - Category 2: Single dimension equals block size (= < <, < = <, < < =)
 * - Category 3: Single dimension greater than block size (> < <, < > <, < < >)
 * - Category 4: Two dimensions equal block size (= = <, = < =, < = =)
 * - Category 5: All dimensions equal block size (= = =)
 * - Category 6: Partial blocks (remainder = 1, half, block-1)
 * - Category 7: Large sizes for performance validation
 */
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_mmt4d_cases() {
    // Kernel block dimensions: mb=16, nb=32, kb=8
    return {
        // ===== Category 1: All dimensions less than block size (< < <) =====
        { 1,   1,   1   }, // Minimum values
        { 4,   16,  4   }, // M<mb, N<nb, K<kb
        { 8,   16,  7   }, // M=mb/2, N<nb, K<kb
        { 15,  31,  7   }, // Just below block size (mb-1, nb-1, kb-1)

        // ===== Category 2: Single dimension equals block size =====
        { 16,  8,   4   }, // M=mb, N<nb, K<kb (= < <)
        { 8,   32,  4   }, // M<mb, N=nb, K<kb (< = <)
        { 8,   8,   8   }, // M<mb, N<nb, K=kb (< < =)

        // ===== Category 3: Single dimension greater than block size (2x) =====
        { 32,  8,   4   }, // M>mb (2x), N<nb, K<kb (> < <)
        { 8,   64,  4   }, // M<mb, N>nb (2x), K<kb (< > <)
        { 8,   8,   16  }, // M<mb, N<nb, K>kb (2x) (< < >)

        // ===== Category 4: Two dimensions equal block size =====
        { 16,  32,  4   }, // M=mb, N=nb, K<kb (= = <)
        { 16,  8,   8   }, // M=mb, N<nb, K=kb (= < =)
        { 8,   32,  8   }, // M<mb, N=nb, K=kb (< = =)

        // ===== Category 5: All dimensions equal block size (= = =) =====
        { 16,  32,  8   }, // M=mb, N=nb, K=kb - exact match

        // ===== Category 6: Partial blocks with different remainders =====
        { 17,  33,  9   }, // Remainder = 1 for all dimensions
        { 24,  48,  12  }, // Remainder = half block (8, 16, 4)
        { 31,  63,  15  }, // Remainder = block-1 (15, 31, 7)

        // ===== Category 7: Large sizes for performance validation =====
        { 64,  64,  32  },
        { 128, 128, 64  },
        { 512, 512, 256 }
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_mmt4d_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test coverage matrix (14 suites - 7 epilogue types x 2 bias modes):
 * - Bias: b0 (no), b1 (yes)
 * - Epilogue types: ADD_BIAS_MINMAXCLIP, ADD_BIAS_PRELU_MINMAXCLIP,
 *                   ADD_BIAS_LEAKYRELU_MINMAXCLIP, HP_ADD_BIAS_MINMAXCLIP, NONE,
 *                   ADD_BIAS_MINMAXCLIP_INPLACE_ADD, MULSCALAR
 * - VLENB: 128
 * - Data type: f16f16f16
 */
#define REGISTER_MMT4D_TEST(NAME, VLENB, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE, HAS_BIAS) \
    using Ime2Mmt4d_##NAME =                                                                                        \
        Ime2Mmt4dTest<VLENB, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE, HAS_BIAS>;            \
    TEST_P(Ime2Mmt4d_##NAME, _) {}                                                                                  \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Mmt4d_##NAME, ::testing::ValuesIn(ime2_generate_mmt4d_cases()),         \
                             ime2_generate_mmt4d_cases_name);

#define REGISTER_MMT4D_F16_TEST(NAME, EPILOGUE, HAS_BIAS)                                                           \
    REGISTER_MMT4D_TEST(NAME,                                                                                       \
                        128,                                                                                        \
                        _spe_fp16_, _spe_fp16_, _spe_fp16_,                                                         \
                        spe_kernel_block_m16n32k8,                                                                  \
                        false,                                                                                      \
                        EPILOGUE,                                                                                   \
                        HAS_BIAS)

// b0: No bias
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_clip_b0, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, false);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_prelu_clip_b0, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP, false);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_leakyrelu_clip_b0, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP, false);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_hp_bias_clip_b0, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP, false);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_none_b0, EPILOGUE_TYPE_NONE, false);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_clip_inplace_add_b0, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD, false);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_mulscalar_b0, EPILOGUE_TYPE_MULSCALAR, false);

// b1: With bias
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_clip_b1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, true);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_prelu_clip_b1, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP, true);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_leakyrelu_clip_b1, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP, true);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_hp_bias_clip_b1, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP, true);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_none_b1, EPILOGUE_TYPE_NONE, true);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_bias_clip_inplace_add_b1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD, true);
REGISTER_MMT4D_F16_TEST(f16f16f16_m16n32k8_mulscalar_b1, EPILOGUE_TYPE_MULSCALAR, true);

}  // namespace test
}  // namespace mlir::speir::spekernel
