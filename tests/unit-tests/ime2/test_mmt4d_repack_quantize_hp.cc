// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d_repack_quantize_hp.cc
 * @brief IME2 high-precision repack quantized MMT4D test suite.
 *
 * Tests the MMT4D repack with high-precision quantized epilogue for the IME2 accelerator. Covers
 * HP (high-precision) epilogue types including ADD_BIAS_MINMAXCLIP_REQUANT and
 * ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT, with int8 and float16 outputs.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          size_t epilogue_type,
          bool   has_bias>
class Ime2Mmt4dRepackQuantizeHpTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K;
        std::tie(M, N, K) = GetParam();

        using SCALE_TYPE = EpilogueScaleType<epilogue_type>;
        using BIAS_TYPE  = EpilogueBiasType<epilogue_type>;

        // Extract kernel block dimensions: mb=32, nb=32, kb=16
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
        std::vector<int32_t>    rows_sum = std::move(generateRandomNumbers<int32_t>(mc * mb));
        std::vector<int32_t>    cols_sum = std::move(generateRandomNumbers<int32_t>(nc * nb));
        std::vector<SCALE_TYPE> scale =
            std::move(generateRandomNumbers<SCALE_TYPE>((SCALE_TYPE) (-1.0 / 128), (SCALE_TYPE) (1.0 / 128), nc * nb));
        std::vector<BIAS_TYPE> bias              = std::move(generateRandomNumbers<BIAS_TYPE>(nc * nb));
        std::vector<lhs_type>  lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type>  rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));

        std::vector<out_type> out_tensor_values(out_size, 0);
        std::vector<out_type> ref_tensor_values(out_size, 0);

        // Configure epilogue parameters
        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MMT4D.rows_sum                   = nullptr;
        epilogue.parameters.MMT4D.rows_sum_stride_0          = 0;
        epilogue.parameters.MMT4D.rows_sum_stride_1          = 0;
        epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
        epilogue.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
        epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int8_t);
        epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = 4;
        epilogue.parameters.InplaceAddOrMul.rhs_zero_point   = 4;
        epilogue.parameters.InplaceAddOrMul.rhs_scale        = 1.1f;
        epilogue.parameters.InplaceAddOrMul.out_zero_point   = 2;
        epilogue.parameters.InplaceAddOrMul.out_scale        = 1.2f;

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

        // Configure min/max clipping bounds
        epilogue.parameters.MinMaxClip.min_value   = static_cast<int32_t>(numeric_limits_min<out_type>());
        epilogue.parameters.MinMaxClip.max_value   = static_cast<int32_t>(numeric_limits_max<out_type>());
        epilogue.parameters.MinMaxClip.f_min_value = static_cast<float>(numeric_limits_min<_spe_fp16_>());
        epilogue.parameters.MinMaxClip.f_max_value = static_cast<float>(numeric_limits_max<_spe_fp16_>());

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
 * @brief Generate comprehensive test cases for high coverage with mb=32, nb=32, kb=16.
 *
 * Special considerations:
 * - M and N are multiples of 8 for the packed output tiles.
 * - Kernel block is 32x32x16, need to cover <, =, > block size
 *
 * Coverage strategy:
 * - Category 1: Small shapes with K < kb
 * - Category 2: M dimension variation around mb=32
 * - Category 3: N dimension variation around nb=32
 * - Category 4: K dimension variation around kb=16
 * - Category 5: K tails of 1, half a block, and one less than a block
 * - Category 6: 8x8 output tile boundaries
 * - Category 7: Multiple complete blocks
 * - Category 8: Large sizes for performance validation
 */
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime2_generate_mmt4d_repack_quantize_hp_cases() {
    // Kernel block dimensions: mb=32, nb=32, kb=16
    return {
        // ===== Category 1: Small shapes with K < kb =====
        { 8,   8,   8   }, // M<mb, N<nb, K<kb - aligned to 8
        { 8,   8,   7   },
        { 16,  32,  15  },

        // ===== Category 2: M dimension variation (mb=32) =====
        { 16,  32,  16  }, // M=mb/2, N=nb, K=kb
        { 24,  32,  16  }, // M<mb, N=nb, K=kb
        { 32,  32,  16  }, // M=mb, N=nb, K=kb (= = =)
        { 40,  32,  16  }, // M>mb, N=nb, K=kb
        { 64,  32,  16  }, // M=2xmb, N=nb, K=kb

        // ===== Category 3: N dimension variation (nb=32) =====
        { 32,  16,  16  }, // M=mb, N=nb/2, K=kb
        { 32,  24,  16  }, // M=mb, N<nb, K=kb
        { 32,  40,  16  }, // M=mb, N>nb, K=kb
        { 32,  64,  16  }, // M=mb, N=2xnb, K=kb

        // ===== Category 4: K dimension variation (kb=16) =====
        { 32,  32,  8   }, // M=mb, N=nb, K<kb
        { 32,  32,  15  }, // M=mb, N=nb, K=kb-1
        { 32,  32,  17  }, // M=mb, N=nb, K=kb+1
        { 32,  32,  32  }, // M=mb, N=nb, K=2xkb

        // ===== Category 5: Partial blocks with different remainders =====
        { 40,  40,  17  }, // K=kb+1
        { 48,  48,  24  }, // Remainder = half block (16, 16, 8)
        { 64,  64,  31  }, // K=2*kb-1

        // ===== Category 6: 8x8 packing edge cases =====
        { 8,   8,   16  },
        { 16,  16,  16  },
        { 16,  24,  16  },
        { 24,  40,  16  },
        { 32,  56,  16  },

        // ===== Category 7: Mixed combinations =====
        { 64,  64,  32  }, // All 2x block size
        { 128, 128, 64  }, // All 4x block size

        // ===== Category 8: Large sizes for performance validation =====
        { 256, 256, 128 },
        { 512, 512, 256 }
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_mmt4d_repack_quantize_hp_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

/**
 * @brief Macro to register test suites with different configurations.
 *
 * Test coverage matrix (6 suites):
 * - Bias: b0 (no), b1 (yes)
 * - Epilogue types: REQUANT, INPLACE_ADD_REQUANT
 * - Output types: int8_t, fp16
 */
#define REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(NAME, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, EPILOGUE, BIAS_NULL) \
    using Ime2Mmt4dRepackQuantizeHp_##NAME =                                                                          \
        Ime2Mmt4dRepackQuantizeHpTest<LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, EPILOGUE, BIAS_NULL>;               \
    TEST_P(Ime2Mmt4dRepackQuantizeHp_##NAME, _) {}                                                                    \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Mmt4dRepackQuantizeHp_##NAME,                                             \
                             ::testing::ValuesIn(ime2_generate_mmt4d_repack_quantize_hp_cases()),                     \
                             ime2_generate_mmt4d_repack_quantize_hp_cases_name);

// b0: No bias
REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_bias_clip_rq_b0,
                                       int8_t,
                                       int8_t,
                                       int8_t,
                                       spe_kernel_block_m32n32k16,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                       false);
REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_bias_clip_inplace_add_rq_b0,
                                       int8_t,
                                       int8_t,
                                       int8_t,
                                       spe_kernel_block_m32n32k16,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                       false);
REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(s8s8f16_m32n32k16_bias_clip_rq_b0,
                                       int8_t,
                                       int8_t,
                                       _spe_fp16_,
                                       spe_kernel_block_m32n32k16,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                       false);

// b1: With bias
REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_bias_clip_rq_b1,
                                       int8_t,
                                       int8_t,
                                       int8_t,
                                       spe_kernel_block_m32n32k16,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                       true);
REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(s8s8s8_m32n32k16_bias_clip_inplace_add_rq_b1,
                                       int8_t,
                                       int8_t,
                                       int8_t,
                                       spe_kernel_block_m32n32k16,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                                       true);
REGISTER_MMT4D_REPACK_QUANTIZE_HP_TEST(s8s8f16_m32n32k16_bias_clip_rq_b1,
                                       int8_t,
                                       int8_t,
                                       _spe_fp16_,
                                       spe_kernel_block_m32n32k16,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                       true);

}  // namespace test
}  // namespace mlir::speir::spekernel
