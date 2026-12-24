// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d_transb.cc
 * @brief RVV MMT4D with transposed B matrix test suite.
 *
 * Tests matrix multiplication in tiled MMT4D format where the right-hand side
 * is transposed. Validates float32 output against scalar reference.
 */

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <int64_t vlenb,
          typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type,
          bool   has_bias>
class RvvMmt4dTransbTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K;
        std::tie(M, N, K) = GetParam();

        using BIAS_TYPE = EpilogueBiasType<epilogue_type>;

        int64_t kb         = kernel_block::kb;
        int64_t mb         = kernel_block::mb;
        int64_t nb         = kernel_block::nb;
        int64_t kc         = std::ceil(static_cast<double>(K) / kb);
        int64_t mc         = std::ceil(static_cast<double>(M) / mb);
        int64_t nc         = std::ceil(static_cast<double>(N) / nb);
        int64_t lhs_offset = 0;
        int64_t rhs_offset = 0;
        int64_t out_offset = 0;
        int64_t lhs_size   = mc * mb * kc * kb;
        int64_t rhs_size   = nc * nb * kc * kb;
        int64_t out_size   = mc * mb * nc * nb;

        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

#if 1
        std::vector<BIAS_TYPE> bias              = std::move(generateRandomNumbers<BIAS_TYPE>(nc * nb));
        std::vector<lhs_type>  lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type>  rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));
#else
        std::vector<BIAS_TYPE> bias(nc * nb, BIAS_TYPE(0));
        std::vector<lhs_type>  lhs_tensor_values(lhs_size, lhs_type(1));
        std::vector<rhs_type>  rhs_tensor_values(rhs_size, rhs_type(1));
#endif

        std::vector<out_type> out_tensor_values(out_size, 0);
        std::vector<out_type> ref_tensor_values(out_size, 0);

        spe_epilogue_params_t<float> epilogue{};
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

        epilogue.parameters.MinMaxClip.f_min_value = static_cast<float>(numeric_limits_min<float>());
        epilogue.parameters.MinMaxClip.f_max_value = static_cast<float>(numeric_limits_max<float>());
        std::array<int64_t, 2> lhs_stride          = { kc * mb * kb * sizeof(lhs_type), mb * kb * sizeof(lhs_type) };
        std::array<int64_t, 2> rhs_stride          = { kc * nb * kb * sizeof(rhs_type), nb * kb * sizeof(rhs_type) };
        std::array<int64_t, 2> out_stride;
        if constexpr (blockwise_output) {
            out_stride[0] = mb * nc * nb * sizeof(out_type);
            out_stride[1] = mb * nb * sizeof(out_type);

        } else {
            out_stride[0] = mb * nc * nb * sizeof(out_type);
            out_stride[1] = nc * nb * sizeof(out_type);
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vsetvl_e8m1(1024);
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        if (__riscv_vlenb() == vlenb) {
            using Lhs = ConstPackedPtr<lhs_type, Tile2D<kernel_block::mb, kernel_block::kb>>;
            using Rhs = ConstPackedPtr<rhs_type, Tile2D_T<kernel_block::nb, kernel_block::kb>>;
            using Out =
                std::conditional_t<blockwise_output, PackedPtr<out_type, Tile2D<kernel_block::mb, kernel_block::nb>>,
                                   PackedPtr<out_type, Tile2D<1, 1>>>;
            auto self_func = mlir::speir::spekernel::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(
                core_info_rvv.arch_info.value, epilogue_type);

            auto ref_func = mlir::speir::spekernel::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(
                core_info_scalar.arch_info.value, epilogue_type);
            ASSERT_NE(self_func, nullptr);
            ASSERT_NE(ref_func, nullptr);
            ref_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                     ref_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
            self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset,
                      rhs_stride, out_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
            CheckValue(out_tensor_values, ref_tensor_values);
        } else {
            GTEST_SKIP() << "__riscv_vlenb() must equal vlenb!\n";
        }
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t>> rvv_generate_mmt4d_transb_cases() {
    return {
        // Category 1: Small sizes
        { 1,   1,   1   },
        { 4,   8,   4   },
        { 8,   8,   8   },
        // Category 2: Block boundaries
        { 4,   16,  8   },
        { 8,   16,  8   },
        { 8,   32,  8   },
        // Category 3: Block+1 (partial)
        { 5,   17,  9   },
        { 9,   33,  9   },
        // Category 4: 2x block
        { 8,   32,  16  },
        { 16,  64,  16  },
        // Category 5: Large
        { 32,  128, 32  },
        { 64,  256, 64  },
        { 128, 512, 128 },
        // Category 6: Cross-boundary
        { 4,   32,  8   },
        { 8,   16,  32  },
        { 16,  32,  8   },
    };
}

std::string rvv_generate_mmt4d_transb_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

#define REGISTER_MMT4D_TRANSB_TEST(NAME, VLENB, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE,       \
                                   BIAS_NULL)                                                                          \
    using RvvMmt4dTransb_##NAME =                                                                                      \
        RvvMmt4dTransbTest<VLENB, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE, BIAS_NULL>;         \
    TEST_P(RvvMmt4dTransb_##NAME, _) {}                                                                                \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvMmt4dTransb_##NAME, ::testing::ValuesIn(rvv_generate_mmt4d_transb_cases()), \
                             rvv_generate_mmt4d_transb_cases_name);

// f16f16f16 - m8n16k8 - aligned/exact - ADD_BIAS_MINMAXCLIP (b0/b1)
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m8n16k8_aligned_bias_clip_b0,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m8n16k8,
                           true,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m8n16k8_exact_bias_clip_b0,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m8n16k8_aligned_bias_clip_b1,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m8n16k8,
                           true,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           true);
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m8n16k8_exact_bias_clip_b1,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           true);

// f16f16f16 - m4n16k8 - aligned/exact - ADD_BIAS_MINMAXCLIP (b0/b1)
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m4n16k8_aligned_bias_clip_b0,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m4n16k8,
                           true,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m4n16k8_exact_bias_clip_b0,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m4n16k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f16f16f16_m8n16k8_exact_mulscalar,
                           32,
                           _spe_fp16_,
                           _spe_fp16_,
                           _spe_fp16_,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_MULSCALAR,
                           false);

// f32f32f32 - m8n16k8 - aligned/exact - ADD_BIAS_MINMAXCLIP (b0/b1)
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n16k8_aligned_bias_clip_b0,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n16k8,
                           true,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n16k8_exact_bias_clip_b0,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n16k8_aligned_bias_clip_b1,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n16k8,
                           true,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           true);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n16k8_exact_bias_clip_b1,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           true);

// f32f32f32 - m4n16k8 - aligned/exact - ADD_BIAS_MINMAXCLIP (b0)
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m4n16k8_aligned_bias_clip_b0,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m4n16k8,
                           true,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m4n16k8_exact_bias_clip_b0,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m4n16k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);

// f32f32f32 - m8n32k8 - exact - ADD_BIAS_MINMAXCLIP (b0/b1), NONE, MULSCALAR
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n32k8_exact_bias_clip_b0,
                           128,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n32k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n32k8_exact_bias_clip_b1,
                           128,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n32k8,
                           false,
                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                           true);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n32k8_exact_none,
                           128,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n32k8,
                           false,
                           EPILOGUE_TYPE_NONE,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n16k8_exact_mulscalar,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_MULSCALAR,
                           false);
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n32k8_exact_mulscalar,
                           128,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n32k8,
                           false,
                           EPILOGUE_TYPE_MULSCALAR,
                           false);
// f32f32f32 - m8n16k8 - exact - NONE
REGISTER_MMT4D_TRANSB_TEST(f32f32f32_m8n16k8_exact_none,
                           32,
                           float,
                           float,
                           float,
                           spe_kernel_block_m8n16k8,
                           false,
                           EPILOGUE_TYPE_NONE,
                           false);

}  // namespace test
}  // namespace mlir::speir::spekernel
