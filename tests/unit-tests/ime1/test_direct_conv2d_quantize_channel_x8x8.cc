// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_direct_conv2d_quantize_channel_x8x8.cc
 * @brief Unit tests for IME1 Direct Conv2D quantized channel operations (x8x8 packing)
 *
 * Coverage:
 * - Kernel sizes: 1x3, 1x5, 1x7, 1x11, 3x3, 5x5, 7x7
 * - Kernel blocks: m8n16k8, m8n8k8, m16n4k8, m16n8k8
 * - Output types: int8 (requant), float (dequant), fp16 (dequant), fp16 (hp_requant)
 * - Slide H: 1, 2
 * - Strides: {1,1}, {2,2}
 * - With/without bias for ALL configurations
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename feature_type,
          typename weight_type,
          typename out_type,
          typename kernel_block,
          size_t slide_h,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w,
          size_t epilogue_type,
          bool   has_bias>
class Ime1DirectConv2dQuantizeChannelTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, H, M, N, K;
        std::tie(B, H, M, N, K) = GetParam();

        int64_t mr = kernel_block::mb, nr = kernel_block::nb, kr = kernel_block::kb;

        int64_t b = B;
        int64_t h = H;

        int64_t m = M;
        int64_t n = N;
        int64_t k = K;

        int64_t m_start        = 0;
        int64_t n_start        = 0;
        int64_t feature_offset = 0;
        int64_t weight_offset  = 0;
        int64_t out_offset     = 0;

        int64_t mc = std::ceil(static_cast<double>(m) / mr);
        int64_t nc = std::ceil(static_cast<double>(n) / nr);
        int64_t kc = std::ceil(static_cast<double>(k) / kr);

        // Input rows needed: (h-1)*stride_h + kernel_h; width blocks must cover
        // (m*stride_w + kernel_w - 1) plus lookahead for sliding/stride-2 kernels.
        int64_t input_rows = std::max<int64_t>((h - 1) * stride_h + kernel_h, h + 2);
        int64_t input_mc   = std::max<int64_t>(
            mc + 1, static_cast<int64_t>(std::ceil(static_cast<double>(m * stride_w + kernel_w - 1) / mr)) + 1);
        int64_t feature_batch_stride = input_rows * input_mc * mr * kc * kr;

        int64_t oc_stride           = kc * kr * kernel_h * kernel_w;
        int64_t output_batch_stride = h * m * n;

        constexpr int64_t         kGuardElems = 64;
        const out_type            kSentinel   = static_cast<out_type>(42);
        std::vector<feature_type> feature = std::move(generateRandomNumbers<feature_type>(b * feature_batch_stride));
        std::vector<weight_type>  weight  = std::move(generateRandomNumbers<weight_type>(nc * nr * oc_stride));

        std::vector<out_type> out(b * output_batch_stride + kGuardElems, kSentinel);
        std::vector<out_type> out_ref(b * output_batch_stride + kGuardElems, kSentinel);

        std::array<int64_t, 4> feature_stride = { static_cast<int64_t>(input_rows * mr * input_mc * kr * kc *
                                                                       sizeof(feature_type)),
                                                  static_cast<int64_t>(mr * input_mc * kr * kc * sizeof(feature_type)),
                                                  static_cast<int64_t>(kc * kr * mr * sizeof(feature_type)),
                                                  static_cast<int64_t>(mr * kr * sizeof(feature_type)) };

        std::array<int64_t, 4> weight_stride = {
            static_cast<int64_t>(kr * kc * kernel_h * kernel_w * nr * sizeof(weight_type)),
            static_cast<int64_t>(kernel_h * kernel_w * nr * kr * sizeof(weight_type)),
            static_cast<int64_t>(kernel_w * nr * kr * sizeof(weight_type)),
            static_cast<int64_t>(nr * kr * sizeof(weight_type))
        };

        std::array<int64_t, 3> out_stride = { static_cast<int64_t>(h * m * n * sizeof(out_type)),
                                              static_cast<int64_t>(m * n * sizeof(out_type)),
                                              static_cast<int64_t>(n * sizeof(out_type)) };

        std::vector<int32_t> cols_sum =
            std::move(generateRandomNumbers((int32_t) TEST_INT32_MIN, (int32_t) TEST_INT32_MAX, nc * nr));

        using Scale                     = EpilogueScaleType<epilogue_type>;
        using Bias                      = EpilogueBiasType<epilogue_type>;
        const auto         scale_values = generateRandomNumbers(0.00125f, 0.5f, nc * nr);
        std::vector<Scale> scale(scale_values.begin(), scale_values.end());

        int32_t zero_point = 8;

        const auto        bias_values = generateRandomNumbers(-100.f, 100.f, nc * nr);
        std::vector<Bias> bias(bias_values.begin(), bias_values.end());

        spe_epilogue_params_t<float> epilogue{};
        epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
        epilogue.parameters.MMT4D.cols_sum_stride_0          = nr * sizeof(int32_t);
        epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nr * sizeof(Scale);
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = zero_point;
        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = reinterpret_cast<float *>(bias.data());
            epilogue.parameters.AddBias.bias_stride_0 = nr * sizeof(Bias);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
        }

        epilogue.parameters.MinMaxClip.min_value   = static_cast<int32_t>(numeric_limits_min<int8_t>());
        epilogue.parameters.MinMaxClip.max_value   = static_cast<int32_t>(numeric_limits_max<int8_t>());
        epilogue.parameters.MinMaxClip.f_min_value = -12000.5f;
        epilogue.parameters.MinMaxClip.f_max_value = 14000.25f;

        auto core_info_ime1                                        = SpineCoreInfo();
        core_info_ime1.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime1.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime1.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME1;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        using Feature  = ConstPackedPtr<feature_type, Tile2D<kernel_block::mb, kernel_block::kb>>;
        using Weight   = ConstPackedPtr<weight_type, Tile2D<kernel_block::nb, kernel_block::kb>>;
        using Output   = PackedPtr<out_type, Tile2D<1, 1>>;
        auto self_func = get_spe_direct_conv2d_quantize_function_v2<Feature, Weight, Output>(
            core_info_ime1.arch_info.value, slide_h, { kernel_h, kernel_w }, { stride_h, stride_w },
            { dilation_h, dilation_w }, epilogue_type);

        auto ref_func = get_spe_direct_conv2d_quantize_function_v2<Feature, Weight, Output>(
            core_info_scalar.arch_info.value, slide_h, { kernel_h, kernel_w }, { stride_h, stride_w },
            { dilation_h, dilation_w }, epilogue_type);
        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);
        using Entry = void (*)(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4),
                               MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4), MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 3),
                               int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *);
        ASSERT_NE(self_func.template target<Entry>(), nullptr);
        ASSERT_NE(ref_func.template target<Entry>(), nullptr);
        EXPECT_NE(*self_func.template target<Entry>(), *ref_func.template target<Entry>());
        ref_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                 out_ref.data(), out_offset, out_stride, b, h, m, n, k, m_start, n_start, &epilogue);
        self_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                  out.data(), out_offset, out_stride, b, h, m, n, k, m_start, n_start, &epilogue);
        CheckValue(out, out_ref);
        for (int64_t i = 0; i < kGuardElems; ++i) {
            ASSERT_EQ(static_cast<float>(out[b * output_batch_stride + i]), static_cast<float>(kSentinel))
                << "OOB write at guard index " << i;
        }
    }
};

/**
 * @brief Generate optimized test cases for Direct Conv2D quantized channel
 */
std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>>
ime1_generate_direct_conv2d_quantize_channel_cases() {
    return {
        // Group 1: H=1, M=1, varying N and K
        { 1, 1, 1,  8,  8  },
        { 1, 1, 1,  16, 16 },
        { 1, 1, 1,  32, 32 },
        { 1, 1, 1,  64, 32 },

        // Group 2: H=2, M=2, varying N and K
        { 1, 2, 2,  8,  16 },
        { 1, 2, 2,  16, 8  },
        { 1, 2, 2,  32, 16 },
        { 1, 2, 2,  64, 32 },

        // Group 3: H=7, M=7, varying N and K
        { 1, 7, 7,  8,  8  },
        { 1, 7, 7,  16, 16 },
        { 1, 7, 7,  32, 32 },
        { 1, 7, 7,  64, 32 },

        // Group 4: H=1, M=7, varying N and K
        { 1, 1, 7,  8,  16 },
        { 1, 1, 7,  16, 32 },
        { 1, 1, 7,  32, 8  },
        { 1, 1, 7,  64, 16 },

        // Group 5: H=7, M=1, varying N and K
        { 1, 7, 1,  8,  32 },
        { 1, 7, 1,  16, 8  },
        { 1, 7, 1,  32, 16 },
        { 1, 7, 1,  64, 32 },

        // Group 6: Odd/tail M, N, K and multi-batch for mb=8/16 and nb=4/8/16
        { 1, 3, 9,  1,  8  },
        { 1, 3, 15, 3,  15 },
        { 1, 3, 16, 5,  16 },
        { 1, 3, 17, 7,  24 },
        { 2, 2, 17, 15, 16 },
        { 2, 3, 16, 17, 16 },
    };
}

/**
 * @brief Generate test case name for parameterized tests
 */
std::string ime1_generate_direct_conv2d_quantize_channel_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> & info) {
    auto [B, H, M, N, K] = info.param;
    return "B" + std::to_string(B) + "H" + std::to_string(H) + "M" + std::to_string(M) + "N" + std::to_string(N) + "K" +
           std::to_string(K);
}

#define REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(NAME, feature_type, weight_type, out_type, kernel_block,     \
                                                          slide_h, kernel_h, kernel_w, stride_h, stride_w, dilation_h, \
                                                          dilation_w, epilogue_type, has_bias, CASES)                  \
    using Ime1DirectConv2dQuantizeChannel_##NAME =                                                                     \
        Ime1DirectConv2dQuantizeChannelTest<feature_type, weight_type, out_type, kernel_block, slide_h, kernel_h,      \
                                            kernel_w, stride_h, stride_w, dilation_h, dilation_w, epilogue_type,       \
                                            has_bias>;                                                                 \
    TEST_P(Ime1DirectConv2dQuantizeChannel_##NAME, _) {}                                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime1DirectConv2dQuantizeChannel_##NAME, ::testing::ValuesIn(CASES),            \
                             ime1_generate_direct_conv2d_quantize_channel_cases_name);

// =============================================================================
// Test Suite Set b0: without bias
// =============================================================================

// m8n16k8 kernel block with 1x3 kernel (no bias, requant) - #1 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x3_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x3 kernel (no bias, dequant) - #2 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x5 kernel (no bias, requant) - #3 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x5_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x5 kernel (no bias, dequant) - #4 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x5_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x7 kernel (no bias, requant) - #5 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x7_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  7,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x7 kernel (no bias, dequant) - #6 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x7_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  7,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x11 kernel (no bias, requant) - #7 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x11_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  11,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x11 kernel (no bias, dequant) - #8 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x11_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  11,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n8k8 kernel block with slide2 and 3x3 kernel (no bias, requant) - #9 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n8_slide2_k3x3_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n8k8,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n8k8 kernel block with slide2 and 3x3 kernel (no bias, dequant) - #10 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n8_slide2_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n8k8,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m16n4k8 kernel block with 3x3 kernel (no bias, requant) - #11 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n4_slide1_k3x3_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n4k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m16n8k8 kernel block with 3x3 kernel (no bias, requant) - #12 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n8_slide1_k3x3_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n8k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel, stride 2x2 (no bias, requant) - #13 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k3x3_s2x2_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel, stride 2x2 (no bias, dequant) - #14 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k3x3_s2x2_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel (no bias, requant) - #15 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k3x3_s1x1_d1x1_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel (no bias, dequant) - #16 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel, fp16 output (no bias, hp requant) - #17 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k3x3_s1x1_d1x1_hp_requant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// =============================================================================
// Test Suite Set b1: with bias
// =============================================================================

// m8n16k8 kernel block with 1x3 kernel (with bias, requant) - #1 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x3_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x3 kernel (with bias, dequant) - #2 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x5 kernel (with bias, requant) - #3 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x5_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x5 kernel (with bias, dequant) - #4 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x5_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x7 kernel (with bias, requant) - #5 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x7_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  7,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x7 kernel (with bias, dequant) - #6 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x7_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  7,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x11 kernel (with bias, requant) - #7 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k1x11_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  11,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 1x11 kernel (with bias, dequant) - #8 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k1x11_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  11,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n8k8 kernel block with slide2 and 3x3 kernel (with bias, requant) - #9 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n8_slide2_k3x3_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n8k8,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n8k8 kernel block with slide2 and 3x3 kernel (with bias, dequant) - #10 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n8_slide2_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n8k8,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m16n4k8 kernel block with 3x3 kernel (with bias, requant) - #11 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n4_slide1_k3x3_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n4k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m16n8k8 kernel block with 3x3 kernel (with bias, requant) - #12 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n8_slide1_k3x3_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n8k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel, stride 2x2 (with bias, requant) - #13 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k3x3_s2x2_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel, stride 2x2 (with bias, dequant) - #14 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k3x3_s2x2_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel (with bias, requant) - #15 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n16_slide1_k3x3_s1x1_d1x1_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel (with bias, dequant) - #16 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n16_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// m8n16k8 kernel block with 3x3 kernel, fp16 output (with bias, hp requant) - #17 in func_table
REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k3x3_s1x1_d1x1_hp_requant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// =============================================================================
// Test Suite Set b0: FP16 DEQUANT & m16n4/m16n8 FP32 DEQUANT (without bias)
// =============================================================================

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x5_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x7_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  7,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x11_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  11,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n8_slide2_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n8k8,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n4_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n4k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n4_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n4k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n8_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n8k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n8_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n8k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k3x3_s2x2_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

// =============================================================================
// Test Suite Set b1: FP16 DEQUANT & m16n4/m16n8 FP32 DEQUANT (with bias)
// =============================================================================

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x5_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x7_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  7,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k1x11_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  1,
                                                  11,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n8_slide2_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n8k8,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n4_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n4k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n4_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n4k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n8_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n8k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n8_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n8k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k3x3_s2x2_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n16_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n16k8,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime1_generate_direct_conv2d_quantize_channel_cases());

static std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> ime1_large_square_cases() {
    return {
        { 1, 1, 1,  1,  1  },
        { 2, 3, 9,  17, 9  },
        { 1, 2, 17, 33, 33 }
    };
}

#define REGISTER_LARGE_SQUARE(NAME, OUT, FW, S, EPI)                                                                   \
    REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(NAME##_b0, int8_t, int8_t, OUT, spe_kernel_block_m8n16k8, 1, FW, \
                                                      FW, S, S, 1, 1, EPI, false, ime1_large_square_cases())           \
    REGISTER_IME1_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(NAME##_b1, int8_t, int8_t, OUT, spe_kernel_block_m8n16k8, 1, FW, \
                                                      FW, S, S, 1, 1, EPI, true, ime1_large_square_cases())

REGISTER_LARGE_SQUARE(s8s8s8_k5x5_s1, int8_t, 5, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
REGISTER_LARGE_SQUARE(s8s8f32_k5x5_s1, float, 5, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
REGISTER_LARGE_SQUARE(s8s8f16_k5x5_s1, _spe_fp16_, 5, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
REGISTER_LARGE_SQUARE(s8s8s8_k7x7_s2, int8_t, 7, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
REGISTER_LARGE_SQUARE(s8s8f32_k7x7_s2, float, 7, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
REGISTER_LARGE_SQUARE(s8s8f16_k7x7_s2, _spe_fp16_, 7, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)

#undef REGISTER_LARGE_SQUARE

TEST(Ime1DirectConv2dHpRequant, WritesAllFp16ChannelsAcrossBlocks) {
    // A zero dot makes each result equal to its channel-specific bias. A scalar
    // versus IME comparison alone would miss a shared byte/element offset bug.
    using A                   = ConstPackedPtr<int8_t, Tile2D<8, 8>>;
    using B                   = ConstPackedPtr<int8_t, Tile2D<16, 8>>;
    using C                   = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
    constexpr int64_t       n = 33, pitch = 37, width = 2, nb = 16, padded_n = 48;
    std::vector<int8_t>     x(3 * 2 * 8 * 8, 0), w(padded_n * 3 * 3 * 8, 0);
    std::vector<_spe_fp16_> scale(padded_n, 1), bias(padded_n);
    for (int i = 0; i < padded_n; ++i) {
        bias[i] = static_cast<_spe_fp16_>(i + 1);
    }
    spe_epilogue_params_t<float> ep{};
    ep.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
    ep.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(_spe_fp16_);
    ep.parameters.AddBias.bias                     = reinterpret_cast<float *>(bias.data());
    ep.parameters.AddBias.bias_stride_0            = nb * sizeof(_spe_fp16_);
    ep.parameters.MinMaxClip.min_value             = -128;
    ep.parameters.MinMaxClip.max_value             = 127;

    SpineCoreInfo ime1{};
    ime1.arch_info.fields.vector_info              = __riscv_vlenb();
    ime1.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;
    for (const auto arch : std::array<uint64_t, 2>{ 0, ime1.arch_info.value }) {
        auto kernel = get_spe_direct_conv2d_quantize_function_v2<A, B, C>(arch, 1, { 3, 3 }, { 1, 1 }, { 1, 1 },
                                                                          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
        ASSERT_TRUE(kernel);
        constexpr int64_t       step = pitch * sizeof(_spe_fp16_);
        std::vector<_spe_fp16_> out(width * pitch, -99);
        kernel(x.data(), 0, { 384, 128, 64, 64 }, w.data(), 0, { 1152, 1152, 384, 128 }, out.data(), 0,
               { width * step, width * step, step }, 1, 1, width, n, 8, 0, 0, &ep);
        for (int i = 0; i < width; ++i) {
            for (int j = 0; j < pitch; ++j) {
                EXPECT_EQ(static_cast<float>(out[i * pitch + j]), j < n ? j + 1 : -99)
                    << "arch=" << arch << " row=" << i << " channel=" << j;
            }
        }
    }
}

TEST(Ime1DirectConv2dQuantizeChannelFactory, RejectsMismatchedInputDtypeAndDirectTemplateLink) {
    SpineCoreInfo core_ime1{};
    core_ime1.arch_info.fields.vector_info              = __riscv_vlenb();
    core_ime1.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_ime1.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;

    // Regression check: IME1 factory must compare in_dtype_def against in_dtype (not itself).
    auto bad_in = get_spe_direct_conv2d_quantize_function_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                                                             ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                             PackedPtr<_spe_fp16_, Tile2D<1, 1>>>(
        core_ime1.arch_info.value, 1, { 3, 3 }, { 1, 1 }, { 1, 1 }, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    EXPECT_EQ(bad_in, nullptr);
    using A = ConstPackedPtr<int8_t, Tile2D<8, 8>>;
    using B = ConstPackedPtr<int8_t, Tile2D<16, 8>>;
    using C = PackedPtr<int8_t, Tile2D<1, 1>>;
    for (int kw : { 1, 2, 4, 6, 8, 9, 10, 12, 13 }) {
        EXPECT_FALSE((get_spe_direct_conv2d_quantize_function_v2<A, B, C>(
            core_ime1.arch_info.value, 1, { 1, kw }, { 1, 1 }, { 1, 1 }, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)))
            << kw;
    }

    // Direct template symbol link check for newly added IME1 DEQUANT specializations.
    auto f32_m16n4 =
        &ime1::spe_direct_conv2d_quantize_v2<ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                             ConstPackedPtr<int8_t, Tile2D<4, 8>>, PackedPtr<float, Tile2D<1, 1>>, 1, 3,
                                             3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>;
    auto f16_m16n8 =
        &ime1::spe_direct_conv2d_quantize_v2<ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                             ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                             1, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>;
    auto f16_s2 =
        &ime1::spe_direct_conv2d_quantize_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                             ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                             1, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>;
    EXPECT_NE(f32_m16n4, nullptr);
    EXPECT_NE(f16_m16n8, nullptr);
    EXPECT_NE(f16_s2, nullptr);
}

}  // namespace test
}  // namespace mlir::speir::spekernel
