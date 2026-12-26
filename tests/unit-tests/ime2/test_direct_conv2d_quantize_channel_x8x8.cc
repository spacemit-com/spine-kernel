// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_direct_conv2d_quantize_channel_x8x8.cc
 * @brief IME2 direct convolution with per-channel quantization (x8x8 packing) test suite.
 *
 * Tests the direct_conv2d_quantize_channel kernel for the IME2 accelerator with int8 inputs and
 * int8 (requant), float (dequant), and fp16 (dequant) outputs. Covers kernel sizes 3x3, 5x5, and
 * 7x7, strides 1x1 and 2x2, block sizes m8/m16, and various epilogue configurations.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 direct convolution with per-channel quantization.
 *
 * This test validates the direct_conv2d_quantize_channel kernel for IME2 architecture with:
 * - int8_t input/output types (s8s8s8)
 * - Various kernel blocks (mb=16/8, nb=32, kb=16)
 * - Various convolution parameters (kernel 3x3/7x7, stride 1/2)
 * - Per-channel quantization with bias
 *
 * The test compares IME2 implementation against scalar reference implementation.
 */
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
class Ime2DirectConv2dQuantizeChannelTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, H, M, N, K;
        std::tie(B, H, M, N, K) = GetParam();

        // Kernel block dimensions
        int64_t mr = kernel_block::mb;
        int64_t nr = kernel_block::nb;
        int64_t kr = kernel_block::kb;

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

        int64_t mc       = std::ceil(static_cast<double>(m) / mr);
        int64_t nc       = std::ceil(static_cast<double>(n) / nr);
        int64_t kc       = std::ceil(static_cast<double>(k) / kr);
        int64_t input_h  = std::max<int64_t>(h + 2, h * stride_h + kernel_h - 1);
        int64_t input_mc = std::max<int64_t>(
            mc + 1, static_cast<int64_t>(std::ceil(static_cast<double>(m * stride_w + kernel_w - 1) / mr)));
        if constexpr (stride_w == 2) {
            input_mc = std::max<int64_t>(input_mc, static_cast<int64_t>(std::ceil(static_cast<double>(m) / 8)) + 1);
        }

        int64_t feature_batch_stride = input_h * input_mc * mr * kc * kr;
        int64_t oc_stride            = kc * kr * kernel_h * kernel_w;
        int64_t output_batch_stride  = h * m * n;

        // Generate test data
        constexpr int64_t         kGuardElems = 64;
        const out_type            kSentinel   = static_cast<out_type>(42);
        std::vector<feature_type> feature = std::move(generateRandomNumbers<feature_type>(b * feature_batch_stride));
        std::vector<weight_type>  weight  = std::move(generateRandomNumbers<weight_type>(nc * nr * oc_stride));
        std::vector<out_type>     out(b * output_batch_stride + kGuardElems, kSentinel);
        std::vector<out_type>     out_ref(b * output_batch_stride + kGuardElems, kSentinel);

        std::array<int64_t, 4> feature_stride = { static_cast<int64_t>(input_h * input_mc * mr * kr * kc *
                                                                       sizeof(feature_type)),
                                                  static_cast<int64_t>(input_mc * mr * kr * kc * sizeof(feature_type)),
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

        if constexpr (kernel_h == 5 && kernel_w == 5 && stride_h == 1 && stride_w == 1) {
            for (int64_t bi = 0; bi < b; ++bi) {
                for (int64_t ih = 0; ih < input_h; ++ih) {
                    for (int64_t mci = 0; mci < input_mc; ++mci) {
                        for (int64_t kci = 0; kci < kc; ++kci) {
                            for (int64_t mi = 0; mi < mr; ++mi) {
                                for (int64_t ki = 0; ki < kr; ++ki) {
                                    if (kci * kr + ki >= k) {
                                        feature[bi * feature_batch_stride + ih * input_mc * mr * kc * kr +
                                                mci * kc * kr * mr + kci * mr * kr + mi * kr + ki] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (int64_t nci_idx = 0; nci_idx < nc; ++nci_idx) {
                for (int64_t kci = 0; kci < kc; ++kci) {
                    for (int64_t khi = 0; khi < kernel_h; ++khi) {
                        for (int64_t kwi = 0; kwi < kernel_w; ++kwi) {
                            for (int64_t ni = 0; ni < nr; ++ni) {
                                for (int64_t ki = 0; ki < kr; ++ki) {
                                    if (kci * kr + ki >= k) {
                                        weight[nci_idx * nr * oc_stride +
                                               (((kci * kernel_h + khi) * kernel_w + kwi) * nr * kr) + ni * kr + ki] =
                                            0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Quantization parameters
        std::vector<int32_t> cols_sum =
            std::move(generateRandomNumbers((int32_t) TEST_INT32_MIN, (int32_t) TEST_INT32_MAX, nc * nr));
        std::vector<float> scale      = std::move(generateRandomNumbers((float) 0.00125f, (float) 0.5f, nc * nr));
        int32_t            zero_point = 8;
        std::vector<float> bias       = std::move(generateRandomNumbers((float) -100, (float) 100, nc * nr));

        // Configure epilogue parameters
        spe_epilogue_params_t<float> epilogue{};
        epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
        epilogue.parameters.MMT4D.cols_sum_stride_0          = nr * sizeof(int32_t);
        epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nr * sizeof(float);
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = zero_point;

        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = bias.data();
            epilogue.parameters.AddBias.bias_stride_0 = nr * sizeof(float);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
        }
        epilogue.parameters.MinMaxClip.min_value   = static_cast<int32_t>(numeric_limits_min<int8_t>());
        epilogue.parameters.MinMaxClip.max_value   = static_cast<int32_t>(numeric_limits_max<int8_t>());
        epilogue.parameters.MinMaxClip.f_min_value = -12000.5f;
        epilogue.parameters.MinMaxClip.f_max_value = 14000.25f;

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        using Feature  = ConstPackedPtr<feature_type, Tile2D<kernel_block::mb, kernel_block::kb>>;
        using Weight   = ConstPackedPtr<weight_type, Tile2D<kernel_block::nb, kernel_block::kb>>;
        using Output   = PackedPtr<out_type, Tile2D<1, 1>>;
        auto self_func = get_spe_direct_conv2d_quantize_function_v2<Feature, Weight, Output>(
            core_info_ime2.arch_info.value, slide_h, { kernel_h, kernel_w }, { stride_h, stride_w },
            { dilation_h, dilation_w }, epilogue_type);

        auto ref_func = get_spe_direct_conv2d_quantize_function_v2<Feature, Weight, Output>(
            core_info_scalar.arch_info.value, slide_h, { kernel_h, kernel_w }, { stride_h, stride_w },
            { dilation_h, dilation_w }, epilogue_type);

        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        // Execute scalar reference and target implementations
        ref_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                 out_ref.data(), out_offset, out_stride, b, h, m, n, k, m_start, n_start, &epilogue);
        self_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                  out.data(), out_offset, out_stride, b, h, m, n, k, m_start, n_start, &epilogue);

        // Verify results match and guard elements remain untouched
        CheckValue(out, out_ref);
        for (int64_t i = 0; i < kGuardElems; ++i) {
            ASSERT_EQ(static_cast<float>(out[b * output_batch_stride + i]), static_cast<float>(kSentinel))
                << "OOB write at guard index " << i;
        }
    }
};

/**
 * @brief Generate comprehensive test cases for quantized direct convolution.
 *
 * Test case selection strategy:
 * - B (batch): Fixed to 1
 * - H (height): Small values (1, 2, 7) for diverse spatial dimensions
 * - M (output height): Cover <mb, =mb, >mb scenarios
 * - N (output channels): Cover <nb, =nb, >nb (nb=32)
 * - K (input channels): Cover <kb, =kb, >kb (kb=16)
 *
 * Categories cover small sizes, block alignment, and large channels.
 */
std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>>
ime2_generate_direct_conv2d_quantize_channel_cases() {
    // clang-format off
    return {
        // ===== Category 1: Small sizes =====
        { 1, 1, 1,  16,  16 }, // Minimum viable
        { 1, 2, 2,  32,  16 }, // Small, exact N=nb, K=kb

        // ===== Category 2: M around mb (mb=8 or 16) =====
        { 1, 7, 7,  32,  24 }, // Small M, K=24
        { 1, 7, 15, 32,  16 }, // M=15 (for mb=16)
        { 1, 7, 16, 32,  16 }, // M=16 (exact mb)
        { 1, 7, 17, 32,  16 }, // M=17 (mb+1)

        // ===== Category 3: N around nb=32 =====
        { 1, 7, 7,  16,  16 }, // N<nb
        { 1, 7, 7,  31,  16 }, // N=nb-1
        { 1, 7, 7,  32,  16 }, // N=nb (exact)
        { 1, 7, 7,  33,  16 }, // N=nb+1
        { 1, 7, 7,  64,  16 }, // N=2*nb

        // ===== Category 4: K around kb=16 =====
        { 1, 7, 7,  32,  8  }, // K<kb
        { 1, 7, 7,  32,  15 }, // K=kb-1
        { 1, 7, 7,  32,  48 }, // K=3*kb
        { 1, 7, 7,  32,  17 }, // K=kb+1
        { 1, 7, 7,  32,  32 }, // K=2*kb
        { 1, 7, 7,  32,  64 }, // K=4*kb

        // ===== Category 5: Large size stress test =====
        { 1, 7, 32, 128, 64 }, // Large M/N/K
    };
    // clang-format on
}

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>>
ime2_generate_direct_conv2d_quantize_channel_k5x5_cases() {
    // clang-format off
    return {
        { 1, 1, 16, 32, 1  },
        { 1, 2, 16, 31, 1  },
        { 1, 3, 32, 32, 1  },
        { 1, 5, 32, 64, 1  },
        { 1, 2, 16, 32, 17 },
        { 1, 2, 7,  33, 24 },
    };
    // clang-format on
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_direct_conv2d_quantize_channel_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> & info) {
    auto [B, H, M, N, K] = info.param;
    return "B" + std::to_string(B) + "H" + std::to_string(H) + "M" + std::to_string(M) + "N" + std::to_string(N) + "K" +
           std::to_string(K);
}

#define REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(NAME, feature_type, weight_type, out_type, kernel_block,     \
                                                          slide_h, kernel_h, kernel_w, stride_h, stride_w, dilation_h, \
                                                          dilation_w, epilogue_type, has_bias, CASES)                  \
    using Ime2DirectConv2dQuantizeChannel_##NAME =                                                                     \
        Ime2DirectConv2dQuantizeChannelTest<feature_type, weight_type, out_type, kernel_block, slide_h, kernel_h,      \
                                            kernel_w, stride_h, stride_w, dilation_h, dilation_w, epilogue_type,       \
                                            has_bias>;                                                                 \
    TEST_P(Ime2DirectConv2dQuantizeChannel_##NAME, _) {}                                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2DirectConv2dQuantizeChannel_##NAME, ::testing::ValuesIn(CASES),            \
                             ime2_generate_direct_conv2d_quantize_channel_cases_name);

// b0: No bias
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k7x7_s2x2_d1x1_bias_clip_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  7,
                                                  7,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k5x5_s1x1_d1x1_bias_clip_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  5,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_k5x5_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n32_slide2_k3x3_s1x1_d1x1_bias_clip_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n32k16,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k3x3_s1x1_d1x1_bias_clip_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k3x3_s2x2_d1x1_bias_clip_b0,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());

// b1: With bias
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k7x7_s2x2_d1x1_bias_clip_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  7,
                                                  7,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k5x5_s1x1_d1x1_bias_clip_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  5,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_k5x5_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m8n32_slide2_k3x3_s1x1_d1x1_bias_clip_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m8n32k16,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k3x3_s1x1_d1x1_bias_clip_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8s8_m16n32_slide1_k3x3_s2x2_d1x1_bias_clip_b1,
                                                  int8_t,
                                                  int8_t,
                                                  int8_t,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());

// b0: No bias - DEQUANT (FP32)
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k7x7_s2x2_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  7,
                                                  7,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k5x5_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  5,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_k5x5_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n32_slide2_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n32k16,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k3x3_s2x2_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());

// b1: With bias - DEQUANT (FP32)
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k7x7_s2x2_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  7,
                                                  7,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k5x5_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  5,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_k5x5_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m8n32_slide2_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m8n32k16,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f32_m16n32_slide1_k3x3_s2x2_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  float,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());

// b0: No bias - DEQUANT (FP16)
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k7x7_s2x2_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  7,
                                                  7,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k5x5_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  5,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_k5x5_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n32_slide2_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n32k16,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k3x3_s1x1_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k3x3_s2x2_d1x1_dequant_b0,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  false,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());

// b1: With bias - DEQUANT (FP16)
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k7x7_s2x2_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  7,
                                                  7,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k5x5_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  5,
                                                  5,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_k5x5_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m8n32_slide2_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m8n32k16,
                                                  2,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k3x3_s1x1_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  1,
                                                  1,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());
REGISTER_IME2_DIRECT_CONV2D_QUANTIZE_CHANNEL_TEST(s8s8f16_m16n32_slide1_k3x3_s2x2_d1x1_dequant_b1,
                                                  int8_t,
                                                  int8_t,
                                                  _spe_fp16_,
                                                  spe_kernel_block_m16n32k16,
                                                  1,
                                                  3,
                                                  3,
                                                  2,
                                                  2,
                                                  1,
                                                  1,
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                                  true,
                                                  ime2_generate_direct_conv2d_quantize_channel_cases());

TEST(Ime2DirectConv2dQuantizeChannelFactory, LookupAndRejectMismatchedKey) {
    SpineCoreInfo core_ime2{};
    core_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
    core_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

    // Wrong input type must return nullptr rather than aliasing an int8 entry.
    auto bad_in = get_spe_direct_conv2d_quantize_function_v2<ConstPackedPtr<float, Tile2D<16, 16>>,
                                                             ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                             PackedPtr<_spe_fp16_, Tile2D<1, 1>>>(
        core_ime2.arch_info.value, 1, { 3, 3 }, { 1, 1 }, { 1, 1 }, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    EXPECT_EQ(bad_in, nullptr);

    // Unsupported epilogue must return nullptr.
    auto bad_epi = get_spe_direct_conv2d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                              ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>(
        core_ime2.arch_info.value, 1, { 3, 3 }, { 1, 1 }, { 1, 1 }, EPILOGUE_TYPE_NONE);
    EXPECT_EQ(bad_epi, nullptr);

    // Direct template symbol link check for FP32 and FP16 DEQUANT specializations.
    auto f32_direct =
        &ime2::spe_direct_conv2d_quantize_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                             ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<float, Tile2D<1, 1>>, 1,
                                             3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>;
    auto f16_direct = &ime2::spe_direct_conv2d_quantize_v2<
        ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
        PackedPtr<_spe_fp16_, Tile2D<1, 1>>, 1, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>;
    EXPECT_NE(f32_direct, nullptr);
    EXPECT_NE(f16_direct, nullptr);
}

}  // namespace test
}  // namespace mlir::speir::spekernel
