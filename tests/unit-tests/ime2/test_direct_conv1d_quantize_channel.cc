// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename feature_type,
          typename weight_type,
          typename out_type,
          typename kernel_block,
          size_t kernel_w,
          size_t epilogue_type,
          bool   has_bias,
          bool   has_col_sum>
class Ime2DirectConv1dQuantizeChannelTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, M, N, K;
        std::tie(B, M, N, K) = GetParam();

        int64_t mb = kernel_block::mb;
        int64_t nb = kernel_block::nb;
        int64_t kb = kernel_block::kb;

        int64_t b = B;
        int64_t m = M;
        int64_t n = N;
        int64_t k = K;

        int64_t m_start        = 0;
        int64_t n_start        = 0;
        int64_t feature_offset = 0;
        int64_t weight_offset  = 0;
        int64_t out_offset     = 0;

        int64_t mc = (m + kernel_w - 1 + mb - 1) / mb;
        int64_t nc = (n + nb - 1) / nb;
        int64_t kc = (k + kb - 1) / kb;

        int64_t feature_batch_stride = mc * mb * kc * kb;
        int64_t weight_nc_stride     = kc * kernel_w * nb * kb;
        int64_t output_batch_stride  = m * n;

        // Generate test data
        std::vector<feature_type> feature =
            std::move(generateRandomNumbers<feature_type>(b * feature_batch_stride));
        std::vector<weight_type> weight =
            std::move(generateRandomNumbers<weight_type>(nc * weight_nc_stride));
        std::vector<out_type> out(b * output_batch_stride);
        std::vector<out_type> out_ref(b * output_batch_stride);

        std::array<int64_t, 3> feature_stride = {
            static_cast<int64_t>(mc * mb * kc * kb * sizeof(feature_type)),
            static_cast<int64_t>(mb * kc * kb * sizeof(feature_type)),
            static_cast<int64_t>(mb * kb * sizeof(feature_type)),
        };

        std::array<int64_t, 2> weight_stride = {
            static_cast<int64_t>(kc * kernel_w * nb * kb * sizeof(weight_type)),
            static_cast<int64_t>(nb * kb * sizeof(weight_type)),
        };

        std::array<int64_t, 2> out_stride = {
            static_cast<int64_t>(m * n * sizeof(out_type)),
            static_cast<int64_t>(n * sizeof(out_type)),
        };

        // Quantization parameters
        std::vector<int32_t> col_sum =
            std::move(generateRandomNumbers((int32_t) TEST_INT32_MIN, (int32_t) TEST_INT32_MAX, nc * nb));
        std::vector<float> scale = std::move(generateRandomNumbers((float) 0.00125f, (float) 0.5f, nc * nb));
        std::vector<float> bias  = std::move(generateRandomNumbers((float) -100, (float) 100, nc * nb));

        // Configure epilogue parameters
        spe_epilogue_params_t<float> epilogue{};
        epilogue.parameters.MMT4D.cols_sum                   = nullptr;
        epilogue.parameters.MMT4D.cols_sum_stride_0          = 0;
        epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
        epilogue.parameters.MinMaxClip.f_min_value           = 128;//numeric_limits_min<float>() / 2;
        epilogue.parameters.MinMaxClip.f_max_value           = -128;//numeric_limits_max<float>() / 2;

        if constexpr (has_col_sum) {
            epilogue.parameters.MMT4D.cols_sum          = col_sum.data();
            epilogue.parameters.MMT4D.cols_sum_stride_0 = nb * sizeof(int32_t);
        }

        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = bias.data();
            epilogue.parameters.AddBias.bias_stride_0 = nb * sizeof(float);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
        }

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        auto self_func = mlir::speir::spekernel::get_spe_direct_conv1d_quantize_channel_function(
            core_info_ime2.arch_info.value, typeid(feature_type), typeid(weight_type), typeid(out_type),
            { kernel_block::mb, kernel_block::nb, kernel_block::kb }, kernel_w, epilogue_type);

        auto ref_func = mlir::speir::spekernel::get_spe_direct_conv1d_quantize_channel_function(
            core_info_scalar.arch_info.value, typeid(feature_type), typeid(weight_type), typeid(out_type),
            { kernel_block::mb, kernel_block::nb, kernel_block::kb }, kernel_w, epilogue_type);

        // Execute reference and target implementations
        ref_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                 out_ref.data(), out_offset, out_stride, b, m, n, k, m_start, n_start, &epilogue);
        self_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                  out.data(), out_offset, out_stride, b, m, n, k, m_start, n_start, &epilogue);

        // Verify results match
        CheckValue(out, out_ref);
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>>
ime2_generate_direct_conv1d_quantize_channel_cases() {
        // batch M N K
    return {
        // Small sizes
        { 1, 1,  16,  16 },
        { 1, 2,  32,  16 },

        // M around mb=16
        { 1, 7,  32,  24 },
        { 1, 15, 32,  16 },
        { 1, 16, 32,  16 },
        { 1, 17, 32,  16 },

        // N around nb=32
        { 1, 7,  16,  16 },
        { 1, 7,  31,  16 },
        { 1, 7,  32,  16 },
        { 1, 7,  33,  16 },
        { 1, 7,  64,  16 },

        // K around kb=16
        { 1, 7,  32,  8  },
        { 1, 7,  32,  15 },
        { 1, 7,  32,  48 },
        { 1, 7,  32,  17 },
        { 1, 7,  32,  32 },
        { 1, 7,  32,  64 },

        // Batch > 1
        { 2, 7,  32,  16 },
        { 3, 16, 32,  16 },

        // M > 32 (beyond 2×mb)
        { 1, 48, 32,  16 },
        { 1, 64, 64,  32 },

        // Minimal M with large N/K
        { 1, 1,  128, 64 },

        // Large size stress test
        { 1, 32, 128, 64 },
    };
}

std::string ime2_generate_direct_conv1d_quantize_channel_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t>> & info) {
    auto [B, M, N, K] = info.param;
    return "B" + std::to_string(B) + "M" + std::to_string(M) + "N" + std::to_string(N) + "K" + std::to_string(K);
}

#define REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(NAME, feature_type, weight_type, out_type, kernel_block,     \
                                                          kernel_w, epilogue_type, has_bias, has_col_sum, CASES)         \
    using Ime2DirectConv1dQuantizeChannel_##NAME =                                                                     \
        Ime2DirectConv1dQuantizeChannelTest<feature_type, weight_type, out_type, kernel_block, kernel_w, epilogue_type, \
                                            has_bias, has_col_sum>;                                                    \
    TEST_P(Ime2DirectConv1dQuantizeChannel_##NAME, _) {}                                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2DirectConv1dQuantizeChannel_##NAME, ::testing::ValuesIn(CASES),            \
                             ime2_generate_direct_conv1d_quantize_channel_cases_name);

// Without bias, without col_sum
REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw11_nobias_minmaxclip_dequant_b0, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 11,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, false, false, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw7_nobias_minmaxclip_dequant_b0, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 7,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, false, false, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw3_nobias_minmaxclip_dequant_b0, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 3,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, false, false, ime2_generate_direct_conv1d_quantize_channel_cases());

// Without bias, with col_sum
REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw11_nobias_minmaxclip_dequant_colsum_b0, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 11,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, false, true, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw7_nobias_minmaxclip_dequant_colsum_b0, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 7,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, false, true, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw3_nobias_minmaxclip_dequant_colsum_b0, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 3,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, false, true, ime2_generate_direct_conv1d_quantize_channel_cases());

// With bias, without col_sum
REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw11_bias_minmaxclip_dequant_b1, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 11,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, true, false, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw7_bias_minmaxclip_dequant_b1, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 7,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, true, false, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw3_bias_minmaxclip_dequant_b1, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 3,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, true, false, ime2_generate_direct_conv1d_quantize_channel_cases());

// With bias, with col_sum
REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw11_bias_minmaxclip_dequant_colsum_b1, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 11,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, true, true, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw7_bias_minmaxclip_dequant_colsum_b1, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 7,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, true, true, ime2_generate_direct_conv1d_quantize_channel_cases());

REGISTER_IME2_DIRECT_CONV1D_QUANTIZE_CHANNEL_TEST(
    s8s8f32_m16n32_kw3_bias_minmaxclip_dequant_colsum_b1, int8_t, int8_t, float, spe_kernel_block_m16n32k16, 3,
    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, true, true, ime2_generate_direct_conv1d_quantize_channel_cases());

}  // namespace test
}  // namespace mlir::speir::spekernel
