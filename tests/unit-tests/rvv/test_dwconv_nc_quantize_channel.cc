// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_dwconv_nc_quantize_channel.cc
 * @brief RVV per-channel quantized depthwise convolution test suite.
 *
 * Tests per-channel quantized depthwise convolution for int8 output. Validates
 * requantization with channel-wise scale and zero-point against scalar
 * reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t kb, size_t epilogue_type, bool has_bias>
class RvvDwConvNcQuantizeChannelTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [output_pixels, channels] = GetParam();
        int64_t kernel_elements        = kb;

        int64_t in_stride_0     = sizeof(in_type) * channels;
        int64_t kernel_stride_0 = sizeof(in_type);
        int64_t out_stride_0    = sizeof(out_type) * channels;
        int64_t in_offset = 0, kernel_offset = 0, out_offset = 0;
        int64_t input_increment = 1, output_increment = 1;
        size_t  out_size  = output_pixels * channels;
        size_t  in_size   = output_pixels * kernel_elements * channels;
        size_t  mask_size = kernel_elements;

        auto pad_tensor_values    = generateRandomNumbers<in_type>(channels);
        auto in_tensor_values     = generateRandomNumbers<in_type>(in_size);
        auto kernel_tensor_values = generateRandomNumbers<in_type>(kernel_elements * channels);
        auto colsum_tensor_values = generateRandomNumbers<int32_t>(channels);
        auto scale_tensor_values  = generateRandomNumbers<float>(channels);
        auto bias_tensor_values   = generateRandomNumbers<float>(channels);

        std::vector<int64_t>  mask_tensor_values(mask_size, 22);
        std::vector<int64_t>  mask_ref_tensor_values(mask_size, 22);
        std::vector<out_type> out_tensor_values(out_size, 0);
        std::vector<out_type> ref_tensor_values(out_size, 0);

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(numeric_limits_min<in_type>());
        epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(numeric_limits_max<in_type>());
        std::vector<float> buffer(channels, 0);
        epilogue.tls_scratch_buffer                      = buffer.data();
        epilogue.tls_scratch_buffer_size                 = channels * sizeof(float);
        epilogue.parameters.MMT4D.cols_sum               = colsum_tensor_values.data();
        epilogue.parameters.AddBias.bias                 = has_bias ? bias_tensor_values.data() : nullptr;
        epilogue.parameters.ReQuantAndDeQuant.zero_point = 0;
        epilogue.parameters.ReQuantAndDeQuant.scale      = scale_tensor_values.data();

        in_type *              pptr = in_tensor_values.data();
        std::vector<in_type *> in_ptr(kernel_elements);
        for (int ii = 0; ii < kernel_elements; ++ii) {
            in_ptr[ii] = pptr + ii * channels;
        }

        in_type *              weight_pptr = kernel_tensor_values.data();
        std::vector<in_type *> weight_ptr(kernel_elements);
        for (int ii = 0; ii < kernel_elements; ++ii) {
            weight_ptr[ii] = weight_pptr + ii * channels;
        }

        int64_t channel_start = 0, mask_max = 100;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_dwconv_nc_quantize_channel_function(core_info_rvv.arch_info.value, typeid(in_type),
                                                                     typeid(out_type), kb, epilogue_type);
        auto ref_func  = get_spe_dwconv_nc_quantize_channel_function(core_info_scalar.arch_info.value, typeid(in_type),
                                                                     typeid(out_type), kb, epilogue_type);

        ref_func((const void **) in_ptr.data(), in_offset, in_stride_0, mask_ref_tensor_values.data(), mask_max,
                 pad_tensor_values.data(), (const void **) weight_ptr.data(), kernel_offset, kernel_stride_0,
                 ref_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels, kernel_elements,
                 input_increment, output_increment, channel_start, &epilogue);
        self_func((const void **) in_ptr.data(), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
                  pad_tensor_values.data(), (const void **) weight_ptr.data(), kernel_offset, kernel_stride_0,
                  out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels, kernel_elements,
                  input_increment, output_increment, channel_start, &epilogue);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_dwconv_nc_quantize_channel_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_DWCONV_M_RANGE) {
        for (auto C : TEST_DATA_DWCONV_C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_dwconv_nc_quantize_channel_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_CK" + std::to_string(C) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(NAME, IN_TYPE, OUT_TYPE, KB, EPILOGUE, HAS_BIAS) \
    using RvvDwConvNcQuantizeChannel_##NAME =                                                         \
        RvvDwConvNcQuantizeChannelTest<IN_TYPE, OUT_TYPE, KB, EPILOGUE, HAS_BIAS>;                    \
    TEST_P(RvvDwConvNcQuantizeChannel_##NAME, _) {}                                                   \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvDwConvNcQuantizeChannel_##NAME,                            \
                             ::testing::ValuesIn(rvv_generate_dwconv_nc_quantize_channel_cases()),    \
                             rvv_generate_dwconv_nc_quantize_channel_cases_name);

// b0 (no bias)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8s8_k9_bias_clip_rq_b0,
                                             int8_t,
                                             int8_t,
                                             9,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                             false)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8s8_k25_bias_clip_rq_b0,
                                             int8_t,
                                             int8_t,
                                             25,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                             false)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8s8_k49_bias_clip_rq_b0,
                                             int8_t,
                                             int8_t,
                                             49,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                             false)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8f32_k9_bias_clip_dq_b0,
                                             int8_t,
                                             float,
                                             9,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                             false)

// b1 (with bias)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8s8_k9_bias_clip_rq_b1,
                                             int8_t,
                                             int8_t,
                                             9,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                             true)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8s8_k25_bias_clip_rq_b1,
                                             int8_t,
                                             int8_t,
                                             25,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                             true)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8s8_k49_bias_clip_rq_b1,
                                             int8_t,
                                             int8_t,
                                             49,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                                             true)
REGISTER_RVV_DWCONV_NC_QUANTIZE_CHANNEL_TEST(s8f32_k9_bias_clip_dq_b1,
                                             int8_t,
                                             float,
                                             9,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                                             true)

}  // namespace test
}  // namespace mlir::speir::spekernel
