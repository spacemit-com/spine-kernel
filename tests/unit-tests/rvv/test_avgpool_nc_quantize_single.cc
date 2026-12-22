// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_avgpool_nc_quantize_single.cc
 * @brief RVV quantized average pooling (NC layout, per-tensor) test suite.
 *
 * Tests per-tensor quantized average pooling for int8 output. Validates
 * requantization correctness against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
class RvvAvgPoolNcQuantizeSingleTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t output_pixels, channels, kernel_elements;
        std::tie(output_pixels, channels, kernel_elements) = GetParam();
        int64_t in_stride_0                                = sizeof(int8_t) * channels;
        int64_t out_stride_0                               = sizeof(int8_t) * channels;

        int64_t in_offset        = 0;
        int64_t out_offset       = 0;
        int64_t input_increment  = 1;
        int64_t output_increment = 1;
        size_t  out_size         = output_pixels * channels;
        size_t  in_size          = kernel_elements * output_pixels * channels;
        size_t  mask_size        = kernel_elements;

        std::vector<in_type> pad_tensor_values = std::move(generateRandomNumbers<in_type>(channels));
        std::vector<in_type> in_tensor_values  = std::move(generateRandomNumbers<in_type>(in_size));
        std::vector<int64_t> mask_tensor_values(mask_size, -1);
        std::vector<int64_t> mask_ref_tensor_values(mask_size, -1);
        for (int64_t ii = 0; ii < kernel_elements; ii += 1) {
            mask_tensor_values[ii]     = 22;
            mask_ref_tensor_values[ii] = mask_tensor_values[ii];
        }
        std::vector<int8_t> out_tensor_values(out_size, 0);
        std::vector<int8_t> ref_tensor_values(out_size, 0);

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(numeric_limits_min<in_type>());
        epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(numeric_limits_max<in_type>());
        std::vector<float> buffer(channels, 0);
        epilogue.tls_scratch_buffer      = buffer.data();
        epilogue.tls_scratch_buffer_size = channels * sizeof(float);

        int32_t col_sum                             = 1.0;
        epilogue.parameters.MMT4D.cols_sum          = &col_sum;
        float scale                                 = 1.0;
        epilogue.parameters.ReQuantAndDeQuant.scale = &scale;

        in_type *              pptr     = in_tensor_values.data();
        int64_t                mask_max = 100;
        std::vector<in_type *> in_ptr(kernel_elements);
        for (int ii = 0; ii < kernel_elements; ii += 1) {
            in_ptr[ii] = pptr + ii * output_pixels * channels;
        }
        int64_t channel_start                                      = 0;
        auto    core_info_rvv                                      = SpineCoreInfo();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        auto self_func = mlir::speir::spekernel::get_spe_avgpool_nc_quantize_single_function(
            core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type), kb, epilogue_type);
        auto ref_func = mlir::speir::spekernel::get_spe_avgpool_nc_quantize_single_function(
            core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type), kb, epilogue_type);
        ref_func((const void **) (in_ptr.data()), in_offset, in_stride_0, mask_ref_tensor_values.data(), mask_max,
                 pad_tensor_values.data(), ref_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels,
                 kernel_elements, input_increment, output_increment, channel_start, &epilogue);
        self_func((const void **) (in_ptr.data()), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
                  pad_tensor_values.data(), out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels,
                  kernel_elements, input_increment, output_increment, channel_start, &epilogue);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

// ~20 explicit combinations for quantized avgpool
static const std::vector<std::tuple<int64_t, int64_t, int64_t>> avgpool_nc_quantize_cases = {
    // H=1, W=1
    { 1,   1,    4  },
    { 1,   8,    9  },
    { 1,   32,   4  },
    { 1,   1024, 9  },
    // H=2, W=2
    { 4,   1,    4  },
    { 4,   7,    9  },
    { 4,   16,   4  },
    { 4,   32,   9  },
    { 4,   1024, 4  },
    // H=7, W=7
    { 49,  1,    9  },
    { 49,  8,    4  },
    { 49,  16,   9  },
    { 49,  32,   25 },
    { 49,  1024, 9  },
    // H=8, W=8
    { 64,  7,    9  },
    { 64,  8,    25 },
    { 64,  16,   25 },
    { 64,  32,   49 },
    // Boundary values
    { 16,  128,  9  },
    { 32,  267,  9  },
    { 128, 64,   25 },
};

std::string rvv_avgpool_nc_quantize_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto N = std::get<0>(info.param);
    auto C = std::get<1>(info.param);
    auto K = std::get<2>(info.param);
    return "N" + std::to_string(N) + "_C" + std::to_string(C) + "_K" + std::to_string(K);
}

using RvvAvgPoolNcQuantizeSingleU8_K9_Clip =
    RvvAvgPoolNcQuantizeSingleTest<uint8_t, uint8_t, 9, EPILOGUE_TYPE_MINMAXCLIP>;
using RvvAvgPoolNcQuantizeSingleS8_K9_Clip =
    RvvAvgPoolNcQuantizeSingleTest<int8_t, int8_t, 9, EPILOGUE_TYPE_MINMAXCLIP>;

TEST_P(RvvAvgPoolNcQuantizeSingleU8_K9_Clip, _) {}

TEST_P(RvvAvgPoolNcQuantizeSingleS8_K9_Clip, _) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvAvgPoolNcQuantizeSingleU8_K9_Clip,
                         ::testing::ValuesIn(avgpool_nc_quantize_cases),
                         rvv_avgpool_nc_quantize_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvAvgPoolNcQuantizeSingleS8_K9_Clip,
                         ::testing::ValuesIn(avgpool_nc_quantize_cases),
                         rvv_avgpool_nc_quantize_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
