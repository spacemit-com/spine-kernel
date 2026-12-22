// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_softmax_nc_quantize_single.cc
 * @brief RVV quantized softmax (NC layout, per-tensor) test suite.
 *
 * Tests per-tensor quantized softmax for int8 output in NC layout. Validates
 * requantization correctness against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type>
class RvvSoftmaxNcQuantizeSingleTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c]       = GetParam();
        int64_t in_offset = 0, out_offset = 0, size = n * c;

        auto in_tensor_values  = generateRandomNumbers<data_type>(size);
        auto out_tensor_values = generateRandomNumbers<data_type>(size);
        auto ref_tensor_values = generateRandomNumbers<data_type>(size);
        auto tensor_buffer     = generateRandomNumbers(0.0f, 0.0f, (c + 1) * n);
        auto ref_tensor_buffer = generateRandomNumbers(0.0f, 0.0f, (c + 1) * n);

        int64_t input_stride  = sizeof(data_type) * c;
        int64_t output_stride = sizeof(data_type) * c;
        float   input_scale = 2.0f / 256, output_scale = 100.0f;
        int32_t input_zero_point = 2, output_zero_point = 3;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        int64_t precision_mode                                     = 0;

        auto self_func = get_spe_softmax_nc_quantize_single_function(core_info_rvv.arch_info.value, typeid(int8_t));
        auto ref_func  = get_spe_softmax_nc_quantize_single_function(core_info_scalar.arch_info.value, typeid(int8_t));

        ref_func(in_tensor_values.data(), in_offset, input_stride, ref_tensor_values.data(), out_offset, output_stride,
                 n, c, ref_tensor_buffer.data(), input_scale, input_zero_point, output_scale, output_zero_point,
                 precision_mode);
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  n, c, tensor_buffer.data(), input_scale, input_zero_point, output_scale, output_zero_point,
                  precision_mode);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_softmax_nc_quantize_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_SOFTMAX_N_RANGE) {
        for (auto C : TEST_DATA_SOFTMAX_C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_softmax_nc_quantize_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_i" + std::to_string(info.index);
}

using RvvSoftmaxNcQuantizeSingleS8 = RvvSoftmaxNcQuantizeSingleTest<int8_t>;

TEST_P(RvvSoftmaxNcQuantizeSingleS8, _) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvSoftmaxNcQuantizeSingleS8,
                         ::testing::ValuesIn(rvv_generate_softmax_nc_quantize_cases()),
                         rvv_generate_softmax_nc_quantize_cases_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
