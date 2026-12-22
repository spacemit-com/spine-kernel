// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_reduce_avg_nc_quantize_single.cc
 * @brief RVV quantized average reduction (NC layout, per-tensor) test suite.
 *
 * Tests per-tensor quantized spatial average reduction for int8 output in NC
 * layout.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t epilogue_type>
class RvvReduceAvgNcQuantizeSingleTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [channels, kernel_elements] = GetParam();

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.min_value         = (int32_t) numeric_limits_min<out_type>();
        epilogue.parameters.MinMaxClip.max_value         = (int32_t) numeric_limits_max<out_type>();
        epilogue.parameters.ReQuantAndDeQuant.zero_point = 2;
        float scale                                      = 1.3f;
        epilogue.parameters.ReQuantAndDeQuant.scale      = &scale;
        int32_t colsum                                   = 3.0f;
        epilogue.parameters.MMT4D.cols_sum               = &colsum;

        std::array<int64_t, 2> in_stride  = { channels * static_cast<int64_t>(sizeof(in_type)),
                                              static_cast<int64_t>(sizeof(in_type)) };
        std::array<int64_t, 2> out_stride = { channels * static_cast<int64_t>(sizeof(out_type)),
                                              static_cast<int64_t>(sizeof(out_type)) };

        auto in_tensor_values  = generateRandomNumbers<in_type>(channels * kernel_elements);
        auto out_tensor_values = generateRandomNumbers<out_type>(channels);
        auto ref_tensor_values = generateRandomNumbers<out_type>(channels);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_reduce_avg_nc_quantize_single_function(core_info_rvv.arch_info.value, typeid(in_type),
                                                                        typeid(out_type), epilogue_type);
        auto ref_func  = get_spe_reduce_avg_nc_quantize_single_function(
            core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type), epilogue_type);

        self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, channels,
                  kernel_elements, 0, &epilogue);
        ref_func(in_tensor_values.data(), 0, in_stride, ref_tensor_values.data(), 0, out_stride, channels,
                 kernel_elements, 0, &epilogue);
        CheckValue<out_type>(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_reduce_avg_nc_quantize_single_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_REDUCE_ELEMENTS_RANGE) {
        for (auto C : TEST_DATA_REDUCE_CHANNELS_RANGE) {
            test_cases.emplace_back(C, N);
        }
    }
    return test_cases;
}

std::string rvv_generate_reduce_avg_nc_quantize_single_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [C, N] = info.param;
    return "_C" + std::to_string(C) + "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_REDUCE_AVG_NC_QUANTIZE_SINGLE_TEST(NAME, IN_TYPE, OUT_TYPE, EPILOGUE_TYPE)                     \
    using RvvReduceAvgNcQuantizeSingle_##NAME = RvvReduceAvgNcQuantizeSingleTest<IN_TYPE, OUT_TYPE, EPILOGUE_TYPE>; \
    TEST_P(RvvReduceAvgNcQuantizeSingle_##NAME, _) {}                                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvReduceAvgNcQuantizeSingle_##NAME,                                        \
                             ::testing::ValuesIn(rvv_generate_reduce_avg_nc_quantize_single_cases()),               \
                             rvv_generate_reduce_avg_nc_quantize_single_cases_name);

REGISTER_RVV_REDUCE_AVG_NC_QUANTIZE_SINGLE_TEST(u8u8_clip, uint8_t, uint8_t, EPILOGUE_TYPE_MINMAXCLIP)
REGISTER_RVV_REDUCE_AVG_NC_QUANTIZE_SINGLE_TEST(s8s8_clip, int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP)

}  // namespace test
}  // namespace mlir::speir::spekernel
