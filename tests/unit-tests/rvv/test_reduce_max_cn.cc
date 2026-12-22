// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_reduce_max_cn.cc
 * @brief RVV max reduction (CN layout) test suite.
 *
 * Tests channel max reduction for CN tensors. For input [C, N], output[n]
 * is the maximum over C for that N column.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t epilogue_type>
class RvvReduceMaxCnTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [c, n] = GetParam();

        std::array<int64_t, 2> in_stride  = { n * static_cast<int64_t>(sizeof(in_type)),
                                              static_cast<int64_t>(sizeof(in_type)) };
        std::array<int64_t, 2> out_stride = { static_cast<int64_t>(sizeof(out_type)),
                                              static_cast<int64_t>(sizeof(out_type)) };

        auto in_tensor_values  = generateRandomNumbers<in_type>(c * n);
        auto out_tensor_values = generateRandomNumbers<out_type>(n);
        auto ref_tensor_values = out_tensor_values;
        auto expected_values   = out_tensor_values;

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.f_min_value = numeric_limits_min<float>();
        epilogue.parameters.MinMaxClip.f_max_value = numeric_limits_max<float>();

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_reduce_max_cn_function(core_info_rvv.arch_info.value, typeid(in_type),
                                                        typeid(out_type), epilogue_type);
        auto ref_func  = get_spe_reduce_max_cn_function(core_info_scalar.arch_info.value, typeid(in_type),
                                                        typeid(out_type), epilogue_type);

        for (int64_t ni = 0; ni < n; ++ni) {
            double expected = numeric_limits_min<out_type>();
            for (int64_t ci = 0; ci < c; ++ci) {
                expected = std::max(expected, static_cast<double>(in_tensor_values[ci * n + ni]));
            }
            expected_values[ni] = static_cast<out_type>(expected);
        }

        ref_func(in_tensor_values.data(), 0, in_stride, ref_tensor_values.data(), 0, out_stride, c, n, 0, &epilogue);
        self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, c, n, 0, &epilogue);
        CheckValue<out_type>(ref_tensor_values, expected_values);
        CheckValue<out_type>(out_tensor_values, expected_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_reduce_max_cn_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    auto                                      reduce_elements_range = TEST_DATA_REDUCE_ELEMENTS_RANGE;
    reduce_elements_range.insert(reduce_elements_range.begin(), 1);
    for (auto N : reduce_elements_range) {
        for (auto C : TEST_DATA_REDUCE_CHANNELS_RANGE) {
            test_cases.emplace_back(C, N);
        }
    }
    const std::vector<int64_t> large_n = { 2048, 4096, 8192 };
    for (auto N : large_n) {
        test_cases.emplace_back(1, N);
        test_cases.emplace_back(16, N);
    }
    return test_cases;
}

std::string rvv_generate_reduce_max_cn_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [C, N] = info.param;
    return "_C" + std::to_string(C) + "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_REDUCE_MAX_CN_TEST(NAME, IN_TYPE, OUT_TYPE, EPILOGUE_TYPE)                                        \
    using RvvReduceMaxCn##NAME = RvvReduceMaxCnTest<IN_TYPE, OUT_TYPE, EPILOGUE_TYPE>;                                 \
    TEST_P(RvvReduceMaxCn##NAME, _) {}                                                                                 \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvReduceMaxCn##NAME, ::testing::ValuesIn(rvv_generate_reduce_max_cn_cases()), \
                             rvv_generate_reduce_max_cn_cases_name);

REGISTER_RVV_REDUCE_MAX_CN_TEST(f16f16_none, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE)
REGISTER_RVV_REDUCE_MAX_CN_TEST(f32f32_none, float, float, EPILOGUE_TYPE_NONE)

}  // namespace test
}  // namespace mlir::speir::spekernel
