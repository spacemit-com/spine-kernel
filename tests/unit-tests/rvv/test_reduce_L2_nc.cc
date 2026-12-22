// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_reduce_L2_nc.cc
 * @brief RVV L2 reduction (NC layout) test suite.
 *
 * Tests channel L2 reduction for NC tensors. For input [N, C], output[n]
 * is sqrt(sum(input[n, c] * input[n, c])) over C for that N row.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t epilogue_type>
class RvvReduceL2NcTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [c, n] = GetParam();

        std::array<int64_t, 2> in_stride  = { c * static_cast<int64_t>(sizeof(in_type)),
                                              static_cast<int64_t>(sizeof(in_type)) };
        std::array<int64_t, 2> out_stride = { static_cast<int64_t>(sizeof(out_type)),
                                              static_cast<int64_t>(sizeof(out_type)) };

        auto in_tensor_values  = generateRandomNumbers<in_type>(c * n);
        auto out_tensor_values = generateRandomNumbers<out_type>(n);
        auto ref_tensor_values = generateRandomNumbers<out_type>(n);

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.f_min_value = numeric_limits_min<float>();
        epilogue.parameters.MinMaxClip.f_max_value = numeric_limits_max<float>();
        void * epilogue_ptr                        = epilogue_type == EPILOGUE_TYPE_NONE ? nullptr : &epilogue;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_reduce_L2_nc_function(core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type),
                                                       epilogue_type);
        auto ref_func  = get_spe_reduce_L2_nc_function(core_info_scalar.arch_info.value, typeid(in_type),
                                                       typeid(out_type), epilogue_type);
        ASSERT_TRUE(self_func);
        ASSERT_TRUE(ref_func);

        ref_func(in_tensor_values.data(), 0, in_stride, ref_tensor_values.data(), 0, out_stride, c, n, 0, epilogue_ptr);
        self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, c, n, 0,
                  epilogue_ptr);
        CheckValue<out_type>(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_reduce_L2_nc_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_REDUCE_ELEMENTS_RANGE) {
        for (auto C : TEST_DATA_REDUCE_CHANNELS_RANGE) {
            test_cases.emplace_back(C, N);
        }
    }
    return test_cases;
}

std::string rvv_generate_reduce_L2_nc_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [C, N] = info.param;
    return "_C" + std::to_string(C) + "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_REDUCE_L2_NC_TEST(NAME, IN_TYPE, OUT_TYPE, EPILOGUE_TYPE)                                       \
    using RvvReduceL2Nc##NAME = RvvReduceL2NcTest<IN_TYPE, OUT_TYPE, EPILOGUE_TYPE>;                                 \
    TEST_P(RvvReduceL2Nc##NAME, _) {}                                                                                \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvReduceL2Nc##NAME, ::testing::ValuesIn(rvv_generate_reduce_L2_nc_cases()), \
                             rvv_generate_reduce_L2_nc_cases_name);

REGISTER_RVV_REDUCE_L2_NC_TEST(f16f16_none, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE)
REGISTER_RVV_REDUCE_L2_NC_TEST(f32f32_none, float, float, EPILOGUE_TYPE_NONE)
REGISTER_RVV_REDUCE_L2_NC_TEST(f16f16_clip, _spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP)
REGISTER_RVV_REDUCE_L2_NC_TEST(f32f32_clip, float, float, EPILOGUE_TYPE_MINMAXCLIP)

}  // namespace test
}  // namespace mlir::speir::spekernel
