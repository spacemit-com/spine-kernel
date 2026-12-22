// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_memcpy.cc
 * @brief RVV memcpy operation test suite.
 *
 * Tests vectorized memory copy for various data widths and lengths. Compares
 * RVV accelerated copy against standard reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type> class RvvMemcpyTest : public ::testing::TestWithParam<std::tuple<int64_t>> {
  protected:
    void SetUp() override {
        auto [size] = GetParam();

        auto in_tensor_values  = generateRandomNumbers<data_type>(size);
        auto out_tensor_values = generateRandomNumbers<data_type>(size);
        auto ref_tensor_values = generateRandomNumbers<data_type>(size);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_memcpy_function(core_info_rvv.arch_info.value);
        auto ref_func  = get_spe_memcpy_function(core_info_scalar.arch_info.value);

        ref_func(ref_tensor_values.data(), in_tensor_values.data(), size * sizeof(data_type));
        self_func(out_tensor_values.data(), in_tensor_values.data(), size * sizeof(data_type));
        CheckValue(out_tensor_values, ref_tensor_values);
        CheckValue(ref_tensor_values, in_tensor_values);
    }
};

std::vector<std::tuple<int64_t>> rvv_generate_memcpy_cases() {
    std::vector<std::tuple<int64_t>> test_cases;
    for (auto N : TEST_DATA_UNARY_LENGTH_RANGE) {
        test_cases.emplace_back(N);
    }
    return test_cases;
}

std::string rvv_generate_memcpy_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t>> & info) {
    auto [N] = info.param;
    return "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_MEMCPY_TEST(NAME, TYPE)                                                               \
    using RvvMemcpy##NAME = RvvMemcpyTest<TYPE>;                                                           \
    TEST_P(RvvMemcpy##NAME, _) {}                                                                          \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvMemcpy##NAME, ::testing::ValuesIn(rvv_generate_memcpy_cases()), \
                             rvv_generate_memcpy_cases_name);

REGISTER_RVV_MEMCPY_TEST(S8, int8_t)
REGISTER_RVV_MEMCPY_TEST(S16, int16_t)
REGISTER_RVV_MEMCPY_TEST(S32, int32_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
