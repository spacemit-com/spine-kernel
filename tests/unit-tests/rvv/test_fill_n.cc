// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_fill_n.cc
 * @brief RVV fill_n operation test suite.
 *
 * Tests memory fill operations for various element types and lengths. Verifies
 * that output buffers are correctly filled with a given scalar value.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type> class RvvFillNTest : public ::testing::TestWithParam<std::tuple<int64_t>> {
  protected:
    void SetUp() override {
        auto [size] = GetParam();

        auto in_tensor_values  = generateRandomNumbers<data_type>(1);
        auto out_tensor_values = generateRandomNumbers<data_type>(size);
        auto ref_tensor_values = generateRandomNumbers<data_type>(size);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_fill_n_function(core_info_rvv.arch_info.value, sizeof(data_type));
        auto ref_func  = get_spe_fill_n_function(core_info_scalar.arch_info.value, sizeof(data_type));

        ref_func(ref_tensor_values.data(), size, in_tensor_values.data());
        self_func(out_tensor_values.data(), size, in_tensor_values.data());
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t>> rvv_generate_fill_n_cases() {
    std::vector<std::tuple<int64_t>> test_cases;
    const std::vector<int64_t>       N_RANGE = { 1, 15, 31, 63, 127, 129, 267, 2047, 2048, 4095, 8191, 8192 };
    for (auto N : N_RANGE) {
        test_cases.emplace_back(N);
    }
    return test_cases;
}

std::string rvv_generate_fill_n_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t>> & info) {
    auto [N] = info.param;
    return "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_FILLN_TEST(NAME, TYPE)                                                               \
    using RvvFillN##NAME = RvvFillNTest<TYPE>;                                                            \
    TEST_P(RvvFillN##NAME, _) {}                                                                          \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvFillN##NAME, ::testing::ValuesIn(rvv_generate_fill_n_cases()), \
                             rvv_generate_fill_n_cases_name);

REGISTER_RVV_FILLN_TEST(S8, int8_t)
REGISTER_RVV_FILLN_TEST(S16, int16_t)
REGISTER_RVV_FILLN_TEST(S32, int32_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
