// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_permute.cc
 * @brief RVV permute (transpose) operation test suite.
 *
 * Tests 2D matrix transposition and general permutation for various data types
 * and shapes. Covers outer and inner permutation modes.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type> class RvvPermuteTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [m, n]       = GetParam();
        int64_t size      = m * n;
        int64_t in_offset = 0, out_offset = 0;

        auto in_tensor_values  = generateRandomNumbers<data_type>(size);
        auto out_tensor_values = generateRandomNumbers<data_type>(size);
        auto ref_tensor_values = generateRandomNumbers<data_type>(size);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_permute_function(core_info_rvv.arch_info.value, sizeof(data_type));
        auto ref_func  = get_spe_permute_function(core_info_scalar.arch_info.value, sizeof(data_type));

        std::array<int64_t, 2> in_stride  = { n * (int64_t) sizeof(data_type), (int64_t) sizeof(data_type) };
        std::array<int64_t, 2> out_stride = { m * (int64_t) sizeof(data_type), (int64_t) sizeof(data_type) };
        std::array<int64_t, 2> in_size    = { m, n };

        ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), out_offset, out_stride,
                 in_size, nullptr);
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride,
                  in_size, nullptr);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_permute_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto M : TEST_DATA_UNARY_LENGTH_RANGE) {
        for (auto N : TEST_DATA_UNARY_LENGTH_RANGE) {
            test_cases.emplace_back(M, N);
        }
    }
    return test_cases;
}

std::string rvv_generate_permute_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [M, N] = info.param;
    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_PERMUTE_TEST(NAME, TYPE)                                                                \
    using RvvPermute##NAME = RvvPermuteTest<TYPE>;                                                           \
    TEST_P(RvvPermute##NAME, _) {}                                                                           \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvPermute##NAME, ::testing::ValuesIn(rvv_generate_permute_cases()), \
                             rvv_generate_permute_cases_name);

REGISTER_RVV_PERMUTE_TEST(S8, int8_t)
REGISTER_RVV_PERMUTE_TEST(F16, _spe_fp16_)
REGISTER_RVV_PERMUTE_TEST(F32, float)
REGISTER_RVV_PERMUTE_TEST(I64, int64_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
