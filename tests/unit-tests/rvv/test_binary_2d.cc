// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel::test {

template <typename data_type>
class RvvBinary2dPReLUTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        const auto [n, c, row_padding] = GetParam();

        const int64_t lhs_row_elements = c + row_padding;
        const int64_t out_row_elements = c + row_padding + 1;
        const int64_t lhs_offset       = sizeof(data_type);
        const int64_t rhs_offset       = sizeof(data_type);
        const int64_t out_offset       = sizeof(data_type);

        const std::array<int64_t, 2> lhs_stride = { lhs_row_elements * sizeof(data_type), sizeof(data_type) };
        const std::array<int64_t, 1> rhs_stride = { sizeof(data_type) };
        const std::array<int64_t, 2> out_stride = { out_row_elements * sizeof(data_type), sizeof(data_type) };

        std::vector<data_type> lhs_values(1 + n * lhs_row_elements, static_cast<data_type>(0));
        std::vector<data_type> rhs_values(1 + c, static_cast<data_type>(0));
        std::vector<data_type> self_output(1 + n * out_row_elements, static_cast<data_type>(7));
        std::vector<data_type> ref_output = self_output;
        std::vector<data_type> expected   = self_output;

        for (int64_t ci = 0; ci < c; ++ci) {
            rhs_values[1 + ci] = static_cast<data_type>(0.1f * static_cast<float>((ci % 3) + 1));
        }

        for (int64_t ni = 0; ni < n; ++ni) {
            for (int64_t ci = 0; ci < c; ++ci) {
                float lhs_value = static_cast<float>((ni * c + ci) % 11) - 5.0f;
                if (((ni + ci) & 1) == 0) {
                    lhs_value = -std::abs(lhs_value) - 0.5f;
                }

                const int64_t lhs_index = 1 + ni * lhs_row_elements + ci;
                const int64_t out_index = 1 + ni * out_row_elements + ci;
                lhs_values[lhs_index]   = static_cast<data_type>(lhs_value);

                const float stored_lhs = static_cast<float>(lhs_values[lhs_index]);
                const float alpha      = static_cast<float>(rhs_values[1 + ci]);
                expected[out_index]    = static_cast<data_type>(stored_lhs > 0.0f ? stored_lhs : stored_lhs * alpha);
            }
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_binary_2d_function(core_info_rvv.arch_info.value, typeid(data_type), typeid(data_type),
                                                    typeid(data_type), spe_binary_op::PReLU);
        auto ref_func  = get_spe_binary_2d_function(core_info_scalar.arch_info.value, typeid(data_type),
                                                    typeid(data_type), typeid(data_type), spe_binary_op::PReLU);

        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        self_func(lhs_values.data(), lhs_offset, lhs_stride, rhs_values.data(), rhs_offset, rhs_stride,
                  self_output.data(), out_offset, out_stride, n, c);
        ref_func(lhs_values.data(), lhs_offset, lhs_stride, rhs_values.data(), rhs_offset, rhs_stride,
                 ref_output.data(), out_offset, out_stride, n, c);

        CheckValue(ref_output, expected);
        CheckValue(self_output, expected);
    }
};

static const std::vector<std::tuple<int64_t, int64_t, int64_t>> binary_2d_prelu_cases = {
    {1,  1,   0},
    { 1, 7,   3},
    { 2, 8,   0},
    { 3, 17,  5},
    { 4, 32,  1},
    { 5, 53,  7},
    { 8, 128, 0},
};

std::string rvv_binary_2d_prelu_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    const auto [n, c, row_padding] = info.param;
    return "N" + std::to_string(n) + "_C" + std::to_string(c) + "_P" + std::to_string(row_padding);
}

using RvvBinary2dPReLUF32 = RvvBinary2dPReLUTest<float>;
using RvvBinary2dPReLUF16 = RvvBinary2dPReLUTest<_spe_fp16_>;

TEST_P(RvvBinary2dPReLUF32, _) {}

TEST_P(RvvBinary2dPReLUF16, _) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvBinary2dPReLUF32,
                         ::testing::ValuesIn(binary_2d_prelu_cases),
                         rvv_binary_2d_prelu_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvBinary2dPReLUF16,
                         ::testing::ValuesIn(binary_2d_prelu_cases),
                         rvv_binary_2d_prelu_name);

}  // namespace mlir::speir::spekernel::test
