// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

class Ime2SplitTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t rows, cols;
        std::tie(rows, cols) = GetParam();

        // Ensure cols is even for equal binary split
        SPE_ASSERT(cols % 2 == 0);

        int64_t split_size = cols / 2;

        // Strides (contiguous memory layout)
        int64_t in_stride_0  = cols;        // row stride
        int64_t in_stride_1  = 1;           // col stride
        int64_t out_stride_0 = split_size;  // row stride for outputs
        int64_t out_stride_1 = 1;           // col stride for outputs

        // Generate test data: random int8_t values [-128, 127]
        std::vector<int8_t> input_values = std::move(generateRandomNumbers<int8_t>(rows * cols));
        std::vector<int8_t> output0_values(rows * split_size, -55);
        std::vector<int8_t> output1_values(rows * split_size, -55);
        std::vector<int8_t> ref_output0_values(rows * split_size, 55);
        std::vector<int8_t> ref_output1_values(rows * split_size, 55);

        const std::array<int64_t, 2> input_shape    = { rows, cols };
        const std::array<int64_t, 2> input_stride   = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 2> output_stride  = { out_stride_0, out_stride_1 };

        // Setup output pointers array
        void * outputs[2]      = { output0_values.data(), output1_values.data() };
        void * ref_outputs[2]  = { ref_output0_values.data(), ref_output1_values.data() };

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        auto self_func = mlir::speir::spekernel::get_spe_split_function(
            core_info_ime2.arch_info.value, sizeof(int8_t));
        auto ref_func = mlir::speir::spekernel::get_spe_split_function(
            core_info_scalar.arch_info.value, sizeof(int8_t));

        ASSERT_NE(self_func, nullptr) << "IME2 split function not found";
        ASSERT_NE(ref_func, nullptr) << "Scalar split function not found";

        // Execute target and reference implementations
        // axis=1 (column split), num_outputs=2, split_sizes=nullptr (equal split)
        self_func(input_values.data(), (int64_t)0, input_stride,
                  outputs, output_stride, nullptr, (int64_t)1, (int64_t)2, input_shape);
        ref_func(input_values.data(), (int64_t)0, input_stride,
                 ref_outputs, output_stride, nullptr, (int64_t)1, (int64_t)2, input_shape);
        CheckValue(output0_values, ref_output0_values);
        CheckValue(output1_values, ref_output1_values);
    }
};

/**
 * @brief Generate comprehensive test cases for split operation.
 *
 * Test case selection strategy:
 * - rows: various sizes from small to large
 * - cols: even numbers to ensure equal binary split
 *
 * Categories:
 * 1. Small sizes: minimal dimensions
 * 2. Medium sizes: typical use cases
 * 3. Large sizes: stress test for performance
 * 4. Edge cases: specific boundary values
 */
std::vector<std::tuple<int64_t, int64_t>> ime2_generate_split_cases() {
    return {
        { 32, 32 },    // 25600 rows, 32 cols (16+16 split)
        { 160 * 160, 32 },    // 25600 rows, 32 cols (16+16 split)
        { 16, 64 },       // 6400 rows, 64 cols (32+32 split)
        { 80 * 80, 64 }       // 6400 rows, 64 cols (32+32 split)
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_split_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    int64_t rows = std::get<0>(info.param);
    int64_t cols = std::get<1>(info.param);
    return "R" + std::to_string(rows) + "C" + std::to_string(cols);
}

// Register test suite for int8_t binary equal split
TEST_P(Ime2SplitTest, BinaryEqualSplit) {}

INSTANTIATE_TEST_SUITE_P(
    SPINETEST,
    Ime2SplitTest,
    ::testing::ValuesIn(ime2_generate_split_cases()),
    ime2_generate_split_cases_name
);

}  // namespace test
}  // namespace mlir::speir::spekernel
