// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

class Ime2ConcatQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t rows, cols0, cols1, cols2;
        std::tie(rows, cols0, cols1, cols2) = GetParam();

        int64_t num_inputs     = 3;
        int64_t concat_sizes[] = { cols0, cols1, cols2 };
        int64_t total_cols     = cols0 + cols1 + cols2;

        // Output shape
        const std::array<int64_t, 2> output_shape  = { rows, total_cols };
        const std::array<int64_t, 2> output_stride = { total_cols, 1 };

        // Generate test data for 3 inputs
        std::vector<int8_t> input0_values = std::move(generateRandomNumbers<int8_t>(rows * cols0));
        std::vector<int8_t> input1_values = std::move(generateRandomNumbers<int8_t>(rows * cols1));
        std::vector<int8_t> input2_values = std::move(generateRandomNumbers<int8_t>(rows * cols2));

        // Output buffers
        std::vector<int8_t> output_values(rows * total_cols, 0);
        std::vector<int8_t> ref_output_values(rows * total_cols, 0);

        // Input pointers
        void * inputs[] = { input0_values.data(), input1_values.data(), input2_values.data() };

        // Input offsets (bytes) - test with some offsets
        int64_t input_offsets[] = { 0, 0, 0 };

        // Input strides (bytes) - row_stride, col_stride for each input
        // Standard contiguous layout: row_stride = cols * sizeof(int8), col_stride = sizeof(int8)
        std::array<int64_t, 2> input_strides[] = {
            { cols0 * sizeof(int8_t), sizeof(int8_t) }, // input 0
            { cols1 * sizeof(int8_t), sizeof(int8_t) }, // input 1
            { cols2 * sizeof(int8_t), sizeof(int8_t) }  // input 2
        };

        // Quantization parameters - per input
        float   input_scales[]      = { 0.1587573140859604f, 0.13673581182956696f, 0.1587573140859604f };
        int32_t input_zero_points[] = { -126, 126, 0 };
        float   output_scale        = 0.15060755610466003f;
        int32_t output_zero_point   = 100;

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get kernel functions
        auto self_func =
            mlir::speir::spekernel::get_spe_concat_quantize_function(core_info_ime2.arch_info.value, sizeof(int8_t));
        auto ref_func =
            mlir::speir::spekernel::get_spe_concat_quantize_function(core_info_scalar.arch_info.value, sizeof(int8_t));

        ASSERT_NE(self_func, nullptr) << "IME2 concat_quantize function not found";
        ASSERT_NE(ref_func, nullptr) << "Scalar concat_quantize function not found";

        // Execute target (IME2) and reference (scalar) implementations
        self_func(inputs, input_offsets, input_strides, output_values.data(), (int64_t) 0, output_stride, input_scales,
                  input_zero_points, output_scale, output_zero_point, num_inputs, concat_sizes, output_shape);

        ref_func(inputs, input_offsets, input_strides, ref_output_values.data(), (int64_t) 0, output_stride,
                 input_scales, input_zero_points, output_scale, output_zero_point, num_inputs, concat_sizes,
                 output_shape);

        CheckValue(output_values, ref_output_values);
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> ime2_generate_concat_cases() {
    return {
        { 1,   8,  8,  8  },
        { 16,  8,  8,  8  },
        { 16,  16, 16, 16 },
        { 32,  32, 32, 32 },
        { 32,  16, 32, 16 },
        { 64,  32, 64, 32 },
        { 128, 64, 32, 64 },
    };
}

std::string ime2_generate_concat_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t>> & info) {
    int64_t rows  = std::get<0>(info.param);
    int64_t cols0 = std::get<1>(info.param);
    int64_t cols1 = std::get<2>(info.param);
    int64_t cols2 = std::get<3>(info.param);
    return "R" + std::to_string(rows) + "C" + std::to_string(cols0) + "_" + std::to_string(cols1) + "_" +
           std::to_string(cols2);
}

TEST_P(Ime2ConcatQuantizeTest, BasicConcat) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         Ime2ConcatQuantizeTest,
                         ::testing::ValuesIn(ime2_generate_concat_cases()),
                         ime2_generate_concat_cases_name);
}  // namespace test
}  // namespace mlir::speir::spekernel
