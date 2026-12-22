// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_im2col.cc
 * @brief RVV im2col operation test suite
 *
 * Tests image-to-column transformation with various:
 * - Kernel sizes (1x1, 3x3, 7x7)
 * - Input shapes (1x1 to 224x224)
 * - Strides (1, 2)
 * - Dilations (1, 2)
 * - Padding (0, 1, 3)
 * - Input channels (1, 3, 64, 128, 512, 2048)
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type, size_t rank>
class RvvIm2colTest : public ::testing::TestWithParam<std::tuple<int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t>> {
  protected:
    void SetUp() override {
        int64_t kernel_h, kernel_w, input_h, input_w, stride_h, stride_w;
        int64_t dilation_h, dilation_w, pad_h, pad_w, input_channels;
        std::tie(kernel_h, kernel_w, input_h, input_w, stride_h, stride_w, dilation_h, dilation_w, pad_h, pad_w,
                 input_channels) = GetParam();

        int64_t              group_channels = 1;
        std::vector<int64_t> input_shape    = { input_h, input_w };
        std::vector<int64_t> kernel_shape   = { kernel_h, kernel_w };
        std::vector<int64_t> stride         = { stride_h, stride_w };
        std::vector<int64_t> dilation       = { dilation_h, dilation_w };
        std::vector<int64_t> pad            = { pad_h, pad_w };

        int64_t                actual_output_h = (input_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
        int64_t                actual_output_w = (input_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
        std::vector<int64_t>   output_shape    = { actual_output_h, actual_output_w };
        size_t                 input_size      = input_channels * input_h * input_w;
        std::vector<data_type> input_tensor_values = std::move(generateRandomNumbers<data_type>(input_size));

        data_type              padding_value = -1;
        int64_t                data_col_size = kernel_h * kernel_w * group_channels * actual_output_h * actual_output_w;
        std::vector<data_type> data_col_tensor_values     = std::move(generateRandomNumbers<data_type>(data_col_size));
        std::vector<data_type> ref_data_col_tensor_values = std::move(generateRandomNumbers<data_type>(data_col_size));

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;

        auto self_func =
            mlir::speir::spekernel::get_spe_im2col_function(core_info_rvv.arch_info.value, sizeof(data_type), rank);
        auto ref_func =
            mlir::speir::spekernel::get_spe_im2col_function(core_info_scalar.arch_info.value, sizeof(data_type), rank);

        int64_t rank_cur     = 0;
        int64_t output_start = 0;
        int64_t output_count = actual_output_h * actual_output_w;

        self_func(input_tensor_values.data(), group_channels, input_channels, input_shape.data(), output_shape.data(),
                  kernel_shape.data(), stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count,
                  data_col_tensor_values.data(), &padding_value);
        ref_func(input_tensor_values.data(), group_channels, input_channels, input_shape.data(), output_shape.data(),
                 kernel_shape.data(), stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count,
                 ref_data_col_tensor_values.data(), &padding_value);
        CheckValue(data_col_tensor_values, ref_data_col_tensor_values);
    }
};

/**
 * @brief Generate optimized im2col test cases (~20 cases)
 *
 * Covers boundary values: 1, block-1, block, block+1, 2x, 4x, large
 * Format: {kernel_h, kernel_w, input_h, input_w, stride_h, stride_w, dilation_h, dilation_w, pad_h, pad_w, channels}
 */
std::vector<
    std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>>
rvv_generate_im2col_cases() {
    return {
        // Small boundary cases
        { 1, 1, 1,   1,   1, 1, 1, 1, 0, 0, 1    },
        { 3, 3, 3,   3,   1, 1, 1, 1, 1, 1, 1    },
        { 3, 3, 7,   7,   1, 1, 1, 1, 1, 1, 3    },

        // Common kernel sizes with varying channels (8-block boundaries)
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 7    }, // block-1
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 8    }, // block
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 9    }, // block+1
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 16   }, // 2x block
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 32   }, // 4x block
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 64   }, // large
        { 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 128  }, // 16x block

        // 1x1 kernel (common in ResNet bottlenecks)
        { 1, 1, 56,  56,  1, 1, 1, 1, 0, 0, 64   },
        { 1, 1, 28,  28,  1, 1, 1, 1, 0, 0, 128  },
        { 1, 1, 14,  14,  1, 1, 1, 1, 0, 0, 256  },
        { 1, 1, 7,   7,   1, 1, 1, 1, 0, 0, 512  },

        // Strided convolutions
        { 7, 7, 224, 224, 2, 2, 1, 1, 3, 3, 3    }, // ResNet stem
        { 3, 3, 56,  56,  2, 2, 1, 1, 1, 1, 64   },
        { 3, 3, 28,  28,  2, 2, 1, 1, 1, 1, 128  },
        { 3, 3, 14,  14,  2, 2, 1, 1, 1, 1, 256  },

        // Dilated convolutions
        { 3, 3, 56,  56,  1, 1, 2, 2, 2, 2, 64   },
        { 3, 3, 28,  28,  1, 1, 2, 2, 2, 2, 128  },

        // Large channel count
        { 1, 1, 7,   7,   1, 1, 1, 1, 0, 0, 2048 },
    };
}

std::string rvv_generate_im2col_cases_name(
    const testing::TestParamInfo<
        std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> &
        info) {
    auto [kernel_h, kernel_w, input_h, input_w, stride_h, stride_w, dilation_h, dilation_w, pad_h, pad_w,
          input_channels] = info.param;
    return "k" + std::to_string(kernel_h) + "x" + std::to_string(kernel_w) + "_i" + std::to_string(input_h) + "x" +
           std::to_string(input_w) + "_s" + std::to_string(stride_h) + "x" + std::to_string(stride_w) + "_d" +
           std::to_string(dilation_h) + "x" + std::to_string(dilation_w) + "_p" + std::to_string(pad_h) + "x" +
           std::to_string(pad_w) + "_c" + std::to_string(input_channels);
}

#define REGISTER_RVV_IM2COL_TEST(NAME, DATA_TYPE, RANK, CASES) \
    using RvvIm2col_##NAME = RvvIm2colTest<DATA_TYPE, RANK>;   \
    TEST_P(RvvIm2col_##NAME, _) {}                             \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvIm2col_##NAME, ::testing::ValuesIn(CASES), rvv_generate_im2col_cases_name);

REGISTER_RVV_IM2COL_TEST(s8_2d, int8_t, 2, rvv_generate_im2col_cases())

}  // namespace test
}  // namespace mlir::speir::spekernel
