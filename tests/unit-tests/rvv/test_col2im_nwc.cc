// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_col2im_nwc.cc
 * @brief RVV col2im_nwc test suite against scalar reference
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

std::vector<int32_t> generate_col2im_input(size_t size) {
    std::vector<int32_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<int32_t>((i % 17) - 8);
    }
    return data;
}

std::vector<float> generate_col2im_scale(int64_t channels) {
    std::vector<float> scale(channels);
    for (int64_t c = 0; c < channels; ++c) {
        scale[c] = 0.25f + static_cast<float>(c % 5) * 0.05f;
    }
    return scale;
}

std::vector<float> generate_col2im_bias(int64_t channels) {
    std::vector<float> bias(channels);
    for (int64_t c = 0; c < channels; ++c) {
        bias[c] = static_cast<float>((c % 7) - 3) * 0.125f;
    }
    return bias;
}

template <typename in_dtype, typename out_dtype, size_t rank>
class RvvCol2ImNwcTest : public ::testing::TestWithParam<std::tuple<int64_t,
                                                                    int64_t,
                                                                    int64_t,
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
        int64_t kernel_h, kernel_w, output_h, output_w, stride_h, stride_w;
        int64_t dilation_h, dilation_w, pad_t, pad_l, pad_b, pad_r, channels;
        std::tie(kernel_h, kernel_w, output_h, output_w, stride_h, stride_w, dilation_h, dilation_w, pad_t, pad_l,
                 pad_b, pad_r, channels) = GetParam();

        const int64_t group_channels  = channels;
        const int64_t output_channels = channels;
        const int64_t dkernel_h       = dilation_h * (kernel_h - 1) + 1;
        const int64_t dkernel_w       = dilation_w * (kernel_w - 1) + 1;
        const int64_t input_h         = (output_h + pad_t + pad_b - dkernel_h) / stride_h + 1;
        const int64_t input_w         = (output_w + pad_l + pad_r - dkernel_w) / stride_w + 1;

        ASSERT_GT(input_h, 0);
        ASSERT_GT(input_w, 0);

        std::vector<int64_t> output_shape = { output_h, output_w };
        std::vector<int64_t> kernel_shape = { kernel_h, kernel_w };
        std::vector<int64_t> stride       = { stride_h, stride_w };
        std::vector<int64_t> dilation     = { dilation_h, dilation_w };
        std::vector<int64_t> pad          = { pad_t, pad_l, pad_b, pad_r };

        const int64_t data_col_size = input_h * input_w * dkernel_h * dkernel_w * group_channels;
        const int64_t output_size   = output_h * output_w * output_channels;

        std::vector<in_dtype>  data_col = generate_col2im_input(data_col_size);
        std::vector<out_dtype> rvv_output(output_size);
        std::vector<out_dtype> scalar_output(output_size);
        std::vector<float>     scale         = generate_col2im_scale(channels);
        std::vector<float>     bias          = generate_col2im_bias(channels);
        out_dtype              padding_value = 0;

        spe_epilogue_params_t<float> epilogue{};
        epilogue.parameters.MinMaxClip.min_value         = static_cast<int32_t>(numeric_limits_min<out_dtype>());
        epilogue.parameters.MinMaxClip.max_value         = static_cast<int32_t>(numeric_limits_max<out_dtype>());
        epilogue.parameters.AddBias.bias                 = bias.data();
        epilogue.parameters.ReQuantAndDeQuant.zero_point = 1;
        epilogue.parameters.ReQuantAndDeQuant.scale      = scale.data();

        auto core_info_rvv                                      = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime = 0;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_col2im_nwc_function(core_info_rvv.arch_info.value, typeid(in_dtype), typeid(out_dtype),
                                                     rank, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
        auto ref_func  = get_spe_col2im_nwc_function(core_info_scalar.arch_info.value, typeid(in_dtype),
                                                     typeid(out_dtype), rank, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);

        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        int64_t rank_cur     = 0;
        int64_t output_start = 0;
        int64_t output_count = output_h * output_w;

        self_func(data_col.data(), group_channels, output_channels, output_shape.data(), kernel_shape.data(),
                  stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count, rvv_output.data(),
                  &padding_value, &epilogue);
        ref_func(data_col.data(), group_channels, output_channels, output_shape.data(), kernel_shape.data(),
                 stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count, scalar_output.data(),
                 &padding_value, &epilogue);
        CheckValue(rvv_output, scalar_output);
    }
};

/**
 * @brief Generate col2im_nwc test cases.
 *
 * Format: {kernel_h, kernel_w, output_h, output_w, stride_h, stride_w,
 *          dilation_h, dilation_w, pad_t, pad_l, pad_b, pad_r, channels}
 */
std::vector<std::tuple<int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t,
                       int64_t>>
rvv_generate_col2im_nwc_cases() {
    return {
        // rank2 overlap cases. K3S2/K4S2 are the target optimized shapes.
        { 3, 3, 112, 112, 2, 2, 1, 1, 1, 1, 1, 1, 64  },
        { 3, 3, 56,  56,  2, 2, 1, 1, 1, 1, 1, 1, 17  },
        { 4, 4, 56,  56,  2, 2, 1, 1, 1, 1, 1, 1, 128 },
        { 4, 4, 14,  14,  2, 2, 1, 1, 1, 1, 1, 1, 33  },
        { 3, 3, 28,  28,  1, 1, 1, 1, 1, 1, 1, 1, 32  },

        // rank2 non-overlap cases keep coverage for the existing direct-copy RVV path.
        { 1, 1, 28,  28,  1, 1, 1, 1, 0, 0, 0, 0, 17  },
        { 3, 3, 27,  27,  3, 3, 1, 1, 0, 0, 0, 0, 33  },
    };
}

std::string rvv_generate_col2im_nwc_cases_name(const testing::TestParamInfo<std::tuple<int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t>> & info) {
    auto [kernel_h, kernel_w, output_h, output_w, stride_h, stride_w, dilation_h, dilation_w, pad_t, pad_l, pad_b,
          pad_r, channels] = info.param;
    return "k" + std::to_string(kernel_h) + "x" + std::to_string(kernel_w) + "_o" + std::to_string(output_h) + "x" +
           std::to_string(output_w) + "_s" + std::to_string(stride_h) + "x" + std::to_string(stride_w) + "_d" +
           std::to_string(dilation_h) + "x" + std::to_string(dilation_w) + "_p" + std::to_string(pad_t) + "x" +
           std::to_string(pad_l) + "x" + std::to_string(pad_b) + "x" + std::to_string(pad_r) + "_c" +
           std::to_string(channels);
}

#define REGISTER_RVV_COL2IM_NWC_TEST(NAME, IN_TYPE, OUT_TYPE, RANK, CASES)               \
    using RvvCol2ImNwc_##NAME = RvvCol2ImNwcTest<IN_TYPE, OUT_TYPE, RANK>;               \
    TEST_P(RvvCol2ImNwc_##NAME, _) {}                                                    \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvCol2ImNwc_##NAME, ::testing::ValuesIn(CASES), \
                             rvv_generate_col2im_nwc_cases_name);

REGISTER_RVV_COL2IM_NWC_TEST(i32_s8_2d, int32_t, int8_t, 2, rvv_generate_col2im_nwc_cases())

}  // namespace test
}  // namespace mlir::speir::spekernel
