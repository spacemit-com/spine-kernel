// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_maxpool_nc.cc
 * @brief RVV max pooling (NC layout) test suite.
 *
 * Tests max pooling kernel over spatial dimensions for float32 tensors in NC
 * layout. Covers various batch sizes, channel counts, and pooling window sizes.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t kb, size_t epilogue_type>
class RvvMaxPoolNcTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [output_pixels, channels, kernel_elements] = GetParam();
        int64_t in_stride_0                             = sizeof(in_type) * channels;
        int64_t out_stride_0                            = sizeof(out_type) * channels;
        int64_t in_offset = 0, out_offset = 0;
        int64_t input_increment = 1, output_increment = 1;
        size_t  out_size  = output_pixels * channels;
        size_t  in_size   = kernel_elements * output_pixels * channels;
        size_t  mask_size = kernel_elements;

        auto pad_tensor_values = generateRandomNumbers<in_type>(channels);
        auto in_tensor_values  = generateRandomNumbers<in_type>(in_size);

        std::vector<int64_t>  mask_tensor_values(mask_size, 1);
        std::vector<int64_t>  mask_ref_tensor_values(mask_size, 1);
        std::vector<out_type> out_tensor_values(out_size, 0);
        std::vector<out_type> ref_tensor_values(out_size, 0);

        spe_epilogue_params_t<float> epilogue;
        epilogue.parameters.MinMaxClip.min_value         = static_cast<int32_t>(numeric_limits_min<out_type>());
        epilogue.parameters.MinMaxClip.max_value         = static_cast<int32_t>(numeric_limits_max<out_type>());
        epilogue.parameters.ReQuantAndDeQuant.zero_point = 2;
        std::vector<int32_t> cols_sum(1, 1);
        epilogue.parameters.MMT4D.cols_sum = cols_sum.data();
        std::vector<float> scale(1, 1.2f);
        epilogue.parameters.ReQuantAndDeQuant.scale = scale.data();

        in_type *              pptr = in_tensor_values.data();
        std::vector<in_type *> in_ptr(kernel_elements);
        for (int ii = 0; ii < kernel_elements; ++ii) {
            in_ptr[ii] = pptr + ii * output_pixels * channels;
        }

        int64_t channel_start = 0, mask_max = 100;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_maxpool_nc_function(core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type),
                                                     kb, epilogue_type);
        auto ref_func = get_spe_maxpool_nc_function(core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type),
                                                    kb, epilogue_type);

        ref_func((const void **) in_ptr.data(), in_offset, in_stride_0, mask_ref_tensor_values.data(), mask_max,
                 pad_tensor_values.data(), ref_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels,
                 kernel_elements, input_increment, output_increment, channel_start, &epilogue);
        self_func((const void **) in_ptr.data(), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
                  pad_tensor_values.data(), out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels,
                  kernel_elements, input_increment, output_increment, channel_start, &epilogue);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t>> rvv_generate_maxpool_nc_cases() {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_POOL_N_RANGE) {
        for (auto C : TEST_DATA_POOL_C_RANGE) {
            for (auto K : TEST_DATA_POOL_K_RANGE) {
                test_cases.emplace_back(N, C, K);
            }
        }
    }
    return test_cases;
}

std::string rvv_generate_maxpool_nc_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto [N, C, K] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_K" + std::to_string(K) + "_i" +
           std::to_string(info.index);
}

#define REGISTER_RVV_MAXPOOL_NC_TEST(NAME, IN_TYPE, OUT_TYPE, KB, EPILOGUE)                                       \
    using RvvMaxPoolNc##NAME = RvvMaxPoolNcTest<IN_TYPE, OUT_TYPE, KB, EPILOGUE>;                                 \
    TEST_P(RvvMaxPoolNc##NAME, _) {}                                                                              \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvMaxPoolNc##NAME, ::testing::ValuesIn(rvv_generate_maxpool_nc_cases()), \
                             rvv_generate_maxpool_nc_cases_name);

REGISTER_RVV_MAXPOOL_NC_TEST(S8S8K9Clip, int8_t, int8_t, 9, EPILOGUE_TYPE_MINMAXCLIP)
REGISTER_RVV_MAXPOOL_NC_TEST(U8U8K9Clip, uint8_t, uint8_t, 9, EPILOGUE_TYPE_MINMAXCLIP)
REGISTER_RVV_MAXPOOL_NC_TEST(F16F16K9Clip, _spe_fp16_, _spe_fp16_, 9, EPILOGUE_TYPE_MINMAXCLIP)
REGISTER_RVV_MAXPOOL_NC_TEST(F32F32K9Clip, float, float, 9, EPILOGUE_TYPE_MINMAXCLIP)

}  // namespace test
}  // namespace mlir::speir::spekernel
