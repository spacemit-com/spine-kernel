// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_resize_nearest_nc.cc
 * @brief RVV nearest-neighbor resize (NC layout) test suite.
 *
 * Tests spatial upsampling and downsampling via nearest-neighbor interpolation
 * for float32 tensors in NC layout. Covers scale factors 1x, 2x, and 4x.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type, spe_resize_op_coordinate_mode coordinate_mode, size_t rank>
class RvvResizeNearestNcTest
    : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, float, float>> {
  protected:
    void SetUp() override {
        auto [n, channels, h, w, scale_h, scale_w] = GetParam();

        int64_t in_offset = 0, out_offset = 0;
        int64_t insize = n * channels * h * w, outsize = n * channels * h * w * scale_w * scale_h;
        int64_t output_count = outsize;
        if constexpr (rank == 1) {
            insize       = n * channels * w;
            outsize      = insize * scale_w;
            output_count = n * w * scale_w;
        } else if constexpr (rank == 2) {
            insize       = n * channels * h * w;
            outsize      = n * channels * h * w * scale_w * scale_h;
            output_count = n * h * w * scale_w * scale_h;
        }

        auto in_tensor_values  = generateRandomNumbers<data_type>(insize);
        auto out_tensor_values = generateRandomNumbers<data_type>(outsize);
        auto ref_tensor_values = generateRandomNumbers<data_type>(outsize);

        int64_t input_stride  = sizeof(data_type) * channels;
        int64_t output_stride = sizeof(data_type) * channels;
        int64_t output_start  = 0;

        std::vector<int64_t> in_size_array  = { w };
        std::vector<int64_t> out_size_array = { (int64_t) (w * scale_w) };
        if constexpr (rank == 2) {
            in_size_array  = { h, w };
            out_size_array = { (int64_t) (h * scale_h), (int64_t) (w * scale_w) };
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func =
            get_spe_resize_nearest_nc_function(core_info_rvv.arch_info.value, typeid(data_type), coordinate_mode, rank);
        auto ref_func = get_spe_resize_nearest_nc_function(core_info_scalar.arch_info.value, typeid(data_type),
                                                           coordinate_mode, rank);

        ref_func(in_tensor_values.data(), in_offset, input_stride, ref_tensor_values.data(), out_offset, output_stride,
                 nullptr, channels, in_size_array.data(), out_size_array.data(), output_start, output_count);
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  nullptr, channels, in_size_array.data(), out_size_array.data(), output_start, output_count);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, float, float>> rvv_generate_resize_nearest_nc_cases() {
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, float, float>> test_cases;
    for (auto N : TEST_DATA_RESIZE_N_RANGE) {
        for (auto C : TEST_DATA_RESIZE_C_RANGE) {
            for (auto H : TEST_DATA_RESIZE_H_RANGE) {
                for (auto W : TEST_DATA_RESIZE_W_RANGE) {
                    for (auto SH : TEST_DATA_RESIZE_S_RANGE) {
                        for (auto SW : TEST_DATA_RESIZE_S_RANGE) {
                            test_cases.emplace_back(N, C, H, W, SH, SW);
                        }
                    }
                }
            }
        }
    }
    return test_cases;
}

std::string rvv_generate_resize_nearest_nc_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t, float, float>> & info) {
    auto [N, C, H, W, SH, SW] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_H" + std::to_string(H) + "_W" + std::to_string(W) +
           "_SH" + std::to_string((int64_t) SH) + "_SW" + std::to_string((int64_t) SW) + "_i" +
           std::to_string(info.index);
}

#define REGISTER_RESIZE_NEAREST_NC_TEST(NAME, TYPE, COORDINATE_MODE, RANK)                 \
    using RvvResizeNearestNc_##NAME = RvvResizeNearestNcTest<TYPE, COORDINATE_MODE, RANK>; \
    TEST_P(RvvResizeNearestNc_##NAME, _) {}                                                \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvResizeNearestNc_##NAME,                         \
                             ::testing::ValuesIn(rvv_generate_resize_nearest_nc_cases()),  \
                             rvv_generate_resize_nearest_nc_cases_name);

// Asymmetric coordinate mode
REGISTER_RESIZE_NEAREST_NC_TEST(s8_asymmetric_2d, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2)
REGISTER_RESIZE_NEAREST_NC_TEST(f16_asymmetric_2d,
                                _spe_fp16_,
                                spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                2)
REGISTER_RESIZE_NEAREST_NC_TEST(f32_asymmetric_2d, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2)
REGISTER_RESIZE_NEAREST_NC_TEST(s8_asymmetric_1d, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1)
REGISTER_RESIZE_NEAREST_NC_TEST(f16_asymmetric_1d,
                                _spe_fp16_,
                                spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                1)
REGISTER_RESIZE_NEAREST_NC_TEST(f32_asymmetric_1d, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1)

// Half pixel coordinate mode
REGISTER_RESIZE_NEAREST_NC_TEST(s8_half_pixel_2d, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2)
REGISTER_RESIZE_NEAREST_NC_TEST(f16_half_pixel_2d,
                                _spe_fp16_,
                                spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                2)
REGISTER_RESIZE_NEAREST_NC_TEST(f32_half_pixel_2d, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2)
REGISTER_RESIZE_NEAREST_NC_TEST(s8_half_pixel_1d, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1)
REGISTER_RESIZE_NEAREST_NC_TEST(f16_half_pixel_1d,
                                _spe_fp16_,
                                spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                1)
REGISTER_RESIZE_NEAREST_NC_TEST(f32_half_pixel_1d, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1)

}  // namespace test
}  // namespace mlir::speir::spekernel
