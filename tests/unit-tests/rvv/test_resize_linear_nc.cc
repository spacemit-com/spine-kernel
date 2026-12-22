// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

using ResizeLinearNcCase = std::tuple<int64_t, int64_t, int64_t, int64_t, float, float>;

template <typename data_type, spe_resize_op_coordinate_mode coordinate_mode, size_t rank>
class RvvResizeLinearNcTest : public ::testing::TestWithParam<ResizeLinearNcCase> {
  protected:
    void SetUp() override {
        auto [n, channels, h, w, scale_h, scale_w] = GetParam();

        int64_t in_offset = 0, out_offset = 0;
        int64_t input_stride  = sizeof(data_type) * channels;
        int64_t output_stride = sizeof(data_type) * channels;
        int64_t output_start  = 0;

        std::vector<int64_t> in_size_array;
        std::vector<int64_t> out_size_array;
        int64_t              input_count  = 0;
        int64_t              output_count = 0;

        if constexpr (rank == 2) {
            int64_t output_h = static_cast<int64_t>(h * scale_h);
            int64_t output_w = static_cast<int64_t>(w * scale_w);
            in_size_array    = { h, w };
            out_size_array   = { output_h, output_w };
            input_count      = n * h * w;
            output_count     = n * output_h * output_w;
        } else if constexpr (rank == 1) {
            int64_t output_w = static_cast<int64_t>(w * scale_w);
            in_size_array    = { w };
            out_size_array   = { output_w };
            input_count      = n * w;
            output_count     = n * output_w;
        }

        auto in_tensor_values  = generateRandomNumbers<data_type>(input_count * channels);
        auto out_tensor_values = generateRandomNumbers<data_type>(output_count * channels);
        auto ref_tensor_values = generateRandomNumbers<data_type>(output_count * channels);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func =
            get_spe_resize_linear_nc_function(core_info_rvv.arch_info.value, typeid(data_type), coordinate_mode, rank);
        auto ref_func = get_spe_resize_linear_nc_function(core_info_scalar.arch_info.value, typeid(data_type),
                                                          coordinate_mode, rank);
        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        ref_func(in_tensor_values.data(), in_offset, input_stride, ref_tensor_values.data(), out_offset, output_stride,
                 nullptr, channels, in_size_array.data(), out_size_array.data(), output_start, output_count);
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  nullptr, channels, in_size_array.data(), out_size_array.data(), output_start, output_count);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

template <size_t rank> std::vector<ResizeLinearNcCase> rvv_generate_resize_linear_nc_cases() {
    if constexpr (rank == 2) {
        return {
            {1,  4,    8,  4,  1.0f, 1.0f},
            { 1, 4,    8,  4,  2.0f, 2.0f},
            { 2, 7,    5,  3,  2.0f, 3.0f},
            { 1, 31,   7,  5,  3.0f, 2.0f},
            { 1, 514,  8,  4,  1.0f, 1.0f},
            { 1, 1024, 16, 16, 2.0f, 2.0f},
        };
    } else {
        return {
            {1,  4,    1, 4,  1.0f, 1.0f},
            { 1, 4,    1, 4,  1.0f, 2.0f},
            { 2, 7,    1, 5,  1.0f, 3.0f},
            { 1, 31,   1, 9,  1.0f, 2.0f},
            { 1, 514,  1, 4,  1.0f, 1.0f},
            { 1, 1024, 1, 16, 1.0f, 4.0f},
        };
    }
}

std::string rvv_generate_resize_linear_nc_cases_name(const ::testing::TestParamInfo<ResizeLinearNcCase> & info) {
    auto [N, C, H, W, SH, SW] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_H" + std::to_string(H) + "_W" + std::to_string(W) +
           "_SH" + std::to_string((int) (SH * 10)) + "_SW" + std::to_string((int) (SW * 10)) + "_i" +
           std::to_string(info.index);
}

#define REGISTER_RVV_RESIZE_LINEAR_NC_TEST(NAME, TYPE, MODE, RANK)                             \
    using RvvResizeLinearNc##NAME = RvvResizeLinearNcTest<TYPE, MODE, RANK>;                   \
    TEST_P(RvvResizeLinearNc##NAME, _) {}                                                      \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvResizeLinearNc##NAME,                               \
                             ::testing::ValuesIn(rvv_generate_resize_linear_nc_cases<RANK>()), \
                             rvv_generate_resize_linear_nc_cases_name);

REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F32Asymmetric2D, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(S8Asymmetric2D, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F16Asymmetric2D,
                                   _spe_fp16_,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                   2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F32Asymmetric1D, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(S8Asymmetric1D, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 1)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F16Asymmetric1D,
                                   _spe_fp16_,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                   1)

REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F32HalfPixel2D, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(S8HalfPixel2D, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F16HalfPixel2D,
                                   _spe_fp16_,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                   2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F32HalfPixel1D, float, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(S8HalfPixel1D, int8_t, spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL, 1)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F16HalfPixel1D,
                                   _spe_fp16_,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                   1)

REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F32AlignCorners2D,
                                   float,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                   2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(S8AlignCorners2D,
                                   int8_t,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                   2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F16AlignCorners2D,
                                   _spe_fp16_,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                   2)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F32AlignCorners1D,
                                   float,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                   1)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(S8AlignCorners1D,
                                   int8_t,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                   1)
REGISTER_RVV_RESIZE_LINEAR_NC_TEST(F16AlignCorners1D,
                                   _spe_fp16_,
                                   spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                   1)

}  // namespace test
}  // namespace mlir::speir::spekernel
