// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_memcpy2d_quantize.cc
 * @brief RVV quantized 2D memcpy operation test suite.
 *
 * Tests 2D strided memory copy combined with quantization for int8 output.
 * Validates requantized values against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type>
class RvvMemcpy2dQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c] = GetParam();

        int64_t in_offset = 0, out_offset = 0;
        int64_t size          = n * c;
        float   in_scale      = generateRandomNumbers((float) 1.0 / 128, (float) 3, 1)[0];
        float   out_scale     = generateRandomNumbers((float) 1.0 / 128, (float) 3, 1)[0];
        int32_t in_zero_point = 2, out_zero_point = 3;

        auto    in_tensor_values  = generateRandomNumbers<data_type>(size);
        auto    out_tensor_values = generateRandomNumbers<data_type>(size);
        auto    ref_tensor_values = generateRandomNumbers<data_type>(size);
        int64_t in_stride         = c * sizeof(data_type);
        int64_t out_stride        = c * sizeof(data_type);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_memcpy2d_quantize_function(core_info_rvv.arch_info.value, typeid(data_type));
        auto ref_func  = get_spe_memcpy2d_quantize_function(core_info_scalar.arch_info.value, typeid(data_type));

        ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), in_offset, in_stride,
                 in_scale, in_zero_point, out_scale, out_zero_point, n, c);
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), in_offset, in_stride,
                  in_scale, in_zero_point, out_scale, out_zero_point, n, c);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_memcpy2d_quantize_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    const std::vector<int64_t>                N_RANGE = { 1, 4, 8, 16, 32, 128, 1029 };
    const std::vector<int64_t>                C_RANGE = { 1, 4, 8, 16, 32, 63, 128, 1029 };
    for (auto N : N_RANGE) {
        for (auto C : C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_memcpy2d_quantize_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_MEMCPY2D_QUANTIZE_TEST(NAME, TYPE)                                   \
    using RvvMemcpy2dQuantize##NAME = RvvMemcpy2dQuantizeTest<TYPE>;                      \
    TEST_P(RvvMemcpy2dQuantize##NAME, _) {}                                               \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvMemcpy2dQuantize##NAME,                        \
                             ::testing::ValuesIn(rvv_generate_memcpy2d_quantize_cases()), \
                             rvv_generate_memcpy2d_quantize_cases_name);

REGISTER_RVV_MEMCPY2D_QUANTIZE_TEST(U8, uint8_t)
REGISTER_RVV_MEMCPY2D_QUANTIZE_TEST(S8, int8_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
