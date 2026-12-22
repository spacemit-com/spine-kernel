// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_cast.cc
 * @brief RVV type-cast operation test suite.
 *
 * Tests data type conversion between float32, float16, int8, uint8, and int32.
 * Validates round-trip and cross-type casts for correctness.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type>
class RvvCastTest : public ::testing::TestWithParam<std::tuple<int64_t>> {
  protected:
    void SetUp() override {
        auto [n]          = GetParam();
        int64_t in_offset = 0, out_offset = 0;
        int64_t in_stride = sizeof(in_type), out_stride = sizeof(out_type);

        auto in_tensor_values  = generateRandomNumbers<in_type>(n);
        auto out_tensor_values = generateRandomNumbers<out_type>(n);
        auto ref_tensor_values = generateRandomNumbers<out_type>(n);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_cast_function(core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type));
        auto ref_func  = get_spe_cast_function(core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type));

        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride, n);
        ref_func(in_tensor_values.data(), in_offset, in_stride, ref_tensor_values.data(), out_offset, out_stride, n);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t>> rvv_generate_cast_cases() {
    std::vector<std::tuple<int64_t>> test_cases;
    for (auto N : TEST_DATA_UNARY_LENGTH_RANGE) {
        test_cases.emplace_back(N);
    }
    return test_cases;
}

std::string rvv_generate_cast_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t>> & info) {
    auto [N] = info.param;
    return "_N" + std::to_string(N);
}

#define REGISTER_RVV_CAST_TEST(NAME, IN_TYPE, OUT_TYPE)                                                \
    using RvvCast##NAME = RvvCastTest<IN_TYPE, OUT_TYPE>;                                              \
    TEST_P(RvvCast##NAME, _) {}                                                                        \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvCast##NAME, ::testing::ValuesIn(rvv_generate_cast_cases()), \
                             rvv_generate_cast_cases_name);

REGISTER_RVV_CAST_TEST(U8F32, uint8_t, float)
REGISTER_RVV_CAST_TEST(U8F16, uint8_t, _spe_fp16_)
REGISTER_RVV_CAST_TEST(U8I32, uint8_t, int32_t)
REGISTER_RVV_CAST_TEST(U8I64, uint8_t, int64_t)
REGISTER_RVV_CAST_TEST(I32F32, int32_t, float)
REGISTER_RVV_CAST_TEST(I32U8, int32_t, uint8_t)
REGISTER_RVV_CAST_TEST(I32I64, int32_t, int64_t)
REGISTER_RVV_CAST_TEST(I64F32, int64_t, float)
REGISTER_RVV_CAST_TEST(I64U8, int64_t, uint8_t)
REGISTER_RVV_CAST_TEST(I64I32, int64_t, int32_t)
REGISTER_RVV_CAST_TEST(F32F16, float, _spe_fp16_)
REGISTER_RVV_CAST_TEST(F32I32, float, int32_t)
REGISTER_RVV_CAST_TEST(F32I64, float, int64_t)
REGISTER_RVV_CAST_TEST(F16F32, _spe_fp16_, float)
REGISTER_RVV_CAST_TEST(F16I32, _spe_fp16_, int32_t)
REGISTER_RVV_CAST_TEST(F16I64, _spe_fp16_, int64_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
