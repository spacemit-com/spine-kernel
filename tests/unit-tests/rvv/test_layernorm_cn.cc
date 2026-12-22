// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

// (n, c) cover 1 / small primes / odd / power-of-two tails to exercise vector tails.
static const std::vector<int64_t> kLayernormCnNRange = { 1, 3, 7, 8, 16, 31, 64, 127, 257 };
static const std::vector<int64_t> kLayernormCnCRange = { 1, 3, 7, 8, 16, 32, 63, 128, 256 };

template <typename data_type>
class RvvLayernormCnTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, bool>> {
  protected:
    void SetUp() override {
        auto [n, c, beta_is_null] = GetParam();

        int64_t in_offset = 0, out_offset = 0, gamma_offset = 0, beta_offset = 0;
        int64_t size    = n * c;
        float   epsilon = 1e-5f;

        auto in_tensor_values    = generateRandomNumbers<data_type>((data_type) -6, (data_type) 6, size);
        auto gamma_tensor_values = generateRandomNumbers<data_type>((data_type) -2, (data_type) 2, c);
        auto beta_tensor_values  = generateRandomNumbers<data_type>((data_type) -2, (data_type) 2, c);
        auto out_tensor_values   = generateRandomNumbers<data_type>(size);
        auto ref_tensor_values   = generateRandomNumbers<data_type>(size);

        int64_t in_stride  = sizeof(data_type) * n;
        int64_t out_stride = sizeof(data_type) * n;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_layernorm_cn_function(core_info_rvv.arch_info.value, typeid(data_type));
        auto ref_func  = get_spe_layernorm_cn_function(core_info_scalar.arch_info.value, typeid(data_type));

        void * beta_ptr = beta_is_null ? nullptr : beta_tensor_values.data();

        ref_func(in_tensor_values.data(), in_offset, in_stride, gamma_tensor_values.data(), gamma_offset, beta_ptr,
                 beta_offset, ref_tensor_values.data(), out_offset, out_stride, n, c, epsilon);
        self_func(in_tensor_values.data(), in_offset, in_stride, gamma_tensor_values.data(), gamma_offset, beta_ptr,
                  beta_offset, out_tensor_values.data(), out_offset, out_stride, n, c, epsilon);

        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

// Large shapes to exercise the sequential (scratch) code path on both dtypes; prime dimensions
// cover the inner vector-loop tail. f32 seq threshold ~1.5 MB, f16 seq threshold ~4 MB:
//  - (1024,1024)/(1031,1280)/(1280,1031)/(2048,768): trigger f32 seq.
//  - (2048,1024)=4 MB f16 and (2053,1024)=prime-n 4.2 MB f16: trigger f16 seq.
static const std::vector<std::tuple<int64_t, int64_t>> kLayernormCnLargeShapes = {
    { 1024, 1024 },
    { 1031, 1280 },
    { 1280, 1031 },
    { 2048, 768 },
    { 2048, 1024 },
    { 2053, 1024 },
};

std::vector<std::tuple<int64_t, int64_t, bool>> rvv_generate_layernorm_cn_cases() {
    std::vector<std::tuple<int64_t, int64_t, bool>> test_cases;
    for (auto N : kLayernormCnNRange) {
        for (auto C : kLayernormCnCRange) {
            for (auto beta_is_null : TEST_DATA_LAYERNORM_NULL_RANGE) {
                test_cases.emplace_back(N, C, beta_is_null);
            }
        }
    }
    for (auto [N, C] : kLayernormCnLargeShapes) {
        for (auto beta_is_null : TEST_DATA_LAYERNORM_NULL_RANGE) {
            test_cases.emplace_back(N, C, beta_is_null);
        }
    }
    return test_cases;
}

std::string rvv_generate_layernorm_cn_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, bool>> & info) {
    auto [N, C, beta_is_null] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + (beta_is_null ? "_noBeta" : "_beta") + "_i" +
           std::to_string(info.index);
}

#define REGISTER_RVV_LAYERNORM_CN_TEST(NAME, TYPE)                                                                  \
    using RvvLayernormCn##NAME = RvvLayernormCnTest<TYPE>;                                                          \
    TEST_P(RvvLayernormCn##NAME, _) {}                                                                              \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvLayernormCn##NAME,                                                       \
                             ::testing::ValuesIn(rvv_generate_layernorm_cn_cases()),                                \
                             rvv_generate_layernorm_cn_cases_name);

REGISTER_RVV_LAYERNORM_CN_TEST(F32, float)
REGISTER_RVV_LAYERNORM_CN_TEST(F16, _spe_fp16_)

}  // namespace test
}  // namespace mlir::speir::spekernel
