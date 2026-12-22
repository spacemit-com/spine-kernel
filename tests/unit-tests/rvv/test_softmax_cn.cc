// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type> class RvvSoftmaxCnTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c] = GetParam();

        int64_t in_offset = 0, out_offset = 0, size = n * c;
        auto    in_tensor_values  = generateRandomNumbers<data_type>((data_type) -6, (data_type) 6, size);
        auto    out_tensor_values = generateRandomNumbers<data_type>(size);
        auto    ref_tensor_values = generateRandomNumbers<data_type>(size);
        auto    tensor_buffer     = generateRandomNumbers(0.0f, 0.0f, (c + 1) * n);
        auto    ref_tensor_buffer = generateRandomNumbers(0.0f, 0.0f, (c + 1) * n);

        int64_t input_stride  = sizeof(data_type) * n;
        int64_t output_stride = sizeof(data_type) * n;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_softmax_cn_function(core_info_rvv.arch_info.value, typeid(data_type));
        auto ref_func  = get_spe_softmax_cn_function(core_info_scalar.arch_info.value, typeid(data_type));

        ref_func(in_tensor_values.data(), in_offset, input_stride, ref_tensor_values.data(), out_offset, output_stride,
                 n, c, ref_tensor_buffer.data());
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  n, c, tensor_buffer.data());
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_softmax_cn_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_SOFTMAX_N_RANGE) {
        for (auto C : TEST_DATA_SOFTMAX_C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_softmax_cn_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_SOFTMAX_CN_TEST(NAME, TYPE)                                                                  \
    using RvvSoftmaxCn##NAME = RvvSoftmaxCnTest<TYPE>;                                                            \
    TEST_P(RvvSoftmaxCn##NAME, _) {}                                                                              \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvSoftmaxCn##NAME, ::testing::ValuesIn(rvv_generate_softmax_cn_cases()), \
                             rvv_generate_softmax_cn_cases_name);

REGISTER_RVV_SOFTMAX_CN_TEST(F32, float)
REGISTER_RVV_SOFTMAX_CN_TEST(F16, _spe_fp16_)

template <typename data_type>
void check_softmax_cn_directed_case(const std::vector<data_type> & input_values, int64_t n, int64_t c) {
    std::vector<data_type> output_values(n * c, static_cast<data_type>(0));
    std::vector<data_type> expected_values(n * c, static_cast<data_type>(0));
    std::vector<float>     workspace((c + 1) * n, 0.0f);

    for (int64_t ni = 0; ni < n; ++ni) {
        float max_value = static_cast<float>(input_values[ni]);
        for (int64_t ci = 1; ci < c; ++ci) {
            max_value = std::max(max_value, static_cast<float>(input_values[ci * n + ni]));
        }

        float sum = 0.0f;
        for (int64_t ci = 0; ci < c; ++ci) {
            const float exp_value = std::exp(static_cast<float>(input_values[ci * n + ni]) - max_value);
            sum += exp_value;
            expected_values[ci * n + ni] = static_cast<data_type>(exp_value);
        }
        for (int64_t ci = 0; ci < c; ++ci) {
            expected_values[ci * n + ni] =
                static_cast<data_type>(static_cast<float>(expected_values[ci * n + ni]) / sum);
        }
    }

    auto core_info_rvv                                      = SpineCoreInfo();
    core_info_rvv.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info_rvv.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_info_rvv.arch_info.fields.core_ext_info.fields.ime = 0;

    auto rvv_func = get_spe_softmax_cn_function(core_info_rvv.arch_info.value, typeid(data_type));
    rvv_func(const_cast<data_type *>(input_values.data()), 0, static_cast<int64_t>(n * sizeof(data_type)),
             output_values.data(), 0, static_cast<int64_t>(n * sizeof(data_type)), n, c, workspace.data());

    CheckValue(output_values, expected_values);
}

TEST(RvvSoftmaxCnDirectedTest, F32StableLargeInputs) {
    check_softmax_cn_directed_case<float>({ 80.0f, -80.0f, 81.0f, -81.0f, 82.0f, -82.0f }, 2, 3);
}

TEST(RvvSoftmaxCnDirectedTest, F16StableLargeInputs) {
    check_softmax_cn_directed_case<_spe_fp16_>(
        { static_cast<_spe_fp16_>(80.0f), static_cast<_spe_fp16_>(-80.0f), static_cast<_spe_fp16_>(81.0f),
          static_cast<_spe_fp16_>(-81.0f), static_cast<_spe_fp16_>(82.0f), static_cast<_spe_fp16_>(-82.0f) },
        2, 3);
}

template <typename data_type>
class RvvSoftmaxCnNonContiguousTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c]                   = GetParam();
        constexpr int64_t kNumThreads = 4;
        int64_t           global_n    = n * kNumThreads;

        int64_t in_offset = 0, out_offset = 0, size = global_n * c;
        auto    in_tensor_values = generateRandomNumbers<data_type>((data_type) -6, (data_type) 6, size);

        auto out_tensor_values = generateRandomNumbers<data_type>(0.0f, 0.0f, size + global_n);
        auto ref_tensor_values = generateRandomNumbers<data_type>(0.0f, 0.0f, size + global_n);
        for (int64_t ci = 0; ci < c; ++ci) {
            for (int64_t ni = 0; ni < global_n; ++ni) {
                if (ni < n) {
                    out_tensor_values[ci * global_n + ni] = static_cast<data_type>(55);
                    ref_tensor_values[ci * global_n + ni] = static_cast<data_type>(-55);
                }
            }
        }

        auto tensor_buffer     = generateRandomNumbers(0.0f, 0.0f, size);
        auto ref_tensor_buffer = generateRandomNumbers(0.0f, 0.0f, size);

        int64_t input_stride  = sizeof(data_type) * global_n;
        int64_t output_stride = sizeof(data_type) * global_n;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_softmax_cn_function(core_info_rvv.arch_info.value, typeid(data_type));
        auto ref_func  = get_spe_softmax_cn_function(core_info_scalar.arch_info.value, typeid(data_type));

        ref_func(in_tensor_values.data(), in_offset, input_stride, ref_tensor_values.data(), out_offset, output_stride,
                 n, c, ref_tensor_buffer.data());

        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  n, c, tensor_buffer.data());

        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_softmax_cn_noncontiguous_cases() {
    // (local_n, c) -- global_n = local_n * 4
    return {
        {8,    16 },
        { 32,  32 },
        { 257, 128},
    };
}

#define REGISTER_RVV_SOFTMAX_CN_NONCONTIGUOUS_TEST(NAME, TYPE)                                   \
    using RvvSoftmaxCnNonContiguous##NAME = RvvSoftmaxCnNonContiguousTest<TYPE>;                 \
    TEST_P(RvvSoftmaxCnNonContiguous##NAME, _) {}                                                \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvSoftmaxCnNonContiguous##NAME,                         \
                             ::testing::ValuesIn(rvv_generate_softmax_cn_noncontiguous_cases()), \
                             rvv_generate_softmax_cn_cases_name);

REGISTER_RVV_SOFTMAX_CN_NONCONTIGUOUS_TEST(F32, float)

}  // namespace test
}  // namespace mlir::speir::spekernel
