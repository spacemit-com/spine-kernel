// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_softmax_nc.cc
 * @brief RVV softmax (NC layout) test suite.
 *
 * Tests softmax over the channel dimension for float32 tensors in NC layout.
 * Verifies numerical stability and correctness against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type> class RvvSoftmaxNcTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        auto [n, c] = GetParam();

        int64_t in_offset = 0, out_offset = 0, size = n * c;
        auto    in_tensor_values  = generateRandomNumbers((data_type) -6, (data_type) 6, size);
        auto    out_tensor_values = generateRandomNumbers<data_type>(size);
        auto    ref_tensor_values = generateRandomNumbers<data_type>(size);
        auto    tensor_buffer     = generateRandomNumbers(0.0f, 0.0f, c + 8);
        auto    ref_tensor_buffer = generateRandomNumbers(0.0f, 0.0f, (c + 1) * n);

        int64_t input_stride  = sizeof(data_type) * c;
        int64_t output_stride = sizeof(data_type) * c;

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func = get_spe_softmax_nc_function(core_info_rvv.arch_info.value, typeid(data_type));
        auto ref_func  = get_spe_softmax_nc_function(core_info_scalar.arch_info.value, typeid(data_type));

        ref_func(in_tensor_values.data(), in_offset, input_stride, ref_tensor_values.data(), out_offset, output_stride,
                 n, c, ref_tensor_buffer.data());
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  n, c, tensor_buffer.data());
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_softmax_nc_cases() {
    std::vector<std::tuple<int64_t, int64_t>> test_cases;
    for (auto N : TEST_DATA_SOFTMAX_N_RANGE) {
        for (auto C : TEST_DATA_SOFTMAX_C_RANGE) {
            test_cases.emplace_back(N, C);
        }
    }
    return test_cases;
}

std::string rvv_generate_softmax_nc_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto [N, C] = info.param;
    return "_N" + std::to_string(N) + "_C" + std::to_string(C) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_SOFTMAX_NC_TEST(NAME, TYPE)                                                                  \
    using RvvSoftmaxNc##NAME = RvvSoftmaxNcTest<TYPE>;                                                            \
    TEST_P(RvvSoftmaxNc##NAME, _) {}                                                                              \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvSoftmaxNc##NAME, ::testing::ValuesIn(rvv_generate_softmax_nc_cases()), \
                             rvv_generate_softmax_nc_cases_name);

REGISTER_RVV_SOFTMAX_NC_TEST(F32, float)
REGISTER_RVV_SOFTMAX_NC_TEST(F16, _spe_fp16_)

template <typename data_type>
void check_softmax_nc_directed_case(const std::vector<data_type> & input_values,
                                    int64_t                        n,
                                    int64_t                        c,
                                    bool                           in_place = false) {
    ASSERT_EQ(input_values.size(), static_cast<size_t>(n * c));

    auto rvv_input  = input_values;
    auto ref_input  = input_values;
    auto rvv_output = std::vector<data_type>(n * c);
    auto ref_output = std::vector<data_type>(n * c);
    auto rvv_buffer = std::vector<float>(c + 8);
    auto ref_buffer = std::vector<float>(c);

    auto core_info_rvv                                         = SpineCoreInfo();
    core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
    core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
    core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
    auto core_info_scalar                                      = SpineCoreInfo();
    core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

    auto rvv_func = get_spe_softmax_nc_function(core_info_rvv.arch_info.value, typeid(data_type));
    auto ref_func = get_spe_softmax_nc_function(core_info_scalar.arch_info.value, typeid(data_type));
    ASSERT_NE(rvv_func, nullptr);
    ASSERT_NE(ref_func, nullptr);

    const int64_t row_stride = sizeof(data_type) * c;
    ref_func(ref_input.data(), 0, row_stride, ref_output.data(), 0, row_stride, n, c, ref_buffer.data());
    if (in_place) {
        rvv_func(rvv_input.data(), 0, row_stride, rvv_input.data(), 0, row_stride, n, c, rvv_buffer.data());
        rvv_output = rvv_input;
    } else {
        rvv_func(rvv_input.data(), 0, row_stride, rvv_output.data(), 0, row_stride, n, c, rvv_buffer.data());
    }

    CheckValue(rvv_output, ref_output);
    for (int64_t ni = 0; ni < n; ++ni) {
        float row_sum = 0.0f;
        for (int64_t ci = 0; ci < c; ++ci) {
            float value = static_cast<float>(rvv_output[ni * c + ci]);
            ASSERT_TRUE(std::isfinite(value)) << "non-finite output at n=" << ni << ", c=" << ci;
            ASSERT_GE(value, 0.0f) << "negative probability at n=" << ni << ", c=" << ci;
            row_sum += value;
        }
        const float sum_tolerance = std::is_same<data_type, _spe_fp16_>::value ? 2e-3f : 1e-4f;
        EXPECT_NEAR(row_sum, 1.0f, sum_tolerance) << "probabilities do not sum to one at n=" << ni;
    }
}

TEST(RvvSoftmaxNcDirectedTest, F32LargePositiveAndNegativeInputs) {
    check_softmax_nc_directed_case<float>({ 80.0f, 81.0f, 82.0f, -80.0f, -81.0f, -82.0f }, 2, 3);
}

TEST(RvvSoftmaxNcDirectedTest, F16LargePositiveAndNegativeInputs) {
    check_softmax_nc_directed_case<_spe_fp16_>(
        { static_cast<_spe_fp16_>(80.0f), static_cast<_spe_fp16_>(81.0f), static_cast<_spe_fp16_>(82.0f),
          static_cast<_spe_fp16_>(-80.0f), static_cast<_spe_fp16_>(-81.0f), static_cast<_spe_fp16_>(-82.0f) },
        2, 3);
}

TEST(RvvSoftmaxNcDirectedTest, AllElementsEqual) {
    check_softmax_nc_directed_case<float>(std::vector<float>(2 * 17, 42.0f), 2, 17);
    check_softmax_nc_directed_case<_spe_fp16_>(std::vector<_spe_fp16_>(2 * 17, static_cast<_spe_fp16_>(42.0f)), 2,
                                               17);
}

TEST(RvvSoftmaxNcDirectedTest, SingleChannel) {
    check_softmax_nc_directed_case<float>({ -100.0f, 0.0f, 100.0f, 1000.0f }, 4, 1);
    check_softmax_nc_directed_case<_spe_fp16_>(
        { static_cast<_spe_fp16_>(-100.0f), static_cast<_spe_fp16_>(0.0f), static_cast<_spe_fp16_>(100.0f),
          static_cast<_spe_fp16_>(1000.0f) },
        4, 1);
}

TEST(RvvSoftmaxNcDirectedTest, ChannelCountHasVectorTail) {
    const int64_t f32_c = 8 * __riscv_vlenb() / sizeof(float) + 3;
    const int64_t f16_c = 8 * __riscv_vlenb() / sizeof(_spe_fp16_) + 3;

    std::vector<float> f32_input(f32_c);
    for (int64_t ci = 0; ci < f32_c; ++ci) {
        f32_input[ci] = static_cast<float>((ci % 23) - 11) * 0.5f;
    }
    check_softmax_nc_directed_case<float>(f32_input, 1, f32_c);

    std::vector<_spe_fp16_> f16_input(f16_c);
    for (int64_t ci = 0; ci < f16_c; ++ci) {
        f16_input[ci] = static_cast<_spe_fp16_>(static_cast<float>((ci % 23) - 11) * 0.5f);
    }
    check_softmax_nc_directed_case<_spe_fp16_>(f16_input, 1, f16_c);
}

TEST(RvvSoftmaxNcDirectedTest, F16EightRowSmallChannels) {
    for (int64_t n : { 8, 9 }) {
        for (int64_t c : { 1, 2 }) {
            std::vector<_spe_fp16_> input(n * c);
            for (int64_t ni = 0; ni < n; ++ni) {
                for (int64_t ci = 0; ci < c; ++ci) {
                    input[ni * c + ci] = static_cast<_spe_fp16_>(static_cast<float>(ni * 3 - ci * 5) * 0.25f);
                }
            }
            check_softmax_nc_directed_case<_spe_fp16_>(input, n, c);
            check_softmax_nc_directed_case<_spe_fp16_>(input, n, c, true);
        }
    }
}

TEST(RvvSoftmaxNcDirectedTest, F16AttentionTileN64C512) {
    constexpr int64_t       n = 64;
    constexpr int64_t       c = 512;
    std::vector<_spe_fp16_> input(n * c);
    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ci = 0; ci < c; ++ci) {
            const float value  = static_cast<float>((ni * 17 + ci * 13) % 97 - 48) * 0.125f;
            input[ni * c + ci] = static_cast<_spe_fp16_>(value);
        }
    }
    check_softmax_nc_directed_case<_spe_fp16_>(input, n, c);
}

TEST(RvvSoftmaxNcDirectedTest, F16NearMaximumFiniteValue) {
    check_softmax_nc_directed_case<_spe_fp16_>(
        { static_cast<_spe_fp16_>(65504.0f), static_cast<_spe_fp16_>(65472.0f),
          static_cast<_spe_fp16_>(65440.0f), static_cast<_spe_fp16_>(65024.0f) },
        1, 4);
}

TEST(RvvSoftmaxNcDirectedTest, InputOutputInPlace) {
    std::vector<float> f32_input(3 * 17);
    for (size_t i = 0; i < f32_input.size(); ++i) {
        f32_input[i] = static_cast<float>(static_cast<int64_t>(i % 19) - 9) * 0.25f;
    }
    check_softmax_nc_directed_case<float>(f32_input, 3, 17, true);

    std::vector<_spe_fp16_> f16_input(3 * 17);
    for (size_t i = 0; i < f16_input.size(); ++i) {
        f16_input[i] = static_cast<_spe_fp16_>(static_cast<float>(static_cast<int64_t>(i % 19) - 9) * 0.25f);
    }
    check_softmax_nc_directed_case<_spe_fp16_>(f16_input, 3, 17, true);
}

TEST(RvvSoftmaxNcDirectedTest, MultipleRowsReuseWorkspace) {
    constexpr int64_t n = 7;
    constexpr int64_t c = 33;
    std::vector<float> f32_input(n * c);
    std::vector<_spe_fp16_> f16_input(n * c);
    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ci = 0; ci < c; ++ci) {
            float value             = static_cast<float>((ci % 13) - 6) + static_cast<float>(ni * 20 - 60);
            f32_input[ni * c + ci] = value;
            f16_input[ni * c + ci] = static_cast<_spe_fp16_>(value);
        }
    }
    check_softmax_nc_directed_case<float>(f32_input, n, c);
    check_softmax_nc_directed_case<_spe_fp16_>(f16_input, n, c);
}

}  // namespace test
}  // namespace mlir::speir::spekernel
