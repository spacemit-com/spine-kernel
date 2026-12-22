// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_reduce.cc
 * @brief RVV reduce operation test suite.
 *
 * Tests reduction operations (sum, max, min) over channel and element
 * dimensions for float32 and float16 tensors.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename data_type>
class RvvReduceTest : public ::testing::TestWithParam<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> {
  protected:
    void SetUp() override {
        auto [op, insize] = GetParam();
        int64_t in_offset = 0, out_offset = 0;
        int64_t outsize     = (op == spe_reduce_op::ReduceMinMax) ? 2 : 1;
        int64_t in_stride_0 = sizeof(data_type), out_stride_0 = sizeof(data_type);

        auto in_tensor_values  = generateRandomNumbers((data_type) -18, (data_type) 18, insize);
        auto out_tensor_values = generateRandomNumbers<data_type>(outsize);
        auto ref_tensor_values = generateRandomNumbers<data_type>(outsize);

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func =
            get_spe_reduce_function(core_info_rvv.arch_info.value, typeid(data_type), typeid(data_type), op);
        auto ref_func =
            get_spe_reduce_function(core_info_scalar.arch_info.value, typeid(data_type), typeid(data_type), op);

        ref_func(in_tensor_values.data(), in_offset, in_stride_0, ref_tensor_values.data(), out_offset, out_stride_0,
                 insize);
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
                  insize);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

template <typename data_type>
class RvvArgReduceTest : public ::testing::TestWithParam<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> {
  protected:
    void SetUp() override {
        auto [op, insize] = GetParam();
        int64_t in_offset = 0, out_offset = 0;
        int64_t in_stride_0 = sizeof(data_type), out_stride_0 = sizeof(int64_t);

        auto in_tensor_values  = generateRandomNumbers((data_type) -18, (data_type) 18, insize);
        auto out_tensor_values = generateRandomNumbers<int64_t>(1);
        auto ref_tensor_values = generateRandomNumbers<int64_t>(1);

        if (insize > 1) {
            data_type target = op == spe_reduce_op::ArgMax ? (data_type) 18 : (data_type) -18;
            in_tensor_values[1] = target;
            in_tensor_values[insize - 1] = target;
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto self_func =
            get_spe_reduce_function(core_info_rvv.arch_info.value, typeid(data_type), typeid(int64_t), op);
        auto ref_func =
            get_spe_reduce_function(core_info_scalar.arch_info.value, typeid(data_type), typeid(int64_t), op);

        ASSERT_NE(self_func, nullptr);
        ASSERT_NE(ref_func, nullptr);

        ref_func(in_tensor_values.data(), in_offset, in_stride_0, ref_tensor_values.data(), out_offset, out_stride_0,
                 insize);
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0,
                  insize);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

std::vector<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> rvv_generate_reduce_cases() {
    std::vector<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> test_cases;
    const std::vector<spe_reduce_op> ops            = { spe_reduce_op::ReduceMax, spe_reduce_op::ReduceMin,
                                                        spe_reduce_op::ReduceMinMax, spe_reduce_op::ReduceSum,
                                                        spe_reduce_op::ReduceMean };
    std::vector<int64_t>             ELEMENTS_RANGE = { 1, 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048 };

    for (auto op : ops) {
        for (auto N : ELEMENTS_RANGE) {
            test_cases.emplace_back(op, N);
        }
    }
    return test_cases;
}

std::string rvv_generate_reduce_cases_name(
    const ::testing::TestParamInfo<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> & info) {
    auto [op, N]          = info.param;
    std::string opNames[] = { "REDUCE_NONE", "ReduceMax", "ReduceMin", "ReduceMinMax", "ReduceSum", "ReduceMean" };
    return opNames[static_cast<size_t>(op)] + "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

std::vector<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> rvv_generate_arg_reduce_cases() {
    std::vector<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> test_cases;
    const std::vector<spe_reduce_op> ops            = { spe_reduce_op::ArgMax, spe_reduce_op::ArgMin };
    std::vector<int64_t>             ELEMENTS_RANGE = { 1, 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048 };

    for (auto op : ops) {
        for (auto N : ELEMENTS_RANGE) {
            test_cases.emplace_back(op, N);
        }
    }
    return test_cases;
}

std::string rvv_generate_arg_reduce_cases_name(
    const ::testing::TestParamInfo<std::tuple<mlir::speir::spekernel::spe_reduce_op, int64_t>> & info) {
    auto [op, N] = info.param;
    std::string op_name;
    if (op == spe_reduce_op::ArgMax) {
        op_name = "ArgMax";
    } else {
        op_name = "ArgMin";
    }
    return op_name + "_N" + std::to_string(N) + "_i" + std::to_string(info.index);
}

#define REGISTER_RVV_REDUCE_TEST(NAME, TYPE)                                                                   \
    using RvvReduceTest##NAME = RvvReduceTest<TYPE>;                                                           \
    TEST_P(RvvReduceTest##NAME, _) {}                                                                          \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvReduceTest##NAME, ::testing::ValuesIn(rvv_generate_reduce_cases()), \
                             rvv_generate_reduce_cases_name);

#define REGISTER_RVV_ARG_REDUCE_TEST(NAME, TYPE)                                                         \
    using RvvArgReduceTest##NAME = RvvArgReduceTest<TYPE>;                                               \
    TEST_P(RvvArgReduceTest##NAME, _) {}                                                                 \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvArgReduceTest##NAME,                                          \
                             ::testing::ValuesIn(rvv_generate_arg_reduce_cases()),                       \
                             rvv_generate_arg_reduce_cases_name);

REGISTER_RVV_REDUCE_TEST(F32, float)
REGISTER_RVV_REDUCE_TEST(F16, _spe_fp16_)

REGISTER_RVV_ARG_REDUCE_TEST(F32, float)
REGISTER_RVV_ARG_REDUCE_TEST(F16, _spe_fp16_)
REGISTER_RVV_ARG_REDUCE_TEST(I8, int8_t)

}  // namespace test
}  // namespace mlir::speir::spekernel
