// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_binary.cc
 * @brief RVV binary element-wise operation test suite.
 *
 * Tests ADD, SUB, MUL, DIV, MUL_ADD and POW operations on float32, float16,
 * and mixed f32/f32/f16 types. Covers vector-vector and scalar-broadcast modes
 * across various tensor lengths.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename lhs_type, typename rhs_type, typename out_type>
class RvvBinaryTest
    : public ::testing::TestWithParam<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t lhs_offset = 0, lhs_stride_0, rhs_offset = 0, rhs_stride_0, out_offset = 0, out_stride_0, lhs_size,
                rhs_size, out_size;

        mlir::speir::spekernel::spe_binary_op op;
        bool                                  is_scalar     = false;
        int64_t                               who_is_scalar = 0;
        std::tie(op, out_size, who_is_scalar)               = GetParam();

        lhs_stride_0 = sizeof(lhs_type);
        rhs_stride_0 = sizeof(rhs_type);
        out_stride_0 = sizeof(out_type);
        if (who_is_scalar == 2) {
            rhs_size  = 1;
            lhs_size  = out_size;
            is_scalar = true;
        } else if (who_is_scalar == 1) {
            lhs_size  = 1;
            rhs_size  = out_size;
            is_scalar = true;
        } else {
            lhs_size = out_size;
            rhs_size = out_size;
        }
        std::vector<lhs_type> lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type> rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));
        std::vector<out_type> out_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        std::vector<out_type> ref_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        if (op == spe_binary_op::MUL_ADD) {
            memcpy(ref_tensor_values.data(), out_tensor_values.data(), out_size * sizeof(out_type));
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        if (is_scalar) {
            auto self_func = mlir::speir::spekernel::get_spe_binary_function(
                core_info_rvv.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, true);
            auto ref_func = mlir::speir::spekernel::get_spe_binary_function(
                core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, true);
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                      out_size);
            ref_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                     sizeof(rhs_type), ref_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                     out_size);
            CheckValue(out_tensor_values, ref_tensor_values);
        } else {
            auto self_func = mlir::speir::spekernel::get_spe_binary_function(
                core_info_rvv.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, false);
            auto ref_func = mlir::speir::spekernel::get_spe_binary_function(
                core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, false);
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                      out_size);
            ref_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                     sizeof(rhs_type), ref_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                     out_size);
            CheckValue(out_tensor_values, ref_tensor_values);
        }
    }
};

// ~15 explicit combinations: N={1,7,8,16,32,1024}, op_types
static const std::vector<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> binary_cases = {
    // ADD: vector and scalar modes
    { spe_binary_op::ADD,     1,    0 },
    { spe_binary_op::ADD,     7,    0 },
    { spe_binary_op::ADD,     8,    1 },
    { spe_binary_op::ADD,     16,   2 },
    { spe_binary_op::ADD,     32,   0 },
    { spe_binary_op::ADD,     1024, 0 },
    // SUB
    { spe_binary_op::SUB,     1,    0 },
    { spe_binary_op::SUB,     8,    0 },
    { spe_binary_op::SUB,     1024, 0 },
    // MUL: various modes
    { spe_binary_op::MUL,     7,    0 },
    { spe_binary_op::MUL,     16,   1 },
    { spe_binary_op::MUL,     32,   2 },
    // DIV
    { spe_binary_op::DIV,     8,    0 },
    { spe_binary_op::DIV,     1024, 0 },
    // MUL_ADD
    { spe_binary_op::MUL_ADD, 32,   0 },
    // POW
    { spe_binary_op::POW,     16,   0 },
};

std::string rvv_binary_name(
    const ::testing::TestParamInfo<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> & info) {
    auto         op        = std::get<0>(info.param);
    auto         N         = std::get<1>(info.param);
    auto         S         = std::get<2>(info.param);
    const char * opNames[] = { "NONE", "ADD", "SUB", "MUL", "DIV", "MUL_ADD", "POW", "PReLU" };
    return opNames[static_cast<size_t>(op)] + std::string("_N") + std::to_string(N) + "_S" + std::to_string(S);
}

using RvvBinaryF32       = RvvBinaryTest<float, float, float>;
using RvvBinaryF16       = RvvBinaryTest<_spe_fp16_, _spe_fp16_, _spe_fp16_>;
using RvvBinaryF32F32F16 = RvvBinaryTest<float, float, _spe_fp16_>;

TEST_P(RvvBinaryF32, _) {}

TEST_P(RvvBinaryF16, _) {}

TEST_P(RvvBinaryF32F32F16, _) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvBinaryF32, ::testing::ValuesIn(binary_cases), rvv_binary_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvBinaryF16, ::testing::ValuesIn(binary_cases), rvv_binary_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvBinaryF32F32F16, ::testing::ValuesIn(binary_cases), rvv_binary_name);

// PReLU: lhs is data, rhs is the slope. S=0 -> per-channel slope vector (vv);
// S=2 -> scalar slope (vf). S=1 (scalar lhs) is invalid for PReLU. Only f32/f16
// are registered, so this runs on RvvBinaryF32 / RvvBinaryF16 (not the mixed type).
static const std::vector<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> binary_prelu_cases = {
    { spe_binary_op::PReLU, 1,    0 },
    { spe_binary_op::PReLU, 7,    0 },
    { spe_binary_op::PReLU, 8,    0 },
    { spe_binary_op::PReLU, 16,   0 },
    { spe_binary_op::PReLU, 32,   0 },
    { spe_binary_op::PReLU, 1024, 0 },
    { spe_binary_op::PReLU, 8,    2 },
    { spe_binary_op::PReLU, 16,   2 },
    { spe_binary_op::PReLU, 1024, 2 },
};

INSTANTIATE_TEST_SUITE_P(SPINEPRELU, RvvBinaryF32, ::testing::ValuesIn(binary_prelu_cases), rvv_binary_name);
INSTANTIATE_TEST_SUITE_P(SPINEPRELU, RvvBinaryF16, ::testing::ValuesIn(binary_prelu_cases), rvv_binary_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
