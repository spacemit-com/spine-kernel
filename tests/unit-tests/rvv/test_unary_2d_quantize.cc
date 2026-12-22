// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, spe_unary_op op>
class RvvUnary2dQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t n, c;
        std::tie(n, c) = GetParam();

        // Random quantization parameters
        float in_scale  = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 2, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 2, 1))[0];

        in_type in_zero_point  = std::move(generateRandomNumbers((in_type) -3, (in_type) 3, 1))[0];
        in_type out_zero_point = std::move(generateRandomNumbers((in_type) -2, (in_type) 2, 1))[0];

        // Generate per-channel alpha for PReLU
        std::vector<float> alpha_values(c);
        for (int64_t i = 0; i < c; ++i) {
            alpha_values[i] = generateRandomNumbers((float) 0.0, (float) 0.3, 1)[0];
        }

        // Setup PReLU config
        spe_unary_config unary_cfg;
        unary_cfg.op                              = spe_unary_op::PReLU;
        unary_cfg.parameters.PReLU.alpha          = alpha_values.data();
        unary_cfg.parameters.PReLU.channel_offset = 0;

        // Generate input/output tensors
        std::vector<in_type>  in_tensor = generateRandomNumbers((in_type) -10, (in_type) 10, n * c);
        std::vector<out_type> self_output_tensor(n * c);
        std::vector<out_type> ref_output_tensor(n * c);

        // Setup strides (dense layout)
        std::array<int64_t, 2> in_strides  = { c * sizeof(in_type), sizeof(in_type) };
        std::array<int64_t, 2> out_strides = { c * sizeof(out_type), sizeof(out_type) };

        // Get architecture info
        auto core_info_rvv                                      = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime = 0;

        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Get and execute functions
        auto self_func = mlir::speir::spekernel::get_spe_unary_2d_quantize_function(
            core_info_rvv.arch_info.value, typeid(in_type), typeid(out_type), op);
        auto ref_func = mlir::speir::spekernel::get_spe_unary_2d_quantize_function(
            core_info_scalar.arch_info.value, typeid(in_type), typeid(out_type), op);

        // Skip if function not available
        if (self_func == nullptr || ref_func == nullptr) {
            GTEST_SKIP() << "PReLU 2D quantize not available for this configuration";
            return;
        }

        self_func(in_tensor.data(), 0, in_strides, self_output_tensor.data(), 0, out_strides, n, c, &unary_cfg, in_scale,
                  in_zero_point, out_scale, out_zero_point);
        ref_func(in_tensor.data(), 0, in_strides, ref_output_tensor.data(), 0, out_strides, n, c, &unary_cfg, in_scale,
                 in_zero_point, out_scale, out_zero_point);

        // Verify
        CheckValue(self_output_tensor, ref_output_tensor);
    }
};

// Test cases: {N, C} pairs
static const std::vector<std::tuple<int64_t, int64_t>> unary_2d_quantize_cases = {
    { 1,  1   }, // Single element
    { 1,  8   }, // Single batch, 8 channels
    { 1,  16  }, // Single batch, 16 channels
    { 1,  32  }, // Single batch, 32 channels
    { 1,  64  }, // Single batch, 64 channels
    { 1,  128 }, // Single batch, 128 channels
    { 4,  8   }, // 4 batches, 8 channels
    { 4,  16  }, // 4 batches, 16 channels
    { 4,  32  }, // 4 batches, 32 channels
    { 8,  16  }, // 8 batches, 16 channels
    { 8,  32  }, // 8 batches, 32 channels
    { 16, 16  }, // 16 batches, 16 channels
    { 16, 32  }, // 16 batches, 32 channels
    { 32, 32  }, // 32 batches, 32 channels
};

std::string rvv_unary_2d_quantize_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    auto n = std::get<0>(info.param);
    auto c = std::get<1>(info.param);
    return "N" + std::to_string(n) + "_C" + std::to_string(c);
}

#define REGISTER_UNARY_2D_QUANTIZE_TEST(NAME, IN_TYPE, OUT_TYPE, OP)                                             \
    using RvvUnary2dQuantize_##NAME = RvvUnary2dQuantizeTest<IN_TYPE, OUT_TYPE, OP>;                             \
    TEST_P(RvvUnary2dQuantize_##NAME, _) {}                                                                      \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvUnary2dQuantize_##NAME, ::testing::ValuesIn(unary_2d_quantize_cases), \
                             rvv_unary_2d_quantize_name);

// PReLU test for int8_t -> int8_t
REGISTER_UNARY_2D_QUANTIZE_TEST(s8s8_prelu, int8_t, int8_t, spe_unary_op::PReLU);

}  // namespace test
}  // namespace mlir::speir::spekernel
