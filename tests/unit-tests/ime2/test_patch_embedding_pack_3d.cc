// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_patch_embedding_pack_3d.cc
 * @brief Patchify + pack tests for ViT patch embedding.
 */

#include "test_utils.h"

#include <algorithm>

namespace mlir::speir::spekernel {
namespace test {

namespace {

template <typename in_type, typename out_type>
void make_reference(const std::vector<in_type> &       input_values,
                    std::vector<out_type> &            ref_values,
                    const std::array<int64_t, 3> &     input_shape,
                    const std::array<int64_t, 3> &     input_stride,
                    const std::array<int64_t, 4> &     output_shape,
                    const std::array<int64_t, 4> &     output_stride,
                    int64_t                            kernel_h,
                    int64_t                            kernel_w,
                    int64_t                            stride_h,
                    int64_t                            stride_w,
                    out_type                           pad_value) {
    const int64_t mb           = output_shape[2];
    const int64_t kb           = output_shape[3];
    const int64_t input_h      = input_shape[0];
    const int64_t input_w      = input_shape[1];
    const int64_t channels     = input_shape[2];
    const int64_t patch_grid_h = input_h / stride_h;
    const int64_t patch_grid_w = input_w / stride_w;
    const int64_t output_count = patch_grid_h * patch_grid_w;
    const int64_t patch_k      = kernel_h * kernel_w * channels;

    auto * ref_bytes = reinterpret_cast<int8_t *>(ref_values.data());
    const auto * input_bytes = reinterpret_cast<const int8_t *>(input_values.data());

    for (int64_t m = 0; m < output_shape[0] * mb; ++m) {
        const bool valid_m = m < output_count;
        const int64_t mc_i = m / mb;
        const int64_t mb_i = m % mb;
        const int64_t patch_y = valid_m ? m / patch_grid_w : 0;
        const int64_t patch_x = valid_m ? m % patch_grid_w : 0;

        for (int64_t kc_i = 0; kc_i < output_shape[1]; ++kc_i) {
            for (int64_t kb_i = 0; kb_i < kb; ++kb_i) {
                const int64_t k = kc_i * kb + kb_i;
                auto * out_ptr = reinterpret_cast<out_type *>(ref_bytes + mc_i * output_stride[0] +
                                                              kc_i * output_stride[1] + mb_i * output_stride[2] +
                                                              kb_i * output_stride[3]);
                if (!valid_m || k >= patch_k) {
                    *out_ptr = pad_value;
                    continue;
                }

                const int64_t kernel_area = kernel_w * channels;
                const int64_t kernel_y    = k / kernel_area;
                const int64_t kernel_xc   = k % kernel_area;
                const int64_t kernel_x    = kernel_xc / channels;
                const int64_t channel     = kernel_xc % channels;
                const int64_t input_y     = patch_y * stride_h + kernel_y;
                const int64_t input_x     = patch_x * stride_w + kernel_x;
                const auto * in_ptr = reinterpret_cast<const in_type *>(input_bytes + input_y * input_stride[0] +
                                                                        input_x * input_stride[1] +
                                                                        channel * input_stride[2]);
                *out_ptr = static_cast<out_type>(*in_ptr);
            }
        }
    }
}

template <typename in_type, typename out_type, int64_t kb = 8>
void run_patch16_case(uint64_t march, int64_t patch_grid_h, int64_t patch_grid_w, int64_t channels) {
    constexpr int64_t mb       = 16;
    constexpr int64_t kernel_h = 16;
    constexpr int64_t kernel_w = 16;
    constexpr int64_t stride_h = 16;
    constexpr int64_t stride_w = 16;

    const int64_t input_h      = patch_grid_h * kernel_h;
    const int64_t input_w      = patch_grid_w * kernel_w;
    const int64_t output_count = patch_grid_h * patch_grid_w;
    const int64_t kc           = (kernel_h * kernel_w * channels + kb - 1) / kb;
    const int64_t mc           = (output_count + mb - 1) / mb;
    const int64_t input_size   = input_h * input_w * channels;
    const int64_t output_size  = mc * kc * mb * kb;

    auto input_values = generateRandomNumbers<in_type>(input_size);
    std::vector<out_type> output_values(output_size);
    std::vector<out_type> ref_values(output_size);
    out_type pad_value = static_cast<out_type>(1);

    const std::array<int64_t, 3> input_shape  = { input_h, input_w, channels };
    const std::array<int64_t, 3> input_stride = {
        static_cast<int64_t>(sizeof(in_type)) * input_w * channels,
        static_cast<int64_t>(sizeof(in_type)) * channels,
        static_cast<int64_t>(sizeof(in_type)),
    };
    const std::array<int64_t, 4> output_shape = { mc, kc, mb, kb };
    const std::array<int64_t, 4> output_stride = {
        static_cast<int64_t>(sizeof(out_type)) * kc * mb * kb,
        static_cast<int64_t>(sizeof(out_type)) * mb * kb,
        static_cast<int64_t>(sizeof(out_type)) * kb,
        static_cast<int64_t>(sizeof(out_type)),
    };

    auto self_func = mlir::speir::spekernel::get_spe_patch_embedding_pack_3d_function(
        march, sizeof(in_type), sizeof(out_type), mb, kb, { kernel_h, kernel_w }, { stride_h, stride_w }, { 1, 1 },
        { 0, 0, 0, 0 });

    ASSERT_NE(self_func, nullptr);

    make_reference(input_values, ref_values, input_shape, input_stride, output_shape, output_stride, kernel_h, kernel_w,
                   stride_h, stride_w, pad_value);
    self_func(input_values.data(), 0, input_stride, output_values.data(), 0, output_stride, input_shape.data(),
              output_shape.data(), 0, mc, output_count, &pad_value);

    CheckValue(output_values, ref_values);

    std::fill(output_values.begin(), output_values.end(), static_cast<out_type>(0));
    for (int64_t mc_i = 0; mc_i < mc; ++mc_i) {
        self_func(input_values.data(), 0, input_stride, output_values.data(), mc_i * output_stride[0], output_stride,
                  input_shape.data(), output_shape.data(), mc_i, 1, output_count, &pad_value);
    }

    CheckValue(output_values, ref_values);
}

std::vector<std::tuple<int64_t, int64_t>> patch16_cases() {
    return {
        { 1,  1  },
        { 1,  15 },
        { 1,  16 },
        { 1,  17 },
        { 2,  9  },
        { 4,  4  },
        { 5,  7  },
        { 5,  16 },
        { 16, 5  },
        { 16, 16 },
        { 1,  40 },
        { 40, 1  },
        { 10, 40 },
        { 40, 10 },
        { 40, 40 },
    };
}

std::string patch16_case_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    return "ph" + std::to_string(std::get<0>(info.param)) + "pw" + std::to_string(std::get<1>(info.param));
}

}  // namespace

template <typename in_type, typename out_type, int64_t kb>
class Ime2Patch16PatchEmbeddingPack3dTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t patch_grid_h, patch_grid_w;
        std::tie(patch_grid_h, patch_grid_w) = GetParam();

        auto core_info                                      = SpineCoreInfo();
        core_info.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
        run_patch16_case<in_type, out_type, kb>(core_info.arch_info.value, patch_grid_h, patch_grid_w, 4);
    }
};

using Ime2Patch16PatchEmbeddingPack3dF16 = Ime2Patch16PatchEmbeddingPack3dTest<_spe_fp16_, _spe_fp16_, 8>;
TEST_P(Ime2Patch16PatchEmbeddingPack3dF16, _) {}
INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Patch16PatchEmbeddingPack3dF16, ::testing::ValuesIn(patch16_cases()),
                         patch16_case_name);

using Ime2Patch16PatchEmbeddingPack3dS8 = Ime2Patch16PatchEmbeddingPack3dTest<int8_t, int8_t, 16>;
TEST_P(Ime2Patch16PatchEmbeddingPack3dS8, _) {}
INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2Patch16PatchEmbeddingPack3dS8, ::testing::ValuesIn(patch16_cases()),
                         patch16_case_name);

TEST(ScalarPatch16PatchEmbeddingPack3d, F16C3) {
    auto core_info                                      = SpineCoreInfo();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info.arch_info.fields.core_ext_info.fields.ime = 0;
    run_patch16_case<_spe_fp16_, _spe_fp16_>(core_info.arch_info.value, 5, 7, 3);
}

TEST(ScalarPatch16PatchEmbeddingPack3d, F16C4FastPathShape) {
    auto core_info                                      = SpineCoreInfo();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info.arch_info.fields.core_ext_info.fields.ime = 0;
    run_patch16_case<_spe_fp16_, _spe_fp16_, 8>(core_info.arch_info.value, 40, 40, 4);
}

TEST(ScalarPatch16PatchEmbeddingPack3d, S8C5) {
    auto core_info                                      = SpineCoreInfo();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info.arch_info.fields.core_ext_info.fields.ime = 0;
    run_patch16_case<int8_t, int8_t, 16>(core_info.arch_info.value, 5, 7, 5);
}

TEST(ScalarPatch16PatchEmbeddingPack3d, S8C4FastPathShape) {
    auto core_info                                      = SpineCoreInfo();
    core_info.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_info.arch_info.fields.core_ext_info.fields.ime = 0;
    run_patch16_case<int8_t, int8_t, 16>(core_info.arch_info.value, 40, 40, 4);
}

}  // namespace test
}  // namespace mlir::speir::spekernel
