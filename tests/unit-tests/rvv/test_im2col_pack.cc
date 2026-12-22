// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_im2col_pack.cc
 * @brief RVV im2col + 2D pack combined operation test suite.
 *
 * Tests the fused image-to-column transformation followed by 2D packing.
 * Verifies the combined kernel against sequential scalar im2col and pack
 * operations.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type,
          typename out_type,
          size_t  mb,
          size_t  kb,
          size_t  kernel_h,
          size_t  kernel_w,
          size_t  stride_h,
          size_t  stride_w,
          size_t  dilation_h,
          size_t  dilation_w,
          int64_t channel>
class RvvIm2colPack2dTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t oh, ow;
        std::tie(oh, ow)          = GetParam();
        int64_t in_element_bytes  = sizeof(in_type);
        int64_t out_element_bytes = sizeof(out_type);

        int64_t output_count = oh * ow;
        int64_t hi           = 1 + (kernel_h - 1) * dilation_h + (oh - 1) * stride_h;
        int64_t wi           = 1 + (kernel_w - 1) * dilation_w + (ow - 1) * stride_w;
        int64_t in_stride_0  = in_element_bytes * wi * channel;
        int64_t in_stride_1  = in_element_bytes * channel;
        int64_t out_size_0   = ceil((float) output_count / mb);
        int64_t out_size_1   = ceil((float) (kernel_h * kernel_w * channel) / kb);
        int64_t out_size_2   = mb;
        int64_t out_size_3   = kb;
        int64_t out_stride_0 = out_element_bytes * mb * kb * out_size_1;
        int64_t out_stride_1 = out_element_bytes * mb * kb;

        int64_t               in_size              = hi * wi * (channel + kb - 1) / kb * kb;
        int64_t               out_size             = out_size_0 * out_size_1 * mb * kb;
        std::vector<in_type>  input_tensor_values  = std::move(generateRandomNumbers<in_type>(in_size));
        std::vector<out_type> output_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        std::vector<out_type> ref_tensor_values    = std::move(generateRandomNumbers<out_type>(out_size));

        int64_t               pad_value = 1;
        std::vector<out_type> pad_tensor_values(kb, pad_value);

        const std::array<int64_t, 3> in_shape_array   = { hi, wi, channel };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_shape_array  = { oh, ow, channel };
        const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        auto ref_func = mlir::speir::spekernel::get_spe_im2col_pack_2d_function(
            core_info_scalar.arch_info.value, in_element_bytes, out_element_bytes, mb, kb, { kernel_h, kernel_w },
            { stride_h, stride_w }, { dilation_h, dilation_w });
        if constexpr (std::is_same_v<in_type, _spe_fp16_>) {
            // The FP16 3x4 path falls back to scalar v1, so use scalar v2 as the reference.
            using Layout = PackedPtr<std::array<std::byte, sizeof(out_type)>, Tile2D<mb, kb>>;
            ref_func     = get_spe_im2col_pack_2d_function_v2(0, typeid(Layout), { kernel_h, kernel_w },
                                                              { stride_h, stride_w }, { dilation_h, dilation_w });
            ASSERT_TRUE(ref_func);
        }
        auto self_func = mlir::speir::spekernel::get_spe_im2col_pack_2d_function(
            core_info_rvv.arch_info.value, in_element_bytes, out_element_bytes, mb, kb, { kernel_h, kernel_w },
            { stride_h, stride_w }, { dilation_h, dilation_w });

        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_shape_array.data(), out_shape_array.data(), 0, 0, 0, 0, (int64_t) 0, output_count,
                 (out_type *) pad_tensor_values.data());
        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_shape_array.data(), out_shape_array.data(), 0, 0, 0, 0, (int64_t) 0,
                  output_count, (out_type *) pad_tensor_values.data());
        CheckValue(output_tensor_values, ref_tensor_values);
    }
};

/**
 * @brief Generate optimized im2col_pack_2d test cases (~20 cases)
 *
 * Test cases support h * w % 8 == 0 (MB alignment requirement)
 * Covers boundary values: small, block-aligned, block+1, 2x, 4x, large
 */
std::vector<std::tuple<int64_t, int64_t>> rvv_generate_im2col_pack_2d_cases() {
    return {
        // Small cases (boundary)
        { 1,   8   },
        { 7,   8   },
        { 8,   8   },

        // Block-aligned (8) and near-boundary
        { 8,   16  },
        { 16,  8   },
        { 16,  16  },

        // Block+1 cases
        { 9,   16  },
        { 17,  8   },

        // 2x block (16) variations
        { 16,  32  },
        { 32,  16  },

        // 4x block (32) variations
        { 32,  32  },
        { 32,  64  },
        { 64,  32  },

        // Large non-aligned cases
        { 49,  48  },
        { 48,  65  },
        { 48,  129 },

        // Large aligned cases
        { 64,  64  },
        { 112, 112 },
        { 128, 64  },
        { 64,  128 },
    };
}

std::vector<std::tuple<int64_t, int64_t>> rvv_generate_patch_im2col_pack_2d_cases() {
    return {
        { 1,  1  },
        { 1,  15 },
        { 4,  4 },
        { 5,  7 },
        { 16, 16 },
        { 40, 40 },
    };
}

std::string rvv_generate_im2col_pack_2d_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    int64_t h = std::get<0>(info.param);
    int64_t w = std::get<1>(info.param);
    return "oh" + std::to_string(h) + "_ow" + std::to_string(w);
}

#define REGISTER_RVV_IM2COL_PACK_2D_TEST(NAME, IN_TYPE, OUT_TYPE, MB, KB, KH, KW, SH, SW, DH, DW, CO, CASES)   \
    using RvvIm2colPack2d_##NAME = RvvIm2colPack2dTest<IN_TYPE, OUT_TYPE, MB, KB, KH, KW, SH, SW, DH, DW, CO>; \
    TEST_P(RvvIm2colPack2d_##NAME, _) {}                                                                       \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvIm2colPack2d_##NAME, ::testing::ValuesIn(CASES),                    \
                             rvv_generate_im2col_pack_2d_cases_name);

// s8s8 m8n8 k7x8 - ResNet stem configuration
REGISTER_RVV_IM2COL_PACK_2D_TEST(f32f32_m16k8_k8x8_s8x8_d1x1_c4,
                                 float,
                                 float,
                                 16,
                                 8,
                                 8,
                                 8,
                                 8,
                                 8,
                                 1,
                                 1,
                                 4,
                                 rvv_generate_patch_im2col_pack_2d_cases())

REGISTER_RVV_IM2COL_PACK_2D_TEST(f32f32_m16k8_k16x16_s16x16_d1x1_c4,
                                 float,
                                 float,
                                 16,
                                 8,
                                 16,
                                 16,
                                 16,
                                 16,
                                 1,
                                 1,
                                 4,
                                 rvv_generate_patch_im2col_pack_2d_cases())

REGISTER_RVV_IM2COL_PACK_2D_TEST(s8s8_m8n8_k7x8_s2x2_d1x1_c4,
                                 int8_t,
                                 int8_t,
                                 8,
                                 8,
                                 7,
                                 8,
                                 2,
                                 2,
                                 1,
                                 1,
                                 4,
                                 rvv_generate_im2col_pack_2d_cases())

REGISTER_RVV_IM2COL_PACK_2D_TEST(f16f16_m16k8_k3x4_s2x2_d1x1_c4,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 16,
                                 8,
                                 3,
                                 4,
                                 2,
                                 2,
                                 1,
                                 1,
                                 4,
                                 rvv_generate_im2col_pack_2d_cases())

}  // namespace test
}  // namespace mlir::speir::spekernel
