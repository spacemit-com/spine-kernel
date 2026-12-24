// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_pack.cc
 * @brief RVV matrix pack operation test suite.
 *
 * Tests 2D matrix packing into tiled MB×NB format for various element widths,
 * permutation modes, and matrix dimensions. Validates packed layout against
 * scalar reference.
 */

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_type, typename out_type, size_t MB, size_t NB, bool Perm_inner, bool Perm_outer>
class RvvPackTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t in_size_0, in_size_1;
        std::tie(in_size_0, in_size_1) = GetParam();
        int64_t pad_value              = 1;
        int64_t in_element_bytes       = sizeof(in_type);
        int64_t out_element_bytes      = sizeof(out_type);

        int64_t in_stride_0 = in_element_bytes * in_size_1;
        int64_t in_stride_1 = in_element_bytes;
        int64_t out_size_0  = ceil((float) in_size_0 / MB);
        int64_t out_size_1  = ceil((float) in_size_1 / NB);
        int64_t out_size_2  = MB;
        int64_t out_size_3  = NB;

        if (Perm_outer) {
            out_size_0 = ceil((float) in_size_1 / NB);
            out_size_1 = ceil((float) in_size_0 / MB);
        }
        out_size_0 = generateRandomNumbers<int64_t>(std::max((int64_t) 1, out_size_0 - 3), out_size_0 + 3, 1)[0];
        out_size_1 = generateRandomNumbers<int64_t>(std::max((int64_t) 1, out_size_1 - 3), out_size_1 + 3, 1)[0];

        if (Perm_inner) {
            out_size_2 = NB;
            out_size_3 = MB;
        }
        int64_t out_stride_0 = out_element_bytes * MB * NB * out_size_1;
        int64_t out_stride_1 = out_element_bytes * MB * NB;

        std::vector<in_type>  input_tensor_values = std::move(generateRandomNumbers<in_type>(in_size_0 * in_size_1));
        std::vector<out_type> output_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));
        std::vector<out_type> ref_tensor_values =
            std::move(generateRandomNumbers<out_type>(out_size_0 * out_size_1 * MB * NB));

        const std::array<int64_t, 2> in_size_array    = { in_size_0, in_size_1 };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_size_array   = { out_size_0, out_size_1, out_size_2, out_size_3 };
        const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;

        using Tile  = std::conditional_t<Perm_inner, Tile2D_T<MB, NB>, Tile2D<MB, NB>>;
        using Outer = std::conditional_t<Perm_outer, ColMajor, RowMajor>;
        using Src   = ConstPackedPtr<in_type, Tile2D<1, 1>>;
        using Out   = PackedPtr<out_type, Tile, Outer>;
        std::vector<out_type> pad_tensor_values((in_size_1 + NB - 1) / NB * NB, pad_value);
        auto self_func = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info_rvv.arch_info.value);
        auto ref_func  = mlir::speir::spekernel::get_spe_pack_function_v2<Src, Out>(core_info_scalar.arch_info.value);
        ASSERT_TRUE(self_func && ref_func);

        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_size_array, out_size_array, pad_tensor_values.data());
        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_size_array, out_size_array, pad_tensor_values.data());
        CheckValue<out_type>(output_tensor_values, ref_tensor_values);
    }
};

/**
 * @brief Generate optimized pack test cases (~15 cases)
 *
 * Covers boundary values: 1, block-1, block, block+1, 2x, 4x, large
 * Block size is typically 8 or 16 for RVV operations
 */
std::vector<std::tuple<int64_t, int64_t>> rvv_generate_pack_cases() {
    return {
        // Single element (minimum)
        { 1,   1   },

        // Block-1 (7) - near boundary
        { 7,   7   },
        { 7,   8   },
        { 8,   7   },

        // Block (8) - aligned
        { 8,   8   },
        { 8,   16  },
        { 16,  8   },

        // Block+1 (9) - just over boundary
        { 9,   9   },
        { 9,   16  },

        // 2x block (16)
        { 16,  16  },
        { 16,  32  },
        { 32,  16  },

        // 4x block (32)
        { 32,  32  },

        // Large non-aligned (representing real workloads)
        { 64,  64  },
        { 127, 127 },
    };
}

std::string rvv_generate_pack_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    int64_t M = std::get<0>(info.param);
    int64_t N = std::get<1>(info.param);
    return "M" + std::to_string(M) + "_N" + std::to_string(N);
}

#define REGISTER_RVV_PACK_TEST(NAME, IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT)                      \
    using RvvPack_##NAME = RvvPackTest<IN_TYPE, OUT_TYPE, MB, NB, PERM_IN, PERM_OUT>;                   \
    TEST_P(RvvPack_##NAME, _) {}                                                                        \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvPack_##NAME, ::testing::ValuesIn(rvv_generate_pack_cases()), \
                             rvv_generate_pack_cases_name);

// int8_t tests - 1 byte elements
REGISTER_RVV_PACK_TEST(x8x8m8n8in0out0, int8_t, int8_t, 8, 8, false, false);
REGISTER_RVV_PACK_TEST(x8x8m8n8in0out1, int8_t, int8_t, 8, 8, false, true);
REGISTER_RVV_PACK_TEST(x8x8m8n8in1out0, int8_t, int8_t, 8, 8, true, false);
REGISTER_RVV_PACK_TEST(x8x8m8n8in1out1, int8_t, int8_t, 8, 8, true, true);

// fp16 tests - 2 byte elements
REGISTER_RVV_PACK_TEST(x16x16m8n8in0out0, _spe_fp16_, _spe_fp16_, 8, 8, false, false);
REGISTER_RVV_PACK_TEST(x16x16m8n8in1out0, _spe_fp16_, _spe_fp16_, 8, 8, true, false);

// int32_t tests - 4 byte elements
REGISTER_RVV_PACK_TEST(x32x32m8n8in0out0, int32_t, int32_t, 8, 8, false, false);

}  // namespace test
}  // namespace mlir::speir::spekernel
