// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_repack.cc
 * @brief RVV matrix repack operation test suite.
 *
 * Tests repacking between different tiled matrix layouts (e.g., changing MB or
 * NB tile sizes). Validates output layout correctness against scalar reference.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename in_out_elements_type, size_t DST_MB, size_t DST_NB>
class RvvRepackTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t src_mc, src_nc;
        std::tie(src_mc, src_nc) = GetParam();

        const int64_t src_mb                = 8;
        const int64_t src_nb                = 8;
        int64_t       pad_value             = 1;
        int64_t       in_out_elements_bytes = sizeof(in_out_elements_type);

        int64_t in_stride_0 = in_out_elements_bytes * src_nc * src_nb * src_mb;
        int64_t in_stride_1 = in_out_elements_bytes * src_mb * src_nb;

        int64_t out_size_0 = ceil((float) src_mc / (DST_MB / src_mb));
        int64_t out_size_1 = ceil((float) src_nc / (DST_NB / src_nb));
        int64_t out_size_2 = DST_MB;
        int64_t out_size_3 = DST_NB;

        int64_t out_stride_0 = in_out_elements_bytes * DST_MB * DST_NB * out_size_1;
        int64_t out_stride_1 = in_out_elements_bytes * DST_MB * DST_NB;

        std::vector<in_out_elements_type> input_tensor_values =
            std::move(generateRandomNumbers<in_out_elements_type>(src_mc * src_nc * src_mb * src_nb));
        std::vector<in_out_elements_type> output_tensor_values(out_size_0 * out_size_1 * DST_MB * DST_NB, 55);
        std::vector<in_out_elements_type> ref_tensor_values(out_size_0 * out_size_1 * DST_MB * DST_NB, -55);

        const std::array<int64_t, 2> in_size_array    = { src_mc, src_nc };
        const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
        const std::array<int64_t, 4> out_size_array   = { out_size_0, out_size_1, out_size_2, out_size_3 };
        const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;

        auto self_func = mlir::speir::spekernel::get_spe_repack_function(core_info_rvv.arch_info.value,
                                                                         in_out_elements_bytes, DST_MB, DST_NB);
        auto ref_func  = mlir::speir::spekernel::get_spe_repack_function(core_info_scalar.arch_info.value,
                                                                         in_out_elements_bytes, DST_MB, DST_NB);

        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_size_array, out_size_array, (in_out_elements_type *) &pad_value);
        ref_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, ref_tensor_values.data(), (int64_t) 0,
                 out_stride_array, in_size_array, out_size_array, (in_out_elements_type *) &pad_value);

        CheckValue<in_out_elements_type>(output_tensor_values, ref_tensor_values);
    }
};

/**
 * @brief Generate optimized repack test cases (~15 cases)
 *
 * Covers boundary values for source matrix dimensions
 * src_mc and src_nc are in terms of source block counts
 */
std::vector<std::tuple<int64_t, int64_t>> rvv_generate_repack_cases() {
    return {
        // Small source blocks
        { 1,  1  },
        { 1,  4  },
        { 3,  3  },
        { 4,  1  },
        { 4,  4  },
        { 5,  3  },

        // Near 8-block boundary
        { 7,  8  },
        { 8,  7  },
        { 8,  8  },

        // 2x boundary (16)
        { 8,  16 },
        { 16, 8  },
        { 16, 16 },

        // 4x boundary (32)
        { 16, 32 },
        { 32, 16 },

        // Large cases
        { 32, 32 },
        { 64, 16 },
        { 16, 64 },
    };
}

std::string rvv_generate_repack_cases_name(const ::testing::TestParamInfo<std::tuple<int64_t, int64_t>> & info) {
    int64_t M = std::get<0>(info.param);
    int64_t N = std::get<1>(info.param);
    return "M" + std::to_string(M) + "_N" + std::to_string(N);
}

#define REGISTER_RVV_REPACK_TEST(NAME, IN_OUT_ELEMENTS_TYPE, DST_MB, DST_NB)                                \
    using RvvRepack_##NAME = RvvRepackTest<IN_OUT_ELEMENTS_TYPE, DST_MB, DST_NB>;                           \
    TEST_P(RvvRepack_##NAME, _) {}                                                                          \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, RvvRepack_##NAME, ::testing::ValuesIn(rvv_generate_repack_cases()), \
                             rvv_generate_repack_cases_name);

// int8_t: 8x8 -> 32x16 (4x expansion in both dimensions)
REGISTER_RVV_REPACK_TEST(x8mb32nb16, int8_t, 32, 16);

// int8_t: 8x8 -> 16x16 (2x expansion)
REGISTER_RVV_REPACK_TEST(x8mb16nb16, int8_t, 16, 16);

// fp16: 8x8 -> 16x8 (2x expansion in M)
REGISTER_RVV_REPACK_TEST(x16mb16nb8, _spe_fp16_, 16, 8);

}  // namespace test
}  // namespace mlir::speir::spekernel
