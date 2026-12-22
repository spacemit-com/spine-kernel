// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_mmt4d_quantize.cc
 * @brief Optimized unit tests for IME1 MMT4D quantized matrix multiplication kernels
 *
 * This file contains parameterized tests for the IME1 (Int8 Matrix Engine 1)
 * MMT4D quantized matrix multiplication kernels. The tests verify correctness
 * by comparing IME1 kernel outputs against scalar reference implementations.
 *
 * Test Coverage:
 * - Kernel blocks: m4n16k8, m8n16k8, m8n8k8, m16n8k8
 * - Data types: s8s8s8, s8s8s32, s8s8f32, s8s8f16, u8u8u8, u8u8f32
 * - Epilogue types: NONE, ADD_BIAS_MINMAXCLIP_REQUANT, ADD_BIAS_MINMAXCLIP_DEQUANT,
 *   ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT, HP_ADD_BIAS_MINMAXCLIP_REQUANT,
 *   HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT
 * - Test configurations:
 *   * r0_b0: no row_sum, no bias (baseline)
 *   * r0_b1: no row_sum, with bias
 *   * r1_b1: with row_sum, with bias (full epilogue)
 *
 * Boundary Value Test Cases (22 cases):
 * The test cases are carefully selected to cover boundary conditions where
 * matrix dimensions (M, N, K) are around kernel block sizes (mb, nb, kb):
 * - Category 1 (<<<): All dimensions smaller than block sizes
 * - Category 2 (=<<, <=<, <<=): One dimension equals block size
 * - Category 3 (>><, >><, <>): One dimension larger than block size
 * - Category 4 (=<=, ==<, <=): Two dimensions equal block sizes
 * - Category 5 (===): All dimensions equal block sizes
 * - Category 6: Partial blocks and large sizes for stress testing
 */

#include "spe_kernel_cxx_v2.h"
#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type,
          bool   has_row_sum,
          bool   has_bias>
class Ime1Mmt4dQuantizeTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t M, N, K;
        std::tie(M, N, K) = GetParam();

        using BIAS_SCALE_TYPE = EpilogueScaleType<epilogue_type>;

        int64_t kb         = kernel_block::kb;
        int64_t mb         = kernel_block::mb;
        int64_t nb         = kernel_block::nb;
        int64_t kc         = std::ceil(static_cast<double>(K) / kb);
        int64_t mc         = std::ceil(static_cast<double>(M) / mb);
        int64_t nc         = std::ceil(static_cast<double>(N) / nb);
        int64_t lhs_offset = 0;
        int64_t rhs_offset = 0;
        int64_t out_offset = 0;
        int64_t lhs_size   = mc * mb * kc * kb;
        int64_t rhs_size   = nc * nb * kc * kb;
        int64_t out_size   = mc * mb * nc * nb;

        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

        // Fix zero points for deterministic testing
        int32_t lhs_zero_point = 1;
        int32_t rhs_zero_point = 3;
        int32_t out_zero_point = 2;

        std::vector<int32_t>         rows_sum          = std::move(generateRandomNumbers<int32_t>(mc * mb));
        std::vector<int32_t>         cols_sum          = std::move(generateRandomNumbers<int32_t>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> scale             = std::move(generateRandomNumbers<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<BIAS_SCALE_TYPE> bias              = std::move(generateRandomNumbers<BIAS_SCALE_TYPE>(nc * nb));
        std::vector<lhs_type>        lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type>        rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));

        if constexpr (std::is_same_v<out_type, _spe_fp16_>) {
            // Keep finite interior values as well as clipped outputs.
            for (size_t i = 0; i < scale.size(); ++i) {
                scale[i] = static_cast<BIAS_SCALE_TYPE>(0.0005f + (i % 8) * 0.0001f);
            }
        }

        std::vector<out_type> out_tensor_values(out_size, 0);
        std::vector<out_type> ref_tensor_values(out_size, 0);

        spe_epilogue_params_t<float> epilogue;
        if constexpr (has_row_sum) {
            epilogue.parameters.MMT4D.rows_sum          = rows_sum.data();
            epilogue.parameters.MMT4D.rows_sum_stride_0 = mb * sizeof(int32_t);
            epilogue.parameters.MMT4D.rows_sum_stride_1 = sizeof(int32_t);
        } else {
            epilogue.parameters.MMT4D.rows_sum          = nullptr;
            epilogue.parameters.MMT4D.rows_sum_stride_0 = 0;
            epilogue.parameters.MMT4D.rows_sum_stride_1 = 0;
        }
        epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
        epilogue.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
        epilogue.parameters.MMT4D.cols_sum_stride_1          = sizeof(int8_t);
        epilogue.parameters.ReQuantAndDeQuant.zero_point     = lhs_zero_point;
        epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.ReQuantAndDeQuant.scale_stride_1 = sizeof(BIAS_SCALE_TYPE);
        epilogue.parameters.InplaceAddOrMul.rhs_zero_point   = 4;
        epilogue.parameters.InplaceAddOrMul.rhs_scale        = 1.1;
        epilogue.parameters.InplaceAddOrMul.out_zero_point   = 2;
        epilogue.parameters.InplaceAddOrMul.out_scale        = 1.2;

        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = reinterpret_cast<float *>(bias.data());
            epilogue.parameters.AddBias.bias_stride_0 = nb * sizeof(BIAS_SCALE_TYPE);
            epilogue.parameters.AddBias.bias_stride_1 = sizeof(BIAS_SCALE_TYPE);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
            epilogue.parameters.AddBias.bias_stride_1 = 0;
        }

        epilogue.parameters.MinMaxClip.min_value   = static_cast<int32_t>(numeric_limits_min<out_type>());
        epilogue.parameters.MinMaxClip.max_value   = static_cast<int32_t>(numeric_limits_max<out_type>());
        epilogue.parameters.MinMaxClip.f_min_value = (numeric_limits_min<float>());
        epilogue.parameters.MinMaxClip.f_max_value = (numeric_limits_max<float>());
        if constexpr (std::is_same_v<out_type, _spe_fp16_>) {
            epilogue.parameters.MinMaxClip.f_min_value = -128.0f;
            epilogue.parameters.MinMaxClip.f_max_value = 127.0f;
        }
        std::array<int64_t, 2> lhs_stride = { kc * mb * kb * sizeof(lhs_type), mb * kb * sizeof(lhs_type) };
        std::array<int64_t, 2> rhs_stride = { kc * nb * kb * sizeof(rhs_type), nb * kb * sizeof(rhs_type) };
        std::array<int64_t, 2> out_stride = { mb * nc * nb * sizeof(out_type), nc * nb * sizeof(out_type) };

        auto core_info_ime1                                        = SpineCoreInfo();
        core_info_ime1.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime1.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime1.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME1;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        auto self_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
            core_info_ime1.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
            blockwise_output, epilogue_type);

        auto ref_func = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
            core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), { mb, nb, kb },
            blockwise_output, epilogue_type);
        ASSERT_TRUE(ref_func);
        ASSERT_TRUE(self_func);
        ref_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                 ref_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
        self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                  out_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
        CheckValue(out_tensor_values, ref_tensor_values);
    }
};

template <size_t flags> void CheckRequantChannelPanels() {
    constexpr bool hp      = has_epilogue_flag<flags, spe_epilogue_type::HP_REQUANT>();
    constexpr bool inplace = has_epilogue_flag<flags, spe_epilogue_type::InplaceADD>();
    using Param            = EpilogueScaleType<flags>;
    constexpr int64_t mb = 8, nb = 16, kb = 8, m = mb + 1, n = 2 * nb + 3;
    using Lhs                   = ConstPackedPtr<int8_t, Tile2D<mb, kb>>;
    using Rhs                   = ConstPackedPtr<int8_t, Tile2D<nb, kb>>;
    using Out                   = PackedPtr<int8_t, Tile2D<1, 1>>;
    constexpr int64_t lhs_pitch = mb * kb + 8, rhs_pitch = nb * kb + 16;
    constexpr int64_t row_pitch = n + 5, block_pitch = mb * row_pitch + 8, origin = (mb - 1) * row_pitch + 4;
    constexpr int64_t metadata_pitch = nb + 4;
    alignas(8) std::array<int8_t, 2 * lhs_pitch>     lhs{};
    alignas(8) std::array<int8_t, 3 * rhs_pitch>     rhs{};
    alignas(4) std::array<Param, 4 * metadata_pitch> scale{}, bias{};
    std::array<int32_t, 4 * metadata_pitch>          cols{};
    std::array<int32_t, 3 * (mb + 1)>                rows{};
    for (int64_t i = 0; i < m; ++i) {
        rows[(1 + i / mb) * (mb + 1) + i % mb] = i % 3 + 1;
        lhs[i / mb * lhs_pitch + i % mb * kb]  = i + 1;
    }
    for (int64_t j = 0; j < n; ++j) {
        rhs[j / nb * rhs_pitch + j % nb * kb] = j % 4 + 1;
        const auto index                      = (1 + j / nb) * metadata_pitch + j % nb;
        scale[index]                          = j % 2 + 1;
        bias[index]                           = j % 5 + 1;
        cols[index]                           = j % 3;
    }
    spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4D.rows_sum                   = rows.data();
    epilogue.parameters.MMT4D.rows_sum_stride_0          = (mb + 1) * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum                   = cols.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0          = metadata_pitch * sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = metadata_pitch * sizeof(Param);
    epilogue.parameters.AddBias.bias_stride_0            = metadata_pitch * sizeof(Param);
    epilogue.parameters.MinMaxClip.min_value             = -128;
    epilogue.parameters.MinMaxClip.max_value             = 127;
    if constexpr (inplace) {
        epilogue.parameters.MinMaxClip.f_min_value    = 0.f;
        epilogue.parameters.MinMaxClip.f_max_value    = 32.f;
        epilogue.parameters.InplaceAddOrMul.rhs_scale = .5f;
        epilogue.parameters.InplaceAddOrMul.out_scale = 2.f;
    }
    for (bool with_bias : { true, false }) {
        epilogue.parameters.AddBias.bias = with_bias ? reinterpret_cast<float *>(bias.data()) : nullptr;
        std::array<int8_t, 2 * block_pitch + 8> output{};
        output.fill(-99);
        auto expected = output;
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                const int  dot   = (i + 1) * (j % 4 + 1);
                const int  conv  = (dot + (hp ? 0 : i % 3 + 1 + j % 3)) * (j % 2 + 1) + (with_bias ? j % 5 + 1 : 0);
                const auto index = origin + i / mb * block_pitch - i % mb * row_pitch + j;
                if constexpr (inplace) {
                    output[index]   = static_cast<int8_t>(i - j);
                    expected[index] = 2 * std::clamp(conv, 0, 32) + output[index];
                } else {
                    expected[index] = conv;
                }
            }
        }
        ime1::spe_mmt4d_quantize_v2<Lhs, Rhs, Out, flags>(Lhs(lhs.data()), { lhs_pitch, mb * kb }, Rhs(rhs.data()),
                                                          { rhs_pitch, nb * kb }, Out(output.data() + origin),
                                                          { block_pitch, -row_pitch }, m, n, kb, mb, nb, &epilogue);
        EXPECT_EQ(output, expected) << "flags=" << flags << " with_bias=" << with_bias;
    }
}

TEST(Ime1Mmt4dQuantize, V2RequantPitchedPanelsAndOptionalBias) {
    CheckRequantChannelPanels<EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>();
    CheckRequantChannelPanels<EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>();
}

TEST(Ime1Mmt4dQuantize, V2OrdinaryInplaceAddReadsPitchedResidualAfterConvClip) {
    CheckRequantChannelPanels<EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>();
}

// A distinct ABI test: offsets, independent tile/row pitches, epilogue starts,
// and writes outside logical M/N are not covered by the contiguous cases above.
TEST(Ime1Mmt4dQuantize, F16DequantPreservesPitchedBuffersAndEpilogueStarts) {
    constexpr int64_t mb = 8, nb = 16, kb = 8;
    // Packed input loads require four-byte alignment; output needs two.
    constexpr int64_t lhs_offset = 12, rhs_offset = 20, out_offset = 6;
    constexpr auto    flags = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    SpineArchInfoDef  arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;
    auto kernel = get_spe_mmt4d_quantize_function(arch.value, typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_),
                                                  { mb, nb, kb }, false, flags);
    ASSERT_TRUE(kernel);
#if defined(__riscv_vector)
    using Function =
        decltype(&ime1::spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m8n16k8, false, flags>);
    ASSERT_NE(kernel.target<Function>(), nullptr);
    EXPECT_EQ(*kernel.target<Function>(),
              (&ime1::spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m8n16k8, false, flags>) );
#endif
    bool distinguishes_half_parameters = false;
    for (const auto & geometry : std::vector<std::array<int64_t, 3>>{
             { 1,  1,  1  },
             { 7,  15, 7  },
             { 8,  16, 8  },
             { 9,  17, 9  },
             { 17, 31, 33 }
    }) {
        const auto                   m = geometry[0], n = geometry[1], k = geometry[2];
        const auto                   mc = (m + mb - 1) / mb, nc = (n + nb - 1) / nb, kc = (k + kb - 1) / kb;
        const std::array<int64_t, 2> lhs_stride{ kc * mb * kb + 16, mb * kb };
        const std::array<int64_t, 2> rhs_stride{ kc * nb * kb + 32, nb * kb };
        const int64_t                row_pitch = (n + 5) * sizeof(_spe_fp16_);
        const std::array<int64_t, 2> out_stride{ mb * row_pitch + 16, row_pitch };
        std::vector<int8_t>          lhs(lhs_offset + mc * lhs_stride[0], 0), rhs(rhs_offset + nc * rhs_stride[0], 0);
        const auto                   a_value = [](int64_t i, int64_t j) {
            return int8_t((i * 3 + j * 5) % 17 - 8);
        };
        const auto b_value = [](int64_t i, int64_t j) {
            return int8_t((i * 7 + j * 3) % 19 - 9);
        };
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < k; ++j) {
                lhs[lhs_offset + i / mb * lhs_stride[0] + j / kb * mb * kb + i % mb * kb + j % kb] = a_value(i, j);
            }
        }
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < k; ++j) {
                rhs[rhs_offset + i / nb * rhs_stride[0] + j / kb * nb * kb + i % nb * kb + j % kb] = b_value(i, j);
            }
        }
        const auto           lhs_before = lhs, rhs_before = rhs;
        constexpr int64_t    parameter_pitch = nb + 4, rows_pitch = mb + 4;
        std::vector<float>   scale((nc + 1) * parameter_pitch, 77), bias(scale.size(), 77);
        std::vector<int32_t> cols(scale.size(), 99), rows((mc + 1) * rows_pitch, 99);
        for (int64_t c = 0; c < nc * nb; ++c) {
            const auto index = (1 + c / nb) * parameter_pitch + c % nb;
            scale[index]     = 0.00312345f + (c % 3) * 0.000231f;
            bias[index]      = (c - 11) * 0.03127f;
            cols[index]      = c - 5;
        }
        for (int64_t i = 0; i < mc * mb; ++i) {
            rows[(1 + i / mb) * rows_pitch + i % mb] = 2 * i - 7;
        }
        for (bool with_bias : { false, true }) {
            for (bool with_rows : { false, true }) {
                SCOPED_TRACE(::testing::Message() << m << ',' << n << ',' << k << ',' << with_bias << ',' << with_rows);
                spe_epilogue_params_t<float> epilogue{};
                epilogue.parameters.MMT4D.cols_sum                   = cols.data();
                epilogue.parameters.MMT4D.cols_sum_stride_0          = parameter_pitch * sizeof(int32_t);
                epilogue.parameters.MMT4D.rows_sum                   = with_rows ? rows.data() : nullptr;
                epilogue.parameters.MMT4D.rows_sum_stride_0          = rows_pitch * sizeof(int32_t);
                epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
                epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = parameter_pitch * sizeof(float);
                epilogue.parameters.AddBias.bias                     = with_bias ? bias.data() : nullptr;
                epilogue.parameters.AddBias.bias_stride_0            = parameter_pitch * sizeof(float);
                epilogue.parameters.MinMaxClip.f_min_value           = -0.73127f;
                epilogue.parameters.MinMaxClip.f_max_value           = 1.12345f;
                std::vector<_spe_fp16_> output((out_offset + mc * out_stride[0]) / 2 + 9, _spe_fp16_(71));
                auto                    expected = output;
                for (int64_t i = 0; i < m; ++i) {
                    for (int64_t c = 0; c < n; ++c) {
                        int32_t sum = c - 5 + (with_rows ? 2 * i - 7 : 0);
                        for (int64_t j = 0; j < k; ++j) {
                            sum += int32_t(a_value(i, j)) * b_value(c, j);
                        }
                        const float scale_value  = 0.00312345f + (c % 3) * 0.000231f;
                        const float bias_value   = with_bias ? (c - 11) * 0.03127f : 0.0f;
                        const float product      = float(sum) * scale_value;
                        float       value        = std::clamp(product + bias_value, -0.73127f, 1.12345f);
                        const float half_product = float(sum) * float(_spe_fp16_(scale_value));
                        const auto  half_value =
                            _spe_fp16_(std::clamp(half_product + float(_spe_fp16_(bias_value)), -0.73127f, 1.12345f));
                        distinguishes_half_parameters |= float(_spe_fp16_(value)) != float(half_value);
                        expected[(out_offset + i / mb * out_stride[0] + i % mb * out_stride[1]) / 2 + c] =
                            _spe_fp16_(value);
                    }
                }
                kernel(lhs.data(), lhs_offset, lhs_stride, rhs.data(), rhs_offset, rhs_stride, output.data(),
                       out_offset, out_stride, m, n, k, mb, nb, &epilogue);
                for (size_t i = 0; i < output.size(); ++i) {
                    EXPECT_EQ(float(output[i]), float(expected[i])) << i;
                }
                EXPECT_EQ(lhs, lhs_before);
                EXPECT_EQ(rhs, rhs_before);
            }
        }
    }
    EXPECT_TRUE(distinguishes_half_parameters);
}

/**
 * @brief Returns optimized boundary value test cases for IME1 MMT4D kernels
 *
 * Test cases are selected to cover boundary conditions around kernel block sizes:
 * - m4n16k8: mb=4, nb=16, kb=8
 * - m8n16k8: mb=8, nb=16, kb=8
 * - m8n8k8:  mb=8, nb=8, kb=8
 * - m16n8k8: mb=16, nb=8, kb=8
 *
 * Boundary values: 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64
 */
std::vector<std::tuple<int64_t, int64_t, int64_t>> ime1_generate_mmt4d_quantize_cases() {
    return {
        // Category 1: <<< (all dimensions smaller than block sizes)
        { 1,  1,  1  }, // Minimum valid size
        { 2,  4,  4  }, // Small dimensions
        { 3,  7,  7  }, // Near block boundaries from below

        // Category 2: Single dimension equals block size (=<<, <=<, <<=)
        { 4,  4,  4  }, // M = mb (for m4n16k8)
        { 8,  4,  4  }, // M = mb (for m8n16k8/m8n8k8)
        { 16, 4,  4  }, // M = mb (for m16n8k8)
        { 2,  8,  4  }, // N = nb (for m8n8k8/m16n8k8)
        { 2,  16, 4  }, // N = nb (for m4n16k8/m8n16k8)
        { 2,  4,  8  }, // K = kb (for all kernels)

        // Category 3: Single dimension larger than block size (>><, >><, <>)
        { 32, 4,  4  }, // M > mb (multiple M blocks)
        { 2,  32, 4  }, // N > nb (multiple N blocks)
        { 2,  4,  16 }, // K > kb (multiple K blocks)

        // Category 4: Two dimensions equal block sizes (=<=, ==<, <=)
        { 4,  8,  4  }, // M = mb (m4n16k8), N = nb (m8n8k8)
        { 4,  4,  8  }, // M = mb (m4n16k8), K = kb
        { 2,  8,  8  }, // N = nb, K = kb (for m8n8k8/m16n8k8)

        // Category 5: All dimensions equal block sizes (===)
        { 4,  8,  8  }, // Perfect match for m4n16k8 block
        { 8,  16, 8  }, // Perfect match for m8n16k8 block
        { 16, 8,  8  }, // Perfect match for m16n8k8 block

        // Category 6: Partial blocks and large sizes
        { 5,  9,  9  }, // Just above block sizes (partial blocks)
        { 7,  15, 7  }, // Near block boundaries
        { 32, 32, 32 }, // Medium large sizes
        { 64, 64, 64 }, // Large sizes for stress testing
    };
}

std::string ime1_generate_mmt4d_quantize_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t>> & info) {
    auto M = std::get<0>(info.param);
    auto N = std::get<1>(info.param);
    auto K = std::get<2>(info.param);

    return "_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
}

#define REGISTER_MMT4D_QUANTIZE_TEST(NAME, LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, EPILOGUE,       \
                                     ROWSUM_NULL, BIAS_NULL)                                                      \
    using Ime1Mmt4dQuantize_##NAME = Ime1Mmt4dQuantizeTest<LHS_TYPE, RHS_TYPE, OUT_TYPE, KERNEL_BLOCK, BLOCKWISE, \
                                                           EPILOGUE, ROWSUM_NULL, BIAS_NULL>;                     \
    TEST_P(Ime1Mmt4dQuantize_##NAME, _) {}                                                                        \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime1Mmt4dQuantize_##NAME,                                                 \
                             ::testing::ValuesIn(ime1_generate_mmt4d_quantize_cases()),                           \
                             ime1_generate_mmt4d_quantize_cases_name);

// ============================================================================
// Test Suite: r0_b0 (no row_sum, no bias) - Baseline tests
// ============================================================================

// m8n16k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m8n16k8_exact_bias_clip_dq_r0_b0,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m8n16k8_exact_bias_clip_dq_r0_b0,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_hp_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_hp_bias_clip_inplace_add_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m8n16k8_exact_bias_clip_rq_r0_b0,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8f32_m8n16k8_exact_bias_clip_dq_r0_b0,
                             uint8_t,
                             uint8_t,
                             float,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             false);

// m4n16k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m4n16k8_exact_hp_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m4n16k8_exact_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m4n16k8_exact_bias_clip_rq_r0_b0,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

// m8n8k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n8k8_exact_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m8n8k8_exact_bias_clip_rq_r0_b0,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n8k8_exact_hp_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

// m16n8k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n8k8_exact_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n8k8_exact_hp_bias_clip_rq_r0_b0,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n8k8_exact_bias_clip_rq_r0_b0,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             false);

// No epilogue tests (s32 output)
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m8n16k8_exact_none_r0_b0,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_NONE,
                             false,
                             false);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n8k8_exact_none_r0_b0,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_NONE,
                             false,
                             false);

// ============================================================================
// Test Suite: r0_b1 (no row_sum, with bias)
// ============================================================================

// m8n16k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m8n16k8_exact_bias_clip_dq_r0_b1,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m8n16k8_exact_bias_clip_dq_r0_b1,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_hp_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_hp_bias_clip_inplace_add_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m8n16k8_exact_bias_clip_rq_r0_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8f32_m8n16k8_exact_bias_clip_dq_r0_b1,
                             uint8_t,
                             uint8_t,
                             float,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             false,
                             true);

// m4n16k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m4n16k8_exact_hp_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m4n16k8_exact_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m4n16k8_exact_bias_clip_rq_r0_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

// m8n8k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n8k8_exact_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m8n8k8_exact_bias_clip_rq_r0_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n8k8_exact_hp_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

// m16n8k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n8k8_exact_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n8k8_exact_hp_bias_clip_rq_r0_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n8k8_exact_bias_clip_rq_r0_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             false,
                             true);

// No epilogue tests (s32 output)
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m8n16k8_exact_none_r0_b1,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_NONE,
                             false,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n8k8_exact_none_r0_b1,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_NONE,
                             false,
                             true);

// ============================================================================
// Test Suite: r1_b1 (with row_sum, with bias) - Full epilogue tests
// ============================================================================

// m8n16k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8f32_m8n16k8_exact_bias_clip_dq_r1_b1,
                             int8_t,
                             int8_t,
                             float,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8f16_m8n16k8_exact_bias_clip_dq_r1_b1,
                             int8_t,
                             int8_t,
                             _spe_fp16_,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_hp_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_hp_bias_clip_inplace_add_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n16k8_exact_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m8n16k8_exact_bias_clip_rq_r1_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8f32_m8n16k8_exact_bias_clip_dq_r1_b1,
                             uint8_t,
                             uint8_t,
                             float,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                             true,
                             true);

// m4n16k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m4n16k8_exact_hp_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m4n16k8_exact_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m4n16k8_exact_bias_clip_rq_r1_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m4n16k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

// m8n8k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n8k8_exact_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m8n8k8_exact_bias_clip_rq_r1_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m8n8k8_exact_hp_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m8n8k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

// m16n8k8 block tests
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n8k8_exact_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s8_m16n8k8_exact_hp_bias_clip_rq_r1_b1,
                             int8_t,
                             int8_t,
                             int8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(u8u8u8_m16n8k8_exact_bias_clip_rq_r1_b1,
                             uint8_t,
                             uint8_t,
                             uint8_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                             true,
                             true);

// No epilogue tests (s32 output)
REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m8n16k8_exact_none_r1_b1,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m8n16k8,
                             false,
                             EPILOGUE_TYPE_NONE,
                             true,
                             true);

REGISTER_MMT4D_QUANTIZE_TEST(s8s8s32_m16n8k8_exact_none_r1_b1,
                             int8_t,
                             int8_t,
                             int32_t,
                             spe_kernel_block_m16n8k8,
                             false,
                             EPILOGUE_TYPE_NONE,
                             true,
                             true);

}  // namespace test
}  // namespace mlir::speir::spekernel
