// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_direct_conv2d_f16f16.cc
 * @brief IME2 direct convolution with FP16 data type test suite.
 *
 * Tests the direct_conv2d kernel for the IME2 accelerator with float16 input, weight, and output
 * types (f16f16f16). Covers kernel sizes 3x3, strides 1x1 and 2x2, dilation 1x1, and various
 * epilogue configurations (bias, min/max clip). Skips automatically if the hardware VLENB does not
 * match the required value.
 */

#include "test_utils.h"

namespace mlir::speir::spekernel {
namespace test {

/**
 * @brief Test fixture for IME2 direct convolution with FP16 data type.
 *
 * This test validates the direct_conv2d kernel for IME2 architecture with:
 * - VLENB=128 (vector register length in bytes)
 * - FP16 input/output types (f16f16f16)
 * - Various convolution parameters (kernel, stride, dilation)
 * - Various epilogue configurations (bias, min/max clip)
 *
 * The test compares IME2 implementation against scalar reference implementation.
 * Note: Requires __riscv_vlenb() == 128, otherwise test is skipped.
 */
template <int64_t vlenb,
          typename feature_type,
          typename weight_type,
          typename out_type,
          typename kernel_block,
          size_t slide_h,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w,
          size_t epilogue_type,
          bool   has_bias>
class Ime2DirectConv2dTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t B, H, M, N, K;
        std::tie(B, H, M, N, K) = GetParam();

        using BIAS_TYPE = EpilogueBiasType<epilogue_type>;

        // Kernel block dimensions
        int64_t mr = kernel_block::mb;  // 16
        int64_t nr = kernel_block::nb;  // 32
        int64_t kr = kernel_block::kb;  // 8

        int64_t b = B;
        int64_t h = H;
        int64_t m = M;
        int64_t n = N;
        int64_t k = K;

        int64_t m_start        = 0;
        int64_t n_start        = 0;
        int64_t feature_offset = 0;
        int64_t weight_offset  = 0;
        int64_t out_offset     = 0;

        int64_t mc = std::ceil(static_cast<double>(m) / mr);
        int64_t nc = std::ceil(static_cast<double>(n) / nr);
        int64_t kc = std::ceil(static_cast<double>(k) / kr);

        int64_t feature_batch_stride = (h + 2) * (mc + 1) * mr * kc * kr;
        int64_t oc_stride            = kc * kr * kernel_h * kernel_w;
        int64_t output_batch_stride  = h * m * n;

        // Generate test data
        std::vector<feature_type> feature = std::move(generateRandomNumbers<feature_type>(b * feature_batch_stride));
        std::vector<weight_type>  weight  = std::move(generateRandomNumbers<weight_type>(nc * nr * oc_stride));
        std::vector<out_type>     out(b * output_batch_stride);
        std::vector<out_type>     out_ref(b * output_batch_stride);

        std::array<int64_t, 4> feature_stride = { static_cast<int64_t>((h + 2) * mr * (mc + 1) * kr * kc *
                                                                       sizeof(feature_type)),
                                                  static_cast<int64_t>(mr * (mc + 1) * kr * kc * sizeof(feature_type)),
                                                  static_cast<int64_t>(kc * kr * mr * sizeof(feature_type)),
                                                  static_cast<int64_t>(mr * kr * sizeof(feature_type)) };

        std::array<int64_t, 4> weight_stride = {
            static_cast<int64_t>(kr * kc * kernel_h * kernel_w * nr * sizeof(weight_type)),
            static_cast<int64_t>(kernel_h * kernel_w * nr * kr * sizeof(weight_type)),
            static_cast<int64_t>(kernel_w * nr * kr * sizeof(weight_type)),
            static_cast<int64_t>(nr * kr * sizeof(weight_type))
        };

        std::array<int64_t, 3> out_stride = { static_cast<int64_t>(h * m * n * sizeof(out_type)),
                                              static_cast<int64_t>(m * n * sizeof(out_type)),
                                              static_cast<int64_t>(n * sizeof(out_type)) };

        std::vector<BIAS_TYPE> bias = std::move(
            generateRandomNumbers<BIAS_TYPE>(static_cast<BIAS_TYPE>(0.0f), static_cast<BIAS_TYPE>(10.0f), nc * nr));

        // Configure epilogue parameters
        spe_epilogue_params_t<float> epilogue;
        if constexpr (has_bias) {
            epilogue.parameters.AddBias.bias          = reinterpret_cast<float *>(bias.data());
            epilogue.parameters.AddBias.bias_stride_0 = nr * sizeof(BIAS_TYPE);
        } else {
            epilogue.parameters.AddBias.bias          = nullptr;
            epilogue.parameters.AddBias.bias_stride_0 = 0;
        }
        epilogue.parameters.MinMaxClip.f_min_value = -65500.0f;
        epilogue.parameters.MinMaxClip.f_max_value = 65500.0f;

        // Setup core info for IME2 (target) and scalar (reference)
        auto core_info_ime2                                        = SpineCoreInfo();
        core_info_ime2.arch_info.fields.vector_info                = __riscv_vlenb();
        core_info_ime2.arch_info.fields.core_ext_info.fields.rvv   = (1 << 0);
        core_info_ime2.arch_info.fields.core_ext_info.fields.ime   = SPE_ARCH_IME2;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

        // Skip test if VLENB doesn't match
        if (__riscv_vlenb() == vlenb) {
            // Get kernel functions
            using Feature  = ConstPackedPtr<feature_type, Tile2D<kernel_block::mb, kernel_block::kb>>;
            using Weight   = ConstPackedPtr<weight_type, Tile2D<kernel_block::nb, kernel_block::kb>>;
            using Output   = PackedPtr<out_type, Tile2D<1, 1>>;
            auto self_func = get_spe_direct_conv2d_function_v2<Feature, Weight, Output>(
                core_info_ime2.arch_info.value, slide_h, { kernel_h, kernel_w }, { stride_h, stride_w },
                { dilation_h, dilation_w }, epilogue_type);

            auto ref_func = get_spe_direct_conv2d_function_v2<Feature, Weight, Output>(
                core_info_scalar.arch_info.value, slide_h, { kernel_h, kernel_w }, { stride_h, stride_w },
                { dilation_h, dilation_w }, epilogue_type);

            // Execute reference and target implementations
            ref_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                     out_ref.data(), out_offset, out_stride, b, h, m, n, k, m_start, n_start, &epilogue);
            self_func(feature.data(), feature_offset, feature_stride, weight.data(), weight_offset, weight_stride,
                      out.data(), out_offset, out_stride, b, h, m, n, k, m_start, n_start, &epilogue);

            // Verify results match
            CheckValue(out, out_ref);
        } else {
            GTEST_SKIP() << "__riscv_vlenb() must equal vlenb!\n";
        }
    }
};

/**
 * @brief Generate comprehensive test cases for direct convolution.
 *
 * Test case selection strategy:
 * - B (batch): Fixed to 1
 * - H (height): Small values to test edge cases
 * - M (output height): Cover <mb, =mb, >mb scenarios
 * - N (output channels): Cover <nb, =nb, >nb scenarios
 * - K (input channels): Cover <kb, =kb, >kb scenarios
 *
 * Categories:
 * 1. Small sizes: Test minimum viable dimensions
 * 2. Block alignment: M around mb=16, N around nb=32
 * 3. Large channels: Test K around and above kb=8
 * 4. Edge cases: Boundary values for all dimensions
 */
std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> ime2_generate_direct_conv2d_cases() {
    return {
        // ===== Category 1: Small sizes =====
        { 1, 1, 1,  16,  8  }, // Minimum viable test
        { 1, 2, 2,  32,  8  }, // Small H/M, exact N=nb

                             // ===== Category 2: M around mb=16 =====
        { 1, 7, 15, 32,  16 }, // M=mb-1
        { 1, 7, 16, 32,  16 }, // M=mb (exact)
        { 1, 7, 17, 32,  16 }, // M=mb+1

                               // ===== Category 3: N around nb=32 =====
        { 1, 7, 7,  16,  16 }, // N<nb
        { 1, 7, 7,  31,  16 }, // N=nb-1
        { 1, 7, 7,  32,  16 }, // N=nb (exact)
        { 1, 7, 7,  33,  16 }, // N=nb+1
        { 1, 7, 7,  64,  16 }, // N=2*nb

                              // ===== Category 4: K around kb=8 =====
        { 1, 7, 7,  32,  7  }, // K=kb-1
        { 1, 7, 7,  32,  8  }, // K=kb (exact)
        { 1, 7, 7,  32,  9  }, // K=kb+1
        { 1, 7, 7,  32,  24 }, // K=3*kb
        { 1, 7, 7,  32,  32 }, // K=4*kb

                              // ===== Category 5: Large size stress test =====
        { 1, 7, 32, 128, 64 }, // Large M/N/K
    };
}

/**
 * @brief Generate test case name for parameterized tests.
 */
std::string ime2_generate_direct_conv2d_cases_name(
    const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t>> & info) {
    auto [B, H, M, N, K] = info.param;
    return "B" + std::to_string(B) + "H" + std::to_string(H) + "M" + std::to_string(M) + "N" + std::to_string(N) + "K" +
           std::to_string(K);
}

namespace {

struct DirectConv2dF16F16Shape {
    int64_t b;
    int64_t h;
    int64_t m;
    int64_t n;
    int64_t k;
};

struct DirectConv2dF16F16Layout {
    static constexpr int64_t mr       = spe_kernel_block_m16n32k8::mb;
    static constexpr int64_t nr       = spe_kernel_block_m16n32k8::nb;
    static constexpr int64_t kr       = spe_kernel_block_m16n32k8::kb;
    static constexpr int64_t kernel_h = 3;
    static constexpr int64_t kernel_w = 3;

    int64_t                mc;
    int64_t                nc;
    int64_t                kc;
    int64_t                feature_batch_stride;
    int64_t                oc_stride;
    int64_t                output_batch_stride;
    std::array<int64_t, 4> feature_stride;
    std::array<int64_t, 4> weight_stride;
    std::array<int64_t, 3> out_stride;
};

DirectConv2dF16F16Layout GetDirectConv2dF16F16Layout(const DirectConv2dF16F16Shape & shape) {
    DirectConv2dF16F16Layout layout;
    layout.mc = (shape.m + DirectConv2dF16F16Layout::mr - 1) / DirectConv2dF16F16Layout::mr;
    layout.nc = (shape.n + DirectConv2dF16F16Layout::nr - 1) / DirectConv2dF16F16Layout::nr;
    layout.kc = (shape.k + DirectConv2dF16F16Layout::kr - 1) / DirectConv2dF16F16Layout::kr;

    layout.feature_batch_stride =
        (shape.h + 2) * (layout.mc + 1) * DirectConv2dF16F16Layout::mr * layout.kc * DirectConv2dF16F16Layout::kr;
    layout.oc_stride = layout.kc * DirectConv2dF16F16Layout::kr * DirectConv2dF16F16Layout::kernel_h *
                       DirectConv2dF16F16Layout::kernel_w;
    layout.output_batch_stride = shape.h * shape.m * shape.n;

    layout.feature_stride = { static_cast<int64_t>(layout.feature_batch_stride * sizeof(_spe_fp16_)),
                              static_cast<int64_t>(DirectConv2dF16F16Layout::mr * (layout.mc + 1) *
                                                   DirectConv2dF16F16Layout::kr * layout.kc * sizeof(_spe_fp16_)),
                              static_cast<int64_t>(layout.kc * DirectConv2dF16F16Layout::kr *
                                                   DirectConv2dF16F16Layout::mr * sizeof(_spe_fp16_)),
                              static_cast<int64_t>(DirectConv2dF16F16Layout::mr * DirectConv2dF16F16Layout::kr *
                                                   sizeof(_spe_fp16_)) };

    layout.weight_stride = {
        static_cast<int64_t>(DirectConv2dF16F16Layout::kr * layout.kc * DirectConv2dF16F16Layout::kernel_h *
                             DirectConv2dF16F16Layout::kernel_w * DirectConv2dF16F16Layout::nr * sizeof(_spe_fp16_)),
        static_cast<int64_t>(DirectConv2dF16F16Layout::kernel_h * DirectConv2dF16F16Layout::kernel_w *
                             DirectConv2dF16F16Layout::nr * DirectConv2dF16F16Layout::kr * sizeof(_spe_fp16_)),
        static_cast<int64_t>(DirectConv2dF16F16Layout::kernel_w * DirectConv2dF16F16Layout::nr *
                             DirectConv2dF16F16Layout::kr * sizeof(_spe_fp16_)),
        static_cast<int64_t>(DirectConv2dF16F16Layout::nr * DirectConv2dF16F16Layout::kr * sizeof(_spe_fp16_))
    };

    layout.out_stride = { static_cast<int64_t>(layout.output_batch_stride * sizeof(_spe_fp16_)),
                          static_cast<int64_t>(shape.m * shape.n * sizeof(_spe_fp16_)),
                          static_cast<int64_t>(shape.n * sizeof(_spe_fp16_)) };
    return layout;
}

void FillDirectConv2dF16F16Data(std::vector<_spe_fp16_> & feature, std::vector<_spe_fp16_> & weight) {
    for (size_t i = 0; i < feature.size(); ++i) {
        const int pattern = static_cast<int>(i % 11) - 5;
        feature[i]        = static_cast<_spe_fp16_>(static_cast<float>(pattern) * 0.125f);
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        const int pattern = static_cast<int>((i * 3) % 13) - 6;
        weight[i]         = static_cast<_spe_fp16_>(static_cast<float>(pattern) * 0.0625f);
    }
}

void FillDirectConv2dF16F16HpBias(std::vector<_spe_fp16_> & bias) {
    static const float values[] = { -9.0f, -3.5f, -1.25f, -0.5f,  0.0f,  0.25f,  1.0f, 3.5f,
                                    6.0f,  9.0f,  12.0f,  -12.0f, 2.25f, -2.75f, 4.5f, -4.25f };
    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<_spe_fp16_>(values[i % (sizeof(values) / sizeof(values[0]))]);
    }
}

void RunIme2DirectConv2dF16F16HpBias(const DirectConv2dF16F16Shape &  shape,
                                     const DirectConv2dF16F16Layout & layout,
                                     std::vector<_spe_fp16_> &        feature,
                                     std::vector<_spe_fp16_> &        weight,
                                     std::vector<_spe_fp16_> &        out,
                                     std::vector<_spe_fp16_> &        bias,
                                     spe_epilogue_params_t<float> &   epilogue,
                                     int64_t                          n_start = 0) {
    auto core_info_ime2                                      = SpineCoreInfo();
    core_info_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_info_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

    auto self_func = get_spe_direct_conv2d_function_v2<
        ConstPackedPtr<_spe_fp16_, Tile2D<DirectConv2dF16F16Layout::mr, DirectConv2dF16F16Layout::kr>>,
        ConstPackedPtr<_spe_fp16_, Tile2D<DirectConv2dF16F16Layout::nr, DirectConv2dF16F16Layout::kr>>,
        PackedPtr<_spe_fp16_, Tile2D<1, 1>>>(core_info_ime2.arch_info.value, 1, { 3, 3 }, { 1, 1 }, { 1, 1 },
                                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    ASSERT_NE(self_func, nullptr);

    epilogue.parameters.AddBias.bias           = reinterpret_cast<float *>(bias.data());
    epilogue.parameters.AddBias.bias_stride_0  = DirectConv2dF16F16Layout::nr * sizeof(_spe_fp16_);
    epilogue.parameters.AddBias.bias_stride_1  = sizeof(_spe_fp16_);
    epilogue.parameters.MinMaxClip.f_min_value = -8.0f;
    epilogue.parameters.MinMaxClip.f_max_value = 8.0f;

    self_func(feature.data(), 0, layout.feature_stride, weight.data(), 0, layout.weight_stride, out.data(), 0,
              layout.out_stride, shape.b, shape.h, shape.m, shape.n, shape.k, 0, n_start, &epilogue);
}

std::vector<_spe_fp16_> NaiveDirectConv2dF16F16HpBias(const DirectConv2dF16F16Shape &  shape,
                                                      const DirectConv2dF16F16Layout & layout,
                                                      const std::vector<_spe_fp16_> &  feature,
                                                      const std::vector<_spe_fp16_> &  weight,
                                                      const std::vector<_spe_fp16_> &  bias,
                                                      float                            min_value,
                                                      float                            max_value) {
    std::vector<_spe_fp16_> ref(shape.b * layout.output_batch_stride);
    const auto *            feature_bytes = reinterpret_cast<const int8_t *>(feature.data());
    const auto *            weight_bytes  = reinterpret_cast<const int8_t *>(weight.data());

    for (int64_t bi = 0; bi < shape.b; ++bi) {
        for (int64_t hi = 0; hi < shape.h; ++hi) {
            for (int64_t mi = 0; mi < shape.m; ++mi) {
                for (int64_t ni = 0; ni < shape.n; ++ni) {
                    float         acc    = 0.0f;
                    const int64_t nc_idx = ni / DirectConv2dF16F16Layout::nr;
                    const int64_t n_idx  = ni % DirectConv2dF16F16Layout::nr;
                    for (int64_t ki = 0; ki < layout.kc; ++ki) {
                        for (int64_t kh = 0; kh < DirectConv2dF16F16Layout::kernel_h; ++kh) {
                            for (int64_t kw = 0; kw < DirectConv2dF16F16Layout::kernel_w; ++kw) {
                                const auto * feature_row = feature_bytes + bi * layout.feature_stride[0] +
                                                           (hi + kh) * layout.feature_stride[1];
                                int64_t lhs_m_index = mi + kw;
                                while (lhs_m_index >= DirectConv2dF16F16Layout::mr) {
                                    lhs_m_index -= DirectConv2dF16F16Layout::mr;
                                    feature_row += layout.feature_stride[2];
                                }
                                const auto * feature_data = reinterpret_cast<const _spe_fp16_ *>(feature_row);
                                const auto * weight_data  = reinterpret_cast<const _spe_fp16_ *>(
                                    weight_bytes + nc_idx * layout.weight_stride[0] +
                                    (((ki * DirectConv2dF16F16Layout::kernel_h + kh) *
                                          DirectConv2dF16F16Layout::kernel_w +
                                      kw) *
                                     DirectConv2dF16F16Layout::nr * DirectConv2dF16F16Layout::kr * sizeof(_spe_fp16_)));
                                for (int64_t kk = 0; kk < DirectConv2dF16F16Layout::kr; ++kk) {
                                    const auto lhs_val = static_cast<float>(
                                        feature_data[ki * DirectConv2dF16F16Layout::mr * DirectConv2dF16F16Layout::kr +
                                                     lhs_m_index * DirectConv2dF16F16Layout::kr + kk]);
                                    const auto rhs_val =
                                        static_cast<float>(weight_data[n_idx * DirectConv2dF16F16Layout::kr + kk]);
                                    acc += lhs_val * rhs_val;
                                }
                            }
                        }
                    }

                    _spe_fp16_ out_val =
                        static_cast<_spe_fp16_>(acc) + bias[nc_idx * DirectConv2dF16F16Layout::nr + n_idx];
                    out_val = std::max(out_val, static_cast<_spe_fp16_>(min_value));
                    out_val = std::min(out_val, static_cast<_spe_fp16_>(max_value));
                    ref[(bi * shape.h + hi) * shape.m * shape.n + mi * shape.n + ni] = out_val;
                }
            }
        }
    }
    return ref;
}

}  // namespace

TEST(Ime2DirectConv2dF16F16HpBiasEpilogueTargetedTest, BiasOnlyMatchesFp16Bias) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "__riscv_vlenb() must equal 128!\n";
    }

    const std::vector<int64_t> m_values = { 1, 15, 16, 17 };
    const std::vector<int64_t> n_values = { 16, 31, 32, 33, 64 };
    for (int64_t m : m_values) {
        for (int64_t n : n_values) {
            SCOPED_TRACE("M" + std::to_string(m) + "N" + std::to_string(n));
            const DirectConv2dF16F16Shape shape  = { 1, 2, m, n, 8 };
            const auto                    layout = GetDirectConv2dF16F16Layout(shape);

            std::vector<_spe_fp16_> feature(shape.b * layout.feature_batch_stride, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> weight(layout.nc * DirectConv2dF16F16Layout::nr * layout.oc_stride,
                                           static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> out(shape.b * layout.output_batch_stride, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> ref(shape.b * layout.output_batch_stride, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> bias(layout.nc * DirectConv2dF16F16Layout::nr);
            FillDirectConv2dF16F16HpBias(bias);

            spe_epilogue_params_t<float> epilogue{};
            RunIme2DirectConv2dF16F16HpBias(shape, layout, feature, weight, out, bias, epilogue);

            for (int64_t bi = 0; bi < shape.b; ++bi) {
                for (int64_t hi = 0; hi < shape.h; ++hi) {
                    for (int64_t mi = 0; mi < shape.m; ++mi) {
                        for (int64_t ni = 0; ni < shape.n; ++ni) {
                            const int64_t nc_idx   = ni / DirectConv2dF16F16Layout::nr;
                            const int64_t n_idx    = ni % DirectConv2dF16F16Layout::nr;
                            auto          expected = bias[nc_idx * DirectConv2dF16F16Layout::nr + n_idx];
                            expected               = std::max(expected, static_cast<_spe_fp16_>(-8.0f));
                            expected               = std::min(expected, static_cast<_spe_fp16_>(8.0f));
                            ref[(bi * shape.h + hi) * shape.m * shape.n + mi * shape.n + ni] = expected;
                        }
                    }
                }
            }
            CheckValue(out, ref, TEST_FP16_RTOL, TEST_FP16_ATOL);
        }
    }
}

TEST(Ime2DirectConv2dF16F16HpBiasNStartTest, UsesNStartForBiasBlock) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "__riscv_vlenb() must equal 128!\n";
    }

    const DirectConv2dF16F16Shape shape  = { 1, 2, 17, 32, 8 };
    const auto                    layout = GetDirectConv2dF16F16Layout(shape);

    std::vector<_spe_fp16_> feature(shape.b * layout.feature_batch_stride, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> weight(layout.nc * DirectConv2dF16F16Layout::nr * layout.oc_stride,
                                   static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> out(shape.b * layout.output_batch_stride, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> ref(shape.b * layout.output_batch_stride, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> bias(2 * DirectConv2dF16F16Layout::nr, static_cast<_spe_fp16_>(0.0f));

    for (int64_t n = 0; n < DirectConv2dF16F16Layout::nr; ++n) {
        bias[n]                                = static_cast<_spe_fp16_>(-4.0f);
        bias[DirectConv2dF16F16Layout::nr + n] = static_cast<_spe_fp16_>(1.0f + static_cast<float>(n % 7) * 0.5f);
    }

    spe_epilogue_params_t<float> epilogue{};
    RunIme2DirectConv2dF16F16HpBias(shape, layout, feature, weight, out, bias, epilogue, 32);

    for (int64_t bi = 0; bi < shape.b; ++bi) {
        for (int64_t hi = 0; hi < shape.h; ++hi) {
            for (int64_t mi = 0; mi < shape.m; ++mi) {
                for (int64_t ni = 0; ni < shape.n; ++ni) {
                    ref[(bi * shape.h + hi) * shape.m * shape.n + mi * shape.n + ni] =
                        bias[DirectConv2dF16F16Layout::nr + ni];
                }
            }
        }
    }
    CheckValue(out, ref, TEST_FP16_RTOL, TEST_FP16_ATOL);
}

TEST(Ime2DirectConv2dF16F16HpBiasIndependentRefTest, MatchesNaiveReference) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "__riscv_vlenb() must equal 128!\n";
    }

    const std::vector<DirectConv2dF16F16Shape> shapes = {
        { 1, 1, 1,  16, 8  },
        { 1, 2, 15, 31, 16 },
        { 1, 2, 16, 32, 9  },
        { 1, 2, 17, 33, 16 },
        { 1, 2, 7,  64, 24 }
    };
    for (const auto & shape : shapes) {
        SCOPED_TRACE("B" + std::to_string(shape.b) + "H" + std::to_string(shape.h) + "M" + std::to_string(shape.m) +
                     "N" + std::to_string(shape.n) + "K" + std::to_string(shape.k));
        const auto layout = GetDirectConv2dF16F16Layout(shape);

        std::vector<_spe_fp16_> feature(shape.b * layout.feature_batch_stride, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> weight(layout.nc * DirectConv2dF16F16Layout::nr * layout.oc_stride,
                                       static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> out(shape.b * layout.output_batch_stride, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> bias(layout.nc * DirectConv2dF16F16Layout::nr);
        FillDirectConv2dF16F16Data(feature, weight);
        FillDirectConv2dF16F16HpBias(bias);

        spe_epilogue_params_t<float> epilogue{};
        RunIme2DirectConv2dF16F16HpBias(shape, layout, feature, weight, out, bias, epilogue);
        auto ref = NaiveDirectConv2dF16F16HpBias(shape, layout, feature, weight, bias,
                                                 epilogue.parameters.MinMaxClip.f_min_value,
                                                 epilogue.parameters.MinMaxClip.f_max_value);
        CheckValue(out, ref, TEST_FP16_RTOL, TEST_FP16_ATOL);
    }
}

#define REGISTER_IME2_DIRECT_CONV2D_TEST(NAME, VLENB, feature_type, weight_type, out_type, kernel_block, slide_h,   \
                                         kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w,            \
                                         epilogue_type, has_bias, CASES)                                            \
    using Ime2DirectConv2d_##NAME =                                                                                 \
        Ime2DirectConv2dTest<VLENB, feature_type, weight_type, out_type, kernel_block, slide_h, kernel_h, kernel_w, \
                             stride_h, stride_w, dilation_h, dilation_w, epilogue_type, has_bias>;                  \
    TEST_P(Ime2DirectConv2d_##NAME, _) {}                                                                           \
    INSTANTIATE_TEST_SUITE_P(SPINETEST, Ime2DirectConv2d_##NAME, ::testing::ValuesIn(CASES),                        \
                             ime2_generate_direct_conv2d_cases_name);

// b0: No bias
REGISTER_IME2_DIRECT_CONV2D_TEST(f16f16f16_m16n32_slide1_k3x3_s1x1_d1x1_bias_clip_b0,
                                 128,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 spe_kernel_block_m16n32k8,
                                 1,
                                 3,
                                 3,
                                 1,
                                 1,
                                 1,
                                 1,
                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                                 false,
                                 ime2_generate_direct_conv2d_cases());
REGISTER_IME2_DIRECT_CONV2D_TEST(f16f16f16_m16n32_slide1_k3x3_s1x1_d1x1_hp_bias_clip_b0,
                                 128,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 spe_kernel_block_m16n32k8,
                                 1,
                                 3,
                                 3,
                                 1,
                                 1,
                                 1,
                                 1,
                                 EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
                                 false,
                                 ime2_generate_direct_conv2d_cases());
REGISTER_IME2_DIRECT_CONV2D_TEST(f16f16f16_m16n32_slide1_k3x3_s2x2_d1x1_bias_clip_b0,
                                 128,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 spe_kernel_block_m16n32k8,
                                 1,
                                 3,
                                 3,
                                 2,
                                 2,
                                 1,
                                 1,
                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                                 false,
                                 ime2_generate_direct_conv2d_cases());

// b1: With bias
REGISTER_IME2_DIRECT_CONV2D_TEST(f16f16f16_m16n32_slide1_k3x3_s1x1_d1x1_bias_clip_b1,
                                 128,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 spe_kernel_block_m16n32k8,
                                 1,
                                 3,
                                 3,
                                 1,
                                 1,
                                 1,
                                 1,
                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                                 true,
                                 ime2_generate_direct_conv2d_cases());
REGISTER_IME2_DIRECT_CONV2D_TEST(f16f16f16_m16n32_slide1_k3x3_s1x1_d1x1_hp_bias_clip_b1,
                                 128,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 spe_kernel_block_m16n32k8,
                                 1,
                                 3,
                                 3,
                                 1,
                                 1,
                                 1,
                                 1,
                                 EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
                                 true,
                                 ime2_generate_direct_conv2d_cases());
// [SUPPLEMENTARY] Missing test: stride 2x2 with bias (b1)
REGISTER_IME2_DIRECT_CONV2D_TEST(f16f16f16_m16n32_slide1_k3x3_s2x2_d1x1_bias_clip_b1,
                                 128,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 _spe_fp16_,
                                 spe_kernel_block_m16n32k8,
                                 1,
                                 3,
                                 3,
                                 2,
                                 2,
                                 1,
                                 1,
                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                                 true,
                                 ime2_generate_direct_conv2d_cases());

}  // namespace test
}  // namespace mlir::speir::spekernel
