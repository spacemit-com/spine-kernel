// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

#include <limits>
#include <tuple>
#include <vector>

namespace mlir::speir::spekernel {
namespace test {

namespace {

template <typename OutT, size_t EpilogueType>
void RunIme2DirectConv2d1xnCase(int64_t b,
                                int64_t h,
                                int64_t m,
                                int64_t n,
                                int64_t k,
                                int64_t kw,
                                bool    has_bias,
                                bool    has_col_sum,
                                bool    tight_clip,
                                int64_t out_stride_factor = 1) {
    constexpr int64_t mb = spe_kernel_block_m16n32k16::mb;
    constexpr int64_t nb = spe_kernel_block_m16n32k16::nb;
    constexpr int64_t kb = spe_kernel_block_m16n32k16::kb;

    const int64_t lookahead = (kw - 1 + mb - 1) / mb;
    const int64_t mc        = (m + mb - 1) / mb + lookahead;
    const int64_t nc        = (n + nb - 1) / nb;
    const int64_t kc        = (k + kb - 1) / kb;

    const int64_t feature_row_stride   = mc * mb * kc * kb;
    const int64_t feature_batch_stride = h * feature_row_stride;
    const int64_t weight_nc_stride     = kc * kw * nb * kb;
    const int64_t out_w_stride_elems   = n * out_stride_factor;
    const int64_t out_row_stride_elems = m * out_w_stride_elems;
    const int64_t out_batch_elems      = h * out_row_stride_elems;

    std::vector<int8_t> feature = generateRandomNumbers<int8_t>(b * feature_batch_stride);
    std::vector<int8_t> weight  = generateRandomNumbers<int8_t>(nc * weight_nc_stride);
    std::vector<OutT>   out(b * out_batch_elems, static_cast<OutT>(77));
    std::vector<OutT>   out_ref = out;

    const std::array<int64_t, 4> feature_stride = {
        feature_batch_stride,
        feature_row_stride,
        mb * kc * kb,
        mb * kb,
    };
    const std::array<int64_t, 4> weight_stride = {
        weight_nc_stride,
        kw * nb * kb,
        kw * nb * kb,
        nb * kb,
    };
    const std::array<int64_t, 3> out_stride = {
        static_cast<int64_t>(out_batch_elems * sizeof(OutT)),
        static_cast<int64_t>(out_row_stride_elems * sizeof(OutT)),
        static_cast<int64_t>(out_w_stride_elems * sizeof(OutT)),
    };

    std::vector<int32_t> col_sum = generateRandomNumbers<int32_t>(-4096, 4096, nc * nb);
    std::vector<float>   scale   = generateRandomNumbers<float>(0.0005f, 0.02f, nc * nb);
    std::vector<float>   bias    = generateRandomNumbers<float>(-5.0f, 5.0f, nc * nb);

    spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4D.cols_sum                   = has_col_sum ? col_sum.data() : nullptr;
    epilogue.parameters.MMT4D.cols_sum_stride_0          = has_col_sum ? nb * sizeof(int32_t) : 0;
    epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = tight_clip ? -7 : 5;
    epilogue.parameters.AddBias.bias                     = has_bias ? bias.data() : nullptr;
    epilogue.parameters.AddBias.bias_stride_0            = has_bias ? nb * sizeof(float) : 0;
    constexpr float wide_clip                            = std::is_same_v<OutT, _spe_fp16_> ? 60000.0f : 1e20f;
    epilogue.parameters.MinMaxClip.f_min_value           = tight_clip ? -3.5f : -wide_clip;
    epilogue.parameters.MinMaxClip.f_max_value           = tight_clip ? 4.25f : wide_clip;
    epilogue.parameters.MinMaxClip.min_value             = tight_clip ? -40 : -128;
    epilogue.parameters.MinMaxClip.max_value             = tight_clip ? 45 : 127;

    SpineCoreInfo core_ime2{};
    core_ime2.arch_info.fields.vector_info              = __riscv_vlenb();
    core_ime2.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_ime2.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;

    SpineCoreInfo core_scalar{};
    core_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
    core_scalar.arch_info.fields.core_ext_info.fields.ime = 0;

    using Feature  = ConstPackedPtr<int8_t, Tile2D<mb, kb>>;
    using Weight   = ConstPackedPtr<int8_t, Tile2D<nb, kb>>;
    using Output   = PackedPtr<OutT, Tile2D<1, 1>>;
    auto self_func = get_spe_direct_conv2d_quantize_function_v2<Feature, Weight, Output>(
        core_ime2.arch_info.value, 1, { 1, static_cast<int>(kw) }, { 1, 1 }, { 1, 1 }, EpilogueType);
    auto ref_func = get_spe_direct_conv2d_quantize_function_v2<Feature, Weight, Output>(
        core_scalar.arch_info.value, 1, { 1, static_cast<int>(kw) }, { 1, 1 }, { 1, 1 }, EpilogueType);

    ASSERT_TRUE(self_func != nullptr) << "kw=" << kw;
    ASSERT_TRUE(ref_func != nullptr) << "kw=" << kw;

    using Entry = void (*)(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, feature, 4), MEMREF_ARGDEF_STRIDEN_CXX(int8_t, weight, 4),
                           MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 3), int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, int64_t, void *);
    ASSERT_NE(self_func.template target<Entry>(), nullptr);
    ASSERT_NE(ref_func.template target<Entry>(), nullptr);
    EXPECT_NE(*self_func.template target<Entry>(), *ref_func.template target<Entry>());
    ref_func(feature.data(), 0, feature_stride, weight.data(), 0, weight_stride, out_ref.data(), 0, out_stride, b, h, m,
             n, k, 0, 0, &epilogue);
    self_func(feature.data(), 0, feature_stride, weight.data(), 0, weight_stride, out.data(), 0, out_stride, b, h, m, n,
              k, 0, 0, &epilogue);

    CheckValue(out, out_ref);
}

}  // namespace

TEST(Ime2DirectConv2d1xn, FixedKwDequantAndRequantParity) {
    const std::vector<int64_t> kws = { 3, 5, 7, 11 };
    for (int64_t kw : kws) {
        SCOPED_TRACE(::testing::Message() << "kw=" << kw);
        RunIme2DirectConv2d1xnCase<float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(1, 1, 17, 33, 24, kw, true, true,
                                                                                     false, 1);
        RunIme2DirectConv2d1xnCase<float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(1, 1, 7, 15, 16, kw, false, false,
                                                                                     true, 3);
        RunIme2DirectConv2d1xnCase<_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(1, 1, 17, 33, 24, kw, true,
                                                                                          true, false, 1);
        RunIme2DirectConv2d1xnCase<_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(1, 1, 7, 15, 16, kw, false,
                                                                                          false, true, 3);
        RunIme2DirectConv2d1xnCase<int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(1, 1, 17, 33, 24, kw, true, true,
                                                                                      false, 1);
        RunIme2DirectConv2d1xnCase<int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(1, 1, 7, 15, 16, kw, false, false,
                                                                                      true, 5);
    }
}

TEST(Ime2DirectConv2d1xn, RejectsUnregisteredWidthsAndLayouts) {
    SpineCoreInfo core{};
    core.arch_info.fields.vector_info              = __riscv_vlenb();
    core.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    using A                                        = ConstPackedPtr<int8_t, Tile2D<16, 16>>;
    using B                                        = ConstPackedPtr<int8_t, Tile2D<32, 16>>;
    using C                                        = PackedPtr<float, Tile2D<1, 1>>;
    constexpr auto epi                             = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    for (const auto arch : std::array<uint64_t, 2>{ 0, core.arch_info.value }) {
        for (int kw : { 1, 2, 4, 6, 8, 9, 10, 12, 13, 19, 33 }) {
            EXPECT_FALSE(
                (get_spe_direct_conv2d_quantize_function_v2<A, B, C>(arch, 1, { 1, kw }, { 1, 1 }, { 1, 1 }, epi)))
                << kw;
        }
        EXPECT_FALSE((get_spe_direct_conv2d_quantize_function_v2<A, ConstPackedPtr<int8_t, Tile2D_T<32, 16>>, C>(
            arch, 1, { 1, 3 }, { 1, 1 }, { 1, 1 }, epi)));
        EXPECT_FALSE((get_spe_direct_conv2d_quantize_function_v2<A, ConstPackedPtr<int8_t, Tile2D<32, 8>>, C>(
            arch, 1, { 1, 3 }, { 1, 1 }, { 1, 1 }, epi)));
        EXPECT_FALSE((get_spe_direct_conv2d_quantize_function_v2<A, B, PackedPtr<float, Tile2D<16, 32>>>(
            arch, 1, { 1, 3 }, { 1, 1 }, { 1, 1 }, epi)));
    }
}

TEST(Ime2DirectConv2d1xn, MultiBatchMultiHeightAndEdgeTails) {
    struct Shape {
        int64_t b, h, m, n, k, kw, out_stride_factor;
    };

    const std::vector<Shape> shapes = {
        { 1, 1, 1,  1,  1,  3,  1 },
        { 1, 1, 1,  32, 16, 11, 1 },
        { 1, 1, 15, 31, 15, 7,  1 },
        { 1, 1, 16, 32, 16, 5,  1 },
        { 1, 1, 33, 64, 48, 11, 2 },
        { 2, 3, 19, 40, 32, 7,  1 },
        { 2, 1, 48, 64, 64, 11, 5 },
    };
    for (const auto & s : shapes) {
        SCOPED_TRACE(::testing::Message()
                     << "b=" << s.b << " h=" << s.h << " m=" << s.m << " n=" << s.n << " k=" << s.k << " kw=" << s.kw);
        for (bool has_bias : { false, true }) {
            for (bool has_col_sum : { false, true }) {
                RunIme2DirectConv2d1xnCase<float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                    s.b, s.h, s.m, s.n, s.k, s.kw, has_bias, has_col_sum, has_bias, s.out_stride_factor);
                RunIme2DirectConv2d1xnCase<_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                    s.b, s.h, s.m, s.n, s.k, s.kw, has_bias, has_col_sum, has_bias, s.out_stride_factor);
                RunIme2DirectConv2d1xnCase<int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                    s.b, s.h, s.m, s.n, s.k, s.kw, has_bias, has_col_sum, has_bias, s.out_stride_factor);
            }
        }
    }
}

}  // namespace test
}  // namespace mlir::speir::spekernel
