// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_direct_conv2d_quantize_channel_1xn_s8s8s8_arg_names_tcm = {
    "B", "H", "M", "N", "K", "MB", "NB", "KB", "KH", "KW", "STRIDE", "AInTCM", "BInTCM"
};

template <typename Backend> void bench_direct_conv2d_quantize_channel_1xn_s8s8s8(benchmark::State & state) {
    volatile int64_t b = state.range(0);
    volatile int64_t h = 1;
    volatile int64_t m = state.range(2);
    volatile int64_t n = state.range(3);
    volatile int64_t k = state.range(4);

    volatile int64_t MB = state.range(5);
    volatile int64_t NB = state.range(6);
    volatile int64_t KB = state.range(7);

    int64_t          KH     = 1;
    volatile int64_t KW     = state.range(9);
    volatile int64_t STRIDE = state.range(10);

    volatile bool AInTCM = state.range(11);
    volatile bool BInTCM = state.range(12);

    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(m);
    benchmark::DoNotOptimize(n);
    benchmark::DoNotOptimize(k);
    benchmark::DoNotOptimize(MB);
    benchmark::DoNotOptimize(NB);
    benchmark::DoNotOptimize(KB);
    benchmark::DoNotOptimize(KW);
    benchmark::DoNotOptimize(STRIDE);
    benchmark::DoNotOptimize(AInTCM);
    benchmark::DoNotOptimize(BInTCM);

    int64_t mc = std::ceil(static_cast<double>(m) / MB);
    int64_t nc = std::ceil(static_cast<double>(n) / NB);
    int64_t kc = std::ceil(static_cast<double>(k) / KB);

    int64_t feature_batch_stride = h * (mc + 2) * MB * kc * KB;

    int64_t oc_stride           = kc * KB * KH * KW;
    int64_t output_batch_stride = h * m * n;

    std::vector<int8_t> feature(b * feature_batch_stride, 0);
    std::vector<int8_t> weight(nc * NB * oc_stride, 0);
    std::vector<int8_t> out(b * output_batch_stride, 0);

    std::array<int64_t, 4> feature_stride = { static_cast<int64_t>(feature_batch_stride),
                                              static_cast<int64_t>(MB * (mc + 2) * KB * kc),
                                              static_cast<int64_t>(kc * KB * MB), static_cast<int64_t>(MB * KB) };

    std::array<int64_t, 4> weight_stride = { static_cast<int64_t>(KB * kc * KH * KW * NB),
                                             static_cast<int64_t>(KH * KW * NB * KB),
                                             static_cast<int64_t>(KW * NB * KB), static_cast<int64_t>(NB * KB) };

    std::array<int64_t, 3> out_stride = { static_cast<int64_t>(h * m * n), static_cast<int64_t>(m * n),
                                          static_cast<int64_t>(n) };

    std::vector<int32_t> cols_sum(nc * NB, 0);
    std::vector<float>   scale(nc * NB, 0);
    std::vector<float>   bias(nc * NB, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0          = NB * sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = NB * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = 0;
    epilogue.parameters.AddBias.bias                     = bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = NB * sizeof(float);

    epilogue.parameters.MinMaxClip.min_value = 0;
    epilogue.parameters.MinMaxClip.max_value = 0;

    auto run = [&](void * plhs, void * prhs) {
        auto core_info = Backend::GetCoreInfo();
        using Block =
            std::conditional_t<std::is_same_v<Backend, Ime2Backend>, mlir::speir::spekernel::spe_kernel_block_m16n32k16,
                               mlir::speir::spekernel::spe_kernel_block_m8n16k8>;
        auto self_func = mlir::speir::spekernel::get_spe_direct_conv2d_quantize_function_v2<
            mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<Block::mb, Block::kb>>,
            mlir::speir::ConstPackedPtr<int8_t, mlir::speir::Tile2D<Block::nb, Block::kb>>,
            mlir::speir::PackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>>(core_info.arch_info.value, 1,
                                                                       { 1, static_cast<int>(KW) }, { 1, 1 }, { 1, 1 },
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
        if (!self_func) {
            state.SkipWithError("1xN direct convolution is not registered for this benchmark case");
            return;
        }
        self_func(plhs, 0, feature_stride, prhs, 0, weight_stride, out.data(), 0, out_stride, b, h, m, n, k, 0, 0,
                  &epilogue);
        for (auto _ : state) {
            self_func(plhs, 0, feature_stride, prhs, 0, weight_stride, out.data(), 0, out_stride, b, h, m, n, k, 0, 0,
                      &epilogue);
        }
    };
    run_with_bench_inputs(state, { feature, AInTCM }, { weight, BInTCM }, run);
    double volume = b * h * m * n * (k * KH * KW) * 2;
    state.counters["GOPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void bench_direct_conv2d_quantize_channel_1xn_s8s8s8_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(
        bench_direct_conv2d_quantize_channel_1xn_s8s8s8_arg_names_tcm);  // BATCH, H, W, N, K, MB, NB, KB, KH, KW, STRIDE, AInTCM, BInTCM
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 1, 3, 1, false, false });
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 1, 5, 1, true, false });
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 1, 7, 1, false, true });
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 1, 11, 1, true, true });
}

#if defined(BENCH_REGISTER_IME1)
BENCHMARK_TEMPLATE(bench_direct_conv2d_quantize_channel_1xn_s8s8s8, Ime1Backend)
    ->Apply(bench_direct_conv2d_quantize_channel_1xn_s8s8s8_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME1

#if defined(BENCH_REGISTER_IME2)
static void ime2_direct_conv2d_1xn_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_direct_conv2d_quantize_channel_1xn_s8s8s8_arg_names_tcm);
    for (int kw : { 3, 5, 7, 11 }) {
        b->Args({ 1, 1, 16, 32, 256, 16, 32, 16, 1, kw, 1, false, false });
    }
}

BENCHMARK_TEMPLATE(bench_direct_conv2d_quantize_channel_1xn_s8s8s8, Ime2Backend)
    ->Apply(ime2_direct_conv2d_1xn_cases)
    ->UseRealTime();
#endif
