// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> ime1_bench_direct_conv2d_quantize_channel_arg_names_tcm = {
    "B", "H", "M", "N", "K", "MB", "NB", "KB", "KH", "KW", "STRIDE", "AInTCM", "BInTCM"
};

template <typename Backend, typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
void ime1_bench_direct_conv2d_quantize_channel(benchmark::State & state) {
    volatile int64_t b = state.range(0);
    volatile int64_t h = state.range(1);
    volatile int64_t m = state.range(2);
    volatile int64_t n = state.range(3);
    volatile int64_t k = state.range(4);

    volatile int64_t mb = state.range(5);
    volatile int64_t nb = state.range(6);
    volatile int64_t kb = state.range(7);

    volatile int64_t kh     = state.range(8);
    volatile int64_t kw     = state.range(9);
    volatile int64_t stride = state.range(10);

    bool AInTCM = state.range(11);
    bool BInTCM = state.range(12);

    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(h);
    benchmark::DoNotOptimize(m);
    benchmark::DoNotOptimize(n);
    benchmark::DoNotOptimize(k);
    benchmark::DoNotOptimize(mb);
    benchmark::DoNotOptimize(nb);
    benchmark::DoNotOptimize(kb);
    benchmark::DoNotOptimize(kh);
    benchmark::DoNotOptimize(kw);
    benchmark::DoNotOptimize(stride);
    benchmark::DoNotOptimize(AInTCM);
    benchmark::DoNotOptimize(BInTCM);

    int64_t lhs_datawidth = static_cast<int64_t>(sizeof(lhs_type));
    int64_t rhs_datawidth = static_cast<int64_t>(sizeof(rhs_type));
    int64_t out_datawidth = static_cast<int64_t>(sizeof(out_type));

    int64_t mc = std::ceil(static_cast<double>(m) / mb);
    int64_t nc = std::ceil(static_cast<double>(n) / nb);
    int64_t kc = std::ceil(static_cast<double>(k) / kb);

    int64_t feature_batch_stride = (h * stride + kh - 1) * (mc + 1) * stride * mb * kc * kb;
    int64_t oc_stride            = kc * kb * kh * kw;
    int64_t output_batch_stride  = h * m * n;

    int64_t lhs_size = b * feature_batch_stride;
    int64_t rhs_size = n * oc_stride;
    int64_t out_size = b * output_batch_stride;

    std::array<int64_t, 4> feature_stride = {
        static_cast<int64_t>((h * stride + kh - 1) * mb * (mc + 1) * stride * kb * kc * lhs_datawidth),
        static_cast<int64_t>(mb * (mc + 1) * stride * kb * kc * lhs_datawidth),
        static_cast<int64_t>(kc * kb * mb * lhs_datawidth), static_cast<int64_t>(mb * kb * lhs_datawidth)
    };

    std::array<int64_t, 4> weight_stride = { static_cast<int64_t>(kb * kc * kh * kw * nb * rhs_datawidth),
                                             static_cast<int64_t>(kh * kw * nb * kb * rhs_datawidth),
                                             static_cast<int64_t>(kw * nb * kb * rhs_datawidth),
                                             static_cast<int64_t>(nb * kb * rhs_datawidth) };

    std::array<int64_t, 3> out_stride = { static_cast<int64_t>(h * m * n * out_datawidth),
                                          static_cast<int64_t>(m * n * out_datawidth),
                                          static_cast<int64_t>(n * out_datawidth) };

    std::vector<lhs_type> feature(b * feature_batch_stride);
    std::vector<rhs_type> weight(n * oc_stride);
    std::vector<out_type> out(b * output_batch_stride);
    std::vector<int32_t>  cols_sum(nc * nb);
    std::vector<float>    scale(nc * nb);
    std::vector<float>    bias(nc * nb);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MMT4D.cols_sum                   = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
    epilogue.parameters.ReQuantAndDeQuant.scale          = scale.data();
    epilogue.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
    epilogue.parameters.ReQuantAndDeQuant.zero_point     = 0;
    epilogue.parameters.AddBias.bias                     = bias.data();
    epilogue.parameters.AddBias.bias_stride_0            = nb * sizeof(float);
    epilogue.parameters.MinMaxClip.min_value             = 0;
    epilogue.parameters.MinMaxClip.max_value             = 0;

    uint8_t *       tcm_buffer = nullptr;
    BenchTcmManager BenchTCM;
    if (BenchTCM.enable() && (AInTCM || BInTCM)) {
        tcm_buffer = (uint8_t *) BenchTCM.tcm_alloc(TCM_SIZE_IME1);
    }

    lhs_type * plhs = (lhs_type *) feature.data();
    rhs_type * prhs = (rhs_type *) weight.data();

    if (tcm_buffer != NULL) {
        if (AInTCM && BInTCM && (lhs_size * lhs_datawidth + rhs_size * rhs_datawidth) <= TCM_SIZE_IME1) {
            plhs = (lhs_type *) (tcm_buffer);
            prhs = (rhs_type *) ((int8_t *) tcm_buffer + lhs_size * lhs_datawidth);
        } else if (!AInTCM && BInTCM && rhs_size * rhs_datawidth <= TCM_SIZE_IME1) {
            prhs = (rhs_type *) (tcm_buffer);
        } else if (AInTCM && !BInTCM && lhs_size * lhs_datawidth <= TCM_SIZE_IME1) {
            plhs = (lhs_type *) (tcm_buffer);
        }
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_direct_conv2d_quantize_channel_function(
        core_info.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type),
        { mlir::speir::spekernel::spe_kernel_block_m8n16k8::mb, mlir::speir::spekernel::spe_kernel_block_m8n16k8::nb,
          mlir::speir::spekernel::spe_kernel_block_m8n16k8::kb },
        1, { 3, 3 }, { 1, 1 }, { 1, 1 }, epilogue_type);
    self_func(plhs, 0, feature_stride, prhs, 0, weight_stride, out.data(), 0, out_stride, b, h, m, n, k, 0, 0,
              &epilogue);
    for (auto _ : state) {
        self_func(plhs, 0, feature_stride, prhs, 0, weight_stride, out.data(), 0, out_stride, b, h, m, n, k, 0, 0,
                  &epilogue);
    }
    // free tcm
    if (tcm_buffer != NULL) {
        BenchTCM.tcm_free(tcm_buffer);
    }
    double gops = b * h * m * n * (k * kh * kw) * 2;
    state.counters["GOPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * gops / 1e09, benchmark::Counter::kIsRate);
}

static void ime1_bench_direct_conv2d_quantize_channel_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(
        ime1_bench_direct_conv2d_quantize_channel_arg_names_tcm);  // BATCH, H, W, N, K, MB, NB, KB, KH, KW, STRIDE, AInTCM, BInTCM
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 3, 3, 1, false, false });
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 3, 3, 1, true, false });
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 3, 3, 1, false, true });
    b->Args({ 1, 1, 8, 16, 256, 8, 16, 8, 3, 3, 1, true, true });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(ime1_bench_direct_conv2d_quantize_channel, ScalarBackend, int8_t, int8_t, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(ime1_bench_direct_conv2d_quantize_channel_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME1)
BENCHMARK_TEMPLATE(ime1_bench_direct_conv2d_quantize_channel, Ime1Backend, int8_t, int8_t, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(ime1_bench_direct_conv2d_quantize_channel_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME1
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(ime1_bench_direct_conv2d_quantize_channel, Ime2Backend, int8_t, int8_t, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(ime1_bench_direct_conv2d_quantize_channel_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME2
