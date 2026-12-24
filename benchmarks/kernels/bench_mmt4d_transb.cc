// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

static const std::vector<std::string> scalar_mmt4d_transb_arg_names_tcm     = { "M", "N", "K" };
static const std::vector<std::string> scalar_mmt4d_transb_arg_names_tcm_tcm = {
    "M", "N", "K", "AInTCM", "BInTCM"
};  // TODO "CSumInTCM", "ScaleInTCM", "BiasInTCM"

template <typename Backend> void bench_mmt4d_transb_f32_m8n16k128(benchmark::State & state) {
    int M = state.range(0);
    int N = state.range(1);
    int K = state.range(2);
    benchmark::DoNotOptimize(M);
    benchmark::DoNotOptimize(N);
    benchmark::DoNotOptimize(K);

    int64_t       kb         = 8;
    int64_t       mb         = 8;
    int64_t       nb         = 16;
    const int64_t kc         = (K + kb - 1) / kb;
    const int64_t mc         = (M + mb - 1) / mb;
    const int64_t nc         = (N + nb - 1) / nb;
    int64_t       lhs_offset = 0;
    int64_t       rhs_offset = 0;
    int64_t       out_offset = 0;
    int64_t       lhs_size   = mc * mb * kc * kb;
    int64_t       rhs_size   = nc * nb * kc * kb;
    int64_t       out_size   = mc * mb * nc * nb;

#if 0
  std::vector<int32_t> cols_sum = std::move(generateRandomNumbers(
      (int32_t)TEST_INT32_MIN, (int32_t)TEST_INT32_MAX, nc * nb));
  std::vector<float> bias = std::move(generateRandomNumbers(
      (float)TEST_FP32_MIN, (float)TEST_FP32_MAX, nc * nb));
  std::vector<float> lhs_tensor_values = std::move(generateRandomNumbers(
      (float)TEST_FP32_MIN, (float)TEST_FP32_MAX, lhs_size));
  std::vector<float> rhs_tensor_values = std::move(generateRandomNumbers(
      (float)TEST_FP32_MIN, (float)TEST_FP32_MAX, rhs_size));
#else
    std::vector<int32_t> cols_sum(nc * nb, 0);
    std::vector<float>   bias(nc * nb, 0.0);
    std::vector<float>   lhs_tensor_values(lhs_size, 1.0);
    std::vector<float>   rhs_tensor_values(rhs_size, 1.0);
#endif

    std::vector<float> out_tensor_values(out_size, 0);
    std::vector<float> ref_tensor_values(out_size, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MMT4D.cols_sum          = cols_sum.data();
    epilogue.parameters.MMT4D.cols_sum_stride_0 = nb * sizeof(int32_t);
    epilogue.parameters.MMT4D.cols_sum_stride_1 = sizeof(float);
    epilogue.parameters.AddBias.bias            = bias.data();
    epilogue.parameters.AddBias.bias_stride_0   = nb * sizeof(float);
    epilogue.parameters.AddBias.bias_stride_1   = sizeof(float);

    epilogue.parameters.MinMaxClip.f_min_value = static_cast<int32_t>(mlir::speir::numeric_limits_min<float>());
    epilogue.parameters.MinMaxClip.f_max_value = static_cast<int32_t>(mlir::speir::numeric_limits_max<float>());
    std::array<int64_t, 2> lhs_stride          = { static_cast<int64_t>(kc * mb * kb * sizeof(float)),
                                                   static_cast<int64_t>(mb * kb * sizeof(float)) };
    std::array<int64_t, 2> rhs_stride          = { static_cast<int64_t>(nc * nb * kb * sizeof(float)),
                                                   static_cast<int64_t>(nb * kb * sizeof(float)) };
    std::array<int64_t, 2> out_stride          = { static_cast<int64_t>(nc * mb * nb * sizeof(float)),
                                                   static_cast<int64_t>(mb * nb * sizeof(float)) };

    using Lhs      = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<8, 8>>;
    using Rhs      = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D_T<16, 8>>;
    using Out      = mlir::speir::PackedPtr<float, mlir::speir::Tile2D<8, 16>>;
    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_mmt4d_function_v2<Lhs, Rhs, Out>(
        core_info.arch_info.value, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    if (!self_func) {
        state.SkipWithError("mmt4d_transb function is not registered for this benchmark case");
        return;
    }
    self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
              out_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);

    for (auto _ : state) {
        self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                  out_tensor_values.data(), out_offset, out_stride, M, N, K, 0, 0, &epilogue);
    }
    double gops = M * N * K * 2;
    state.counters["GOPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * gops / 1e09, benchmark::Counter::kIsRate);
}

static void gemm_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(scalar_mmt4d_transb_arg_names_tcm);
    //   b->Args({8, 8, 128});
    //   b->Args({16, 8, 128});
    //   b->Args({8, 16, 128});
    //   b->Args({8, 8, 256});
    //   b->Args({16, 8, 256});
    //   b->Args({8, 16, 256});
    //   b->Args({8, 8, 512});
    //   b->Args({16, 8, 512});
    //   b->Args({8, 16, 512});
    //   b->Args({16, 16, 128});
    //   b->Args({32, 32, 128});
    //   b->Args({32, 32, 256});

    b->Args({ 8, 16, 128 });
    b->Args({ 8, 16, 256 });
    b->Args({ 8, 16, 384 });
    b->Args({ 8, 16, 512 });

    b->Args({ 8, 128, 128 });
    b->Args({ 8, 256, 128 });
    b->Args({ 8, 384, 128 });
    b->Args({ 8, 512, 128 });
    b->Args({ 8, 640, 128 });
    b->Args({ 8, 768, 128 });
    b->Args({ 8, 896, 128 });
    b->Args({ 8, 1024, 128 });
    b->Args({ 8, 64, 256 });
    b->Args({ 8, 128, 256 });
    b->Args({ 8, 256, 256 });
    b->Args({ 8, 384, 256 });
    b->Args({ 8, 512, 256 });

    b->Args({ 1024, 1024, 128 });
    b->Args({ 1024, 1024, 256 });
    b->Args({ 1024, 1024, 512 });
    b->Args({ 1024, 1024, 1024 });
    b->Args({ 512, 2048, 128 });
    b->Args({ 512, 2048, 256 });
    b->Args({ 512, 2048, 512 });
    b->Args({ 512, 2048, 1024 });
    b->Args({ 256, 2048, 2048 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_mmt4d_transb_f32_m8n16k128, ScalarBackend)->Apply(gemm_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_mmt4d_transb_f32_m8n16k128, RvvBackend)->Apply(gemm_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
