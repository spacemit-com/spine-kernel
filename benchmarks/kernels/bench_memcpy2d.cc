// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> memcpy2d_arg_names = { "n", "c" };

template <typename Backend, typename data_type>
void bench_memcpy2d(benchmark::State & state) {
    int64_t n, c;
    n = state.range(0);
    c = state.range(1);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;

    std::vector<data_type> in_tensor_values(n * c);
    std::vector<data_type> out_tensor_values(n * c);

    int64_t in_stride_0  = c * sizeof(data_type);
    int64_t out_stride_0 = c * sizeof(data_type);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info.arch_info.value, sizeof(data_type));
    self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0, n, c);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride_0, out_tensor_values.data(), out_offset, out_stride_0, n,
                  c);
    }
    double volume = n * c * sizeof(data_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void memcpy2d_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(memcpy2d_arg_names);
    b->Args({ 13, 13 });
    b->Args({ 256, 256 });
    b->Args({ 1024, 1024 });
    b->Args({ 2048, 2048 });
    b->Args({ 4196, 128 });
    b->Args({ 8192, 256 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_memcpy2d, ScalarBackend, float)->Apply(memcpy2d_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, ScalarBackend, _spe_fp16_)->Apply(memcpy2d_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, ScalarBackend, int8_t)->Apply(memcpy2d_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, ScalarBackend, uint8_t)->Apply(memcpy2d_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_memcpy2d, RvvBackend, float)->Apply(memcpy2d_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, RvvBackend, _spe_fp16_)->Apply(memcpy2d_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, RvvBackend, int8_t)->Apply(memcpy2d_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, RvvBackend, uint8_t)->Apply(memcpy2d_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
