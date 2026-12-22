// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> memory_arg_names = { "n" };

template <typename Backend, typename data_type>
void bench_memcpy(benchmark::State & state) {
    int64_t n;
    n = state.range(0);

    std::vector<data_type> in_tensor_values(n);
    std::vector<data_type> out_tensor_values(n);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_memcpy_function(core_info.arch_info.value);
    self_func(out_tensor_values.data(), in_tensor_values.data(), n * sizeof(data_type));
    for (auto _ : state) {
        self_func(out_tensor_values.data(), in_tensor_values.data(), n * sizeof(data_type));
    }
    double volume = n * sizeof(data_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename data_type>
void bench_fill_n(benchmark::State & state) {
    int64_t n;
    n = state.range(0);

    std::vector<data_type> in_tensor_values(1);
    std::vector<data_type> out_tensor_values(n);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_fill_n_function(core_info.arch_info.value, sizeof(data_type));
    self_func(out_tensor_values.data(), n, in_tensor_values.data());
    for (auto _ : state) {
        self_func(out_tensor_values.data(), n, in_tensor_values.data());
    }
    double volume = n * sizeof(data_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void memory_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(memory_arg_names);
    b->Args({ 13 });
    b->Args({ 256 });
    b->Args({ 1024 });
    b->Args({ 2048 });
    b->Args({ 4196 });
    b->Args({ 8192 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_memcpy, ScalarBackend, float)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy, ScalarBackend, _spe_fp16_)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy, ScalarBackend, int8_t)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy, ScalarBackend, uint8_t)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, ScalarBackend, float)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, ScalarBackend, _spe_fp16_)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, ScalarBackend, int8_t)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, ScalarBackend, uint8_t)->Apply(memory_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_memcpy, RvvBackend, float)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy, RvvBackend, _spe_fp16_)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy, RvvBackend, int8_t)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy, RvvBackend, uint8_t)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, RvvBackend, float)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, RvvBackend, _spe_fp16_)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, RvvBackend, int8_t)->Apply(memory_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_fill_n, RvvBackend, uint8_t)->Apply(memory_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
