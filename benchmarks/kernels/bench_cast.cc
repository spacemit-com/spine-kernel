// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> cast_arg_names = { "n" };

template <typename Backend, typename in_type, typename out_type>
void bench_cast(benchmark::State & state) {
    int64_t n;
    n = state.range(0);

    int64_t in_offset = 0, in_stride, out_offset = 0, out_stride;
    in_stride  = sizeof(in_type);
    out_stride = sizeof(out_type);

    std::vector<in_type>  in_tensor_values(n);
    std::vector<out_type> out_tensor_values(n);

    auto core_info = Backend::GetCoreInfo();
    auto self_func =
        mlir::speir::spekernel::get_spe_cast_function(core_info.arch_info.value, typeid(in_type), typeid(out_type));
    self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride, n);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), out_offset, out_stride, n);
    }

    double volume = n * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void cast_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(cast_arg_names);
    b->Args({ 13 });
    b->Args({ 256 });
    b->Args({ 1024 });
    b->Args({ 2048 });
    b->Args({ 4196 });
    b->Args({ 8192 });
}

#if defined(BENCH_REGISTER_SCALAR)
// clang-format off
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, uint8_t,    float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, uint8_t,    int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, uint8_t,    int64_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, int32_t,    float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, int32_t,    uint8_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, int32_t,    int64_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, int64_t,    float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, int64_t,    uint8_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, int64_t,    int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, float,      _spe_fp16_)->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, float,      int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, float,      int64_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, _spe_fp16_, float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, _spe_fp16_, int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, ScalarBackend, _spe_fp16_, int64_t   )->Apply(cast_cases)->UseRealTime();
// clang-format on
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
// clang-format off
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    uint8_t,    float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    uint8_t,    int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    uint8_t,    int64_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    int32_t,    float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    int32_t,    uint8_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    int32_t,    int64_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    int64_t,    float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    int64_t,    uint8_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    int64_t,    int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    float,      _spe_fp16_)->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    float,      int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    float,      int64_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    _spe_fp16_, float     )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    _spe_fp16_, int32_t   )->Apply(cast_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_cast, RvvBackend,    _spe_fp16_, int64_t   )->Apply(cast_cases)->UseRealTime();
// clang-format on
#endif // BENCH_REGISTER_RVV
