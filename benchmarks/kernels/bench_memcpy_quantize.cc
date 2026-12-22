// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> memcpy_quantize_arg_names = { "size" };

template <typename Backend, typename in_type>
void bench_memcpy_quantize(benchmark::State & state) {
    int64_t size;
    size = state.range(0);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;

    std::vector<in_type> in_tensor_values(size);
    std::vector<in_type> out_tensor_values(size);

    float   in_scale  = 1.0f;
    float   out_scale = 1.0f;
    int32_t in_zp     = 0;
    int32_t out_zp    = 0;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_memcpy_quantize_function(core_info.arch_info.value, typeid(in_type));
    self_func(in_tensor_values.data(), in_offset, sizeof(in_type), out_tensor_values.data(), out_offset, sizeof(in_type),
              in_scale, in_zp, out_scale, out_zp, size);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, sizeof(in_type), out_tensor_values.data(), out_offset,
                  sizeof(in_type), in_scale, in_zp, out_scale, out_zp, size);
    }
    double volume = size * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void memcpy_quantize_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(memcpy_quantize_arg_names);
    b->Args({ 13 });
    b->Args({ 256 });
    b->Args({ 1024 });
    b->Args({ 2048 });
    b->Args({ 4196 });
    b->Args({ 8192 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_memcpy_quantize, ScalarBackend, int8_t)->Apply(memcpy_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy_quantize, ScalarBackend, _spe_fp16_)->Apply(memcpy_quantize_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_memcpy_quantize, RvvBackend, int8_t)->Apply(memcpy_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy_quantize, RvvBackend, _spe_fp16_)->Apply(memcpy_quantize_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
