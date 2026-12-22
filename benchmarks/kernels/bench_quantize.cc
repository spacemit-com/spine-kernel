// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> quantize_arg_names = { "n", "c" };

template <typename Backend, typename in_type, typename out_type>
void bench_quantize(benchmark::State & state) {
    int64_t n, c;
    n = state.range(0);
    c = state.range(1);
    benchmark::DoNotOptimize(n);
    benchmark::DoNotOptimize(c);

    int64_t               in_offset = 0, out_offset = 0, scale_offset = 0, zp_offset = 0;
    std::vector<in_type>  scale_tensor_values(n);
    std::vector<in_type>  in_tensor_values(n * c);
    std::vector<out_type> zp_tensor_values(n);
    std::vector<out_type> out_tensor_values(n * c);
    std::vector<out_type> ref_tensor_values(n * c);

    const std::array<int64_t, 2> in_stride  = { 1, sizeof(in_type) };
    const std::array<int64_t, 2> out_stride = { 1, sizeof(out_type) };

    const std::array<int64_t, 1> scale_stride = { sizeof(in_type) };
    const std::array<int64_t, 1> zp_stride    = { sizeof(out_type) };

    auto core_info = Backend::GetCoreInfo();
    auto self_func =
        mlir::speir::spekernel::get_spe_quantize_function(core_info.arch_info.value, typeid(in_type), typeid(out_type));
    self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
              zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n, c);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                  zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n,
                  c);
    }

    double volume = n * c * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename in_type, typename out_type>
void bench_dequantize(benchmark::State & state) {
    int64_t n, c;
    n = state.range(0);
    c = state.range(1);
    benchmark::DoNotOptimize(n);
    benchmark::DoNotOptimize(c);

    int64_t               in_offset = 0, out_offset = 0, scale_offset = 0, zp_offset = 0;
    std::vector<in_type>  scale_tensor_values(n);
    std::vector<in_type>  in_tensor_values(n * c);
    std::vector<out_type> zp_tensor_values(n);
    std::vector<out_type> out_tensor_values(n * c);
    std::vector<out_type> ref_tensor_values(n * c);

    const std::array<int64_t, 2> in_stride  = { 1, sizeof(in_type) };
    const std::array<int64_t, 2> out_stride = { 1, sizeof(out_type) };

    const std::array<int64_t, 1> scale_stride = { sizeof(out_type) };
    const std::array<int64_t, 1> zp_stride    = { sizeof(in_type) };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_dequantize_function(core_info.arch_info.value, typeid(in_type),
                                                                         typeid(out_type));
    self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
              zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n, c);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, scale_tensor_values.data(), scale_offset, scale_stride,
                  zp_tensor_values.data(), zp_offset, zp_stride, out_tensor_values.data(), out_offset, out_stride, n,
                  c);
    }

    double volume = n * c * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void quantize_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(quantize_arg_names);
    b->Args({ 256, 1 });
    b->Args({ 256, 256 });
    b->Args({ 1024, 1 });
    b->Args({ 1024, 1024 });
    b->Args({ 8192, 1 });
    b->Args({ 8192, 8192 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_quantize, ScalarBackend, float, int32_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, ScalarBackend, float, int16_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, ScalarBackend, float, int8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, ScalarBackend, float, uint8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, ScalarBackend, _spe_fp16_, int8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, ScalarBackend, _spe_fp16_, uint8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, ScalarBackend, int32_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, ScalarBackend, int16_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, ScalarBackend, int8_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, ScalarBackend, uint8_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, ScalarBackend, int8_t, _spe_fp16_)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, ScalarBackend, uint8_t, _spe_fp16_)->Apply(quantize_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_quantize, RvvBackend, float, int32_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, RvvBackend, float, int16_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, RvvBackend, float, int8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, RvvBackend, float, uint8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, RvvBackend, _spe_fp16_, int8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_quantize, RvvBackend, _spe_fp16_, uint8_t)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, RvvBackend, int32_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, RvvBackend, int16_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, RvvBackend, int8_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, RvvBackend, uint8_t, float)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, RvvBackend, int8_t, _spe_fp16_)->Apply(quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_dequantize, RvvBackend, uint8_t, _spe_fp16_)->Apply(quantize_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
