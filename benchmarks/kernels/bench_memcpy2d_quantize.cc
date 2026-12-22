// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> memcpy2d_quantize_arg_names = { "pixels", "channels" };

template <typename Backend, typename datatype>
void bench_memcpy2d(benchmark::State & state) {
    int64_t n, c;
    n = state.range(0);
    c = state.range(1);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;
    int64_t size       = n * c;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);
    const int64_t         in_stride  = c * sizeof(datatype);
    const int64_t         out_stride = c * sizeof(datatype);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info.arch_info.value, sizeof(datatype));
    self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), in_offset, out_stride, n, c);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), in_offset, out_stride, n, c);
    }
    double volume = n * c * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename datatype>
void bench_memcpy2d_quantize(benchmark::State & state) {
    int64_t n, c;
    n = state.range(0);
    c = state.range(1);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;
    int64_t size       = n * c;
    float   in_scale   = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
    float   out_scale  = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];

    int32_t in_zero_point  = 2;
    int32_t out_zero_point = 3;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);
    const int64_t         in_stride  = c * sizeof(datatype);
    const int64_t         out_stride = c * sizeof(datatype);

    auto core_info = Backend::GetCoreInfo();
    auto self_func =
        mlir::speir::spekernel::get_spe_memcpy2d_quantize_function(core_info.arch_info.value, typeid(datatype));
    self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), in_offset, out_stride, in_scale,
              in_zero_point, out_scale, out_zero_point, n, c);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, out_tensor_values.data(), in_offset, in_stride,
                  in_scale, in_zero_point, out_scale, out_zero_point, n, c);
    }
    double volume = n * c * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void memcpy2d_quantize_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_PIXELS_RANGE   = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(memcpy2d_quantize_arg_names);
    for (int kk = 0; kk < TEST_DATA_REDUCE_PIXELS_RANGE.size(); kk++) {
        for (int ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_REDUCE_PIXELS_RANGE[kk], TEST_DATA_REDUCE_CHANNELS_RANGE[ii] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_memcpy2d, ScalarBackend, float)->Apply(memcpy2d_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, ScalarBackend, _spe_fp16_)->Apply(memcpy2d_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d_quantize, ScalarBackend, int8_t)->Apply(memcpy2d_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d_quantize, ScalarBackend, uint8_t)->Apply(memcpy2d_quantize_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_memcpy2d, RvvBackend, float)->Apply(memcpy2d_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d, RvvBackend, _spe_fp16_)->Apply(memcpy2d_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d_quantize, RvvBackend, int8_t)->Apply(memcpy2d_quantize_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_memcpy2d_quantize, RvvBackend, uint8_t)->Apply(memcpy2d_quantize_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
