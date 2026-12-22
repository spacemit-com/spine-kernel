// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> reduce_avg_nc_quantize_channel_arg_names = { "channels", "kernel_elements" };

template <typename Backend, typename in_type>
void bench_reduce_avg_nc_quantize_channel(benchmark::State & state) {
    int64_t channels, kernel_elements;
    channels        = state.range(0);
    kernel_elements = state.range(1);
    benchmark::DoNotOptimize(channels);
    benchmark::DoNotOptimize(kernel_elements);

    std::array<int64_t, 2> in_stride  = { channels * static_cast<int64_t>(sizeof(in_type)),
                                          static_cast<int64_t>(sizeof(in_type)) };
    std::array<int64_t, 2> out_stride = { channels * static_cast<int64_t>(sizeof(in_type)),
                                          static_cast<int64_t>(sizeof(in_type)) };

    std::vector<in_type> in_tensor_values(channels * kernel_elements);
    std::vector<in_type> out_tensor_values(channels);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_reduce_avg_nc_quantize_channel_function(
        core_info.arch_info.value, typeid(in_type), typeid(in_type), EPILOGUE_TYPE_NONE);
    self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, channels, kernel_elements,
              0, &epilogue);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), 0, in_stride, out_tensor_values.data(), 0, out_stride, channels,
                  kernel_elements, 0, &epilogue);
    }
    double volume = channels * kernel_elements * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void reduce_avg_nc_quantize_channel_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 32, 33, 64, 128, 1024 };
    const std::vector<int64_t> TEST_DATA_REDUCE_ELEMENTS_RANGE = { 8, 9, 16, 17, 32, 33, 128, 256, 1024, 2048 };
    b->ArgNames(reduce_avg_nc_quantize_channel_arg_names);
    for (size_t ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
        for (size_t jj = 0; jj < TEST_DATA_REDUCE_ELEMENTS_RANGE.size(); jj++) {
            b->Args({ TEST_DATA_REDUCE_CHANNELS_RANGE[ii], TEST_DATA_REDUCE_ELEMENTS_RANGE[jj] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_reduce_avg_nc_quantize_channel, ScalarBackend, int8_t)
    ->Apply(reduce_avg_nc_quantize_channel_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_reduce_avg_nc_quantize_channel, RvvBackend, int8_t)
    ->Apply(reduce_avg_nc_quantize_channel_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_RVV
