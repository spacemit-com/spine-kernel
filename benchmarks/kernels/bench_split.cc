// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_split_arg_names = { "M", "N" };

template <typename Backend, size_t element_bytes> void bench_split_func(benchmark::State & state) {
    int64_t rows = state.range(0);
    int64_t cols = state.range(1);

    using data_type = typename type_selector<element_bytes>::type;

    // Input buffer: [rows, cols]
    std::vector<data_type> input_tensor(rows * cols);

    // Output buffers: split into 2 equal parts along axis=1
    int64_t                split_size = cols / 2;
    std::vector<data_type> output0_tensor(rows * split_size);
    std::vector<data_type> output1_tensor(rows * split_size);

    // Prepare output pointers array
    void * outputs[2] = { output0_tensor.data(), output1_tensor.data() };

    // Strides for contiguous row-major layout
    std::array<int64_t, 2> input_stride  = { cols * element_bytes, element_bytes };
    std::array<int64_t, 2> output_stride = { split_size * element_bytes, element_bytes };
    std::array<int64_t, 2> input_shape   = { rows, cols };

    // Get IME2 split function
    auto core_info = Backend::GetCoreInfo();

    auto split_func = mlir::speir::spekernel::get_spe_split_function(core_info.arch_info.value, element_bytes);

    for (auto _ : state) {
        split_func(input_tensor.data(), 0, input_stride, outputs, output_stride, nullptr, 1, 2, input_shape);
    }

    // Bandwidth statistics: read input + write two outputs = 2x data movement
    double volume = rows * cols * element_bytes * 2;
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void bench_split_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_split_arg_names);
    // Case 1: [160*160, 32] -> split to [25600, 16] + [25600, 16]
    b->Args({ 160 * 160, 32 });
    b->Args({ 4 * 32 * 160 * 160, 32 });
    // Case 2: [80*80, 64] -> split to [6400, 32] + [6400, 32]
    b->Args({ 80 * 80, 64 });
    b->Args({ 4 * 32 * 80 * 80, 64 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_split_func, ScalarBackend, 1)->Apply(bench_split_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_split_func, Ime2Backend, 1)->Apply(bench_split_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
