// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_concat_arg_names = { "M", "N" };

template <typename Backend, size_t element_bytes> void bench_concat_func(benchmark::State & state) {
    int64_t rows = state.range(0);
    int64_t cols = state.range(1);

    using data_type = typename type_selector<element_bytes>::type;

    int64_t num_inputs = 3;
    int64_t split_size = cols / num_inputs;

    std::vector<data_type> input0_tensor(rows * split_size);
    std::vector<data_type> input1_tensor(rows * split_size);
    std::vector<data_type> input2_tensor(rows * split_size);
    std::vector<data_type> output_tensor(rows * cols);

    void *                 inputs[3]        = { input0_tensor.data(), input1_tensor.data(), input2_tensor.data() };
    int64_t                input_offsets[3] = { 0, 0, 0 };
    std::array<int64_t, 2> input_strides[3];
    int64_t                concat_sizes[3] = { split_size, split_size, split_size };
    for (int i = 0; i < 3; ++i) {
        input_strides[i] = { split_size * element_bytes, element_bytes };
    }
    std::array<int64_t, 2> output_stride = { cols * element_bytes, element_bytes };
    std::array<int64_t, 2> output_shape  = { rows, cols };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_concat_function(core_info.arch_info.value, element_bytes);
    if (self_func == nullptr) {
        state.SkipWithError("ime2 concat kernel is not registered");
        return;
    }

    self_func(inputs, input_offsets, input_strides, output_tensor.data(), 0, output_stride, num_inputs, concat_sizes,
              output_shape);
    for (auto _ : state) {
        self_func(inputs, input_offsets, input_strides, output_tensor.data(), 0, output_stride, num_inputs,
                  concat_sizes, output_shape);
    }

    double volume = rows * cols * element_bytes * 2;
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void bench_concat_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_concat_arg_names);
    b->Args({ 160 * 160, 96 });
    b->Args({ 80 * 80, 192 });
    b->Args({ 40 * 40, 384 });
    b->Args({ 256, 1024 });
    b->Args({ 1024, 256 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_concat_func, ScalarBackend, 1)->Apply(bench_concat_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
#if defined(BENCH_REGISTER_IME2)
BENCHMARK_TEMPLATE(bench_concat_func, Ime2Backend, 1)->Apply(bench_concat_cases)->UseRealTime();
#endif  // BENCH_REGISTER_IME2
