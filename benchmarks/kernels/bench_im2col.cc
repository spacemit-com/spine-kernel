// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> im2col_arg_names = {
    "kh", "kw", "ih", "iw", "sh", "sw", "dh", "dw", "ph", "pw", "input_channels"
};

template <typename Backend>
void bench_im2col_s8(benchmark::State & state) {
    int64_t kernel_h, kernel_w, input_h, input_w, stride_h, stride_w, dilation_h, dilation_w, pad_h, pad_w,
        input_channels;
    kernel_h       = state.range(0);
    kernel_w       = state.range(1);
    input_h        = state.range(2);
    input_w        = state.range(3);
    stride_h       = state.range(4);
    stride_w       = state.range(5);
    dilation_h     = state.range(6);
    dilation_w     = state.range(7);
    pad_h          = state.range(8);
    pad_w          = state.range(9);
    input_channels = state.range(10);
    benchmark::DoNotOptimize(kernel_h);
    benchmark::DoNotOptimize(kernel_w);
    benchmark::DoNotOptimize(input_h);
    benchmark::DoNotOptimize(input_w);
    benchmark::DoNotOptimize(stride_h);
    benchmark::DoNotOptimize(stride_w);
    benchmark::DoNotOptimize(dilation_h);
    benchmark::DoNotOptimize(dilation_w);
    benchmark::DoNotOptimize(pad_h);
    benchmark::DoNotOptimize(pad_w);
    benchmark::DoNotOptimize(input_channels);
    int64_t              group_channels = 1;
    std::vector<int64_t> input_shape    = { input_h, input_w };
    std::vector<int64_t> kernel_shape   = { kernel_h, kernel_w };
    std::vector<int64_t> stride         = { stride_h, stride_w };
    std::vector<int64_t> dilation       = { dilation_h, dilation_w };
    std::vector<int64_t> pad            = { pad_h, pad_w };

    int64_t              actual_output_h = (input_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int64_t              actual_output_w = (input_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    std::vector<int64_t> output_shape    = { actual_output_h, actual_output_w };
    size_t               input_size      = input_channels * input_h * input_w;
    int64_t              data_col_size   = kernel_h * kernel_w * group_channels * actual_output_h * actual_output_w;

    std::vector<int8_t> InputTensorValues(input_size);
    int8_t              padding_value = -1;
    std::vector<int8_t> dataColTensorValues(data_col_size);

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_im2col_function(core_info.arch_info.value, sizeof(int8_t), 2);
    int64_t rank_cur     = 0;
    int64_t output_start = 0;
    int64_t output_count = actual_output_h * actual_output_w;
    self_func(InputTensorValues.data(), group_channels, input_channels, input_shape.data(), output_shape.data(),
              kernel_shape.data(), stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count,
              dataColTensorValues.data(), &padding_value);
    for (auto _ : state) {
        self_func(InputTensorValues.data(), group_channels, input_channels, input_shape.data(), output_shape.data(),
                  kernel_shape.data(), stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count,
                  dataColTensorValues.data(), &padding_value);
    }
    double volume = input_size * sizeof(int8_t);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void im2col_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(im2col_arg_names);
    // conv 7x7
    b->Args({ 7, 7, 224, 224, 2, 2, 1, 1, 3, 3, 3 });

    // 56x56
    b->Args({ 1, 1, 56, 56, 1, 1, 1, 1, 0, 0, 64 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 64 });
    b->Args({ 1, 1, 56, 56, 1, 1, 1, 1, 0, 0, 64 });
    b->Args({ 1, 1, 56, 56, 2, 2, 1, 1, 0, 0, 64 });
    b->Args({ 1, 1, 56, 56, 2, 2, 1, 1, 0, 0, 256 });
    b->Args({ 3, 3, 56, 56, 2, 2, 1, 1, 1, 1, 128 });
    b->Args({ 1, 1, 28, 28, 1, 1, 1, 1, 0, 0, 128 });
    b->Args({ 3, 3, 28, 28, 1, 1, 1, 1, 1, 1, 128 });
    b->Args({ 1, 1, 28, 28, 1, 1, 1, 1, 0, 0, 512 });

    // 14x14
    b->Args({ 1, 1, 28, 28, 2, 2, 1, 1, 0, 0, 512 });
    b->Args({ 3, 3, 28, 28, 2, 2, 1, 1, 1, 1, 256 });
    b->Args({ 1, 1, 14, 14, 1, 1, 1, 1, 0, 0, 256 });
    b->Args({ 3, 3, 14, 14, 1, 1, 1, 1, 1, 1, 256 });
    b->Args({ 1, 1, 14, 14, 1, 1, 1, 1, 0, 0, 1024 });

    // 7x7
    b->Args({ 1, 1, 14, 14, 2, 2, 1, 1, 0, 0, 1024 });
    b->Args({ 3, 3, 14, 14, 2, 2, 1, 1, 1, 1, 512 });
    b->Args({ 1, 1, 7, 7, 1, 1, 1, 1, 0, 0, 512 });
    b->Args({ 3, 3, 7, 7, 1, 1, 1, 1, 1, 1, 512 });
    b->Args({ 1, 1, 7, 7, 1, 1, 1, 1, 0, 0, 2048 });

    // small channels
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 1 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 2 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 4 });

    // big channels
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 128 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 256 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 512 });

    // spacial channels
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 3 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 7 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 15 });
    b->Args({ 3, 3, 56, 56, 1, 1, 1, 1, 1, 1, 31 });

    // boundary case
    b->Args({ 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1 });
    b->Args({ 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 64 });
    b->Args({ 7, 7, 7, 7, 1, 1, 1, 1, 3, 3, 128 });
    b->Args({ 3, 3, 56, 56, 2, 1, 1, 1, 1, 1, 64 });
    b->Args({ 3, 3, 56, 56, 1, 2, 1, 1, 1, 1, 128 });
    b->Args({ 3, 3, 56, 56, 1, 1, 2, 2, 2, 2, 64 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_im2col_s8, ScalarBackend)->Apply(im2col_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_im2col_s8, RvvBackend)->Apply(im2col_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
