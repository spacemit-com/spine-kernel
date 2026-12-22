// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> col2im_nwc_arg_names = {
    "kh", "kw", "oh", "ow", "sh", "sw", "dh", "dw", "ph", "pw", "input_channels"
};

template <typename Backend> void bench_col2im_nwc(benchmark::State & state) {
    int64_t kernel_h, kernel_w, output_h, output_w, stride_h, stride_w, dilation_h, dilation_w, pad_h, pad_w,
        input_channels;
    kernel_h       = state.range(0);
    kernel_w       = state.range(1);
    output_h       = state.range(2);
    output_w       = state.range(3);
    stride_h       = state.range(4);
    stride_w       = state.range(5);
    dilation_h     = state.range(6);
    dilation_w     = state.range(7);
    pad_h          = state.range(8);
    pad_w          = state.range(9);
    input_channels = state.range(10);
    benchmark::DoNotOptimize(kernel_h);
    benchmark::DoNotOptimize(kernel_w);
    benchmark::DoNotOptimize(output_h);
    benchmark::DoNotOptimize(output_w);
    benchmark::DoNotOptimize(stride_h);
    benchmark::DoNotOptimize(stride_w);
    benchmark::DoNotOptimize(dilation_h);
    benchmark::DoNotOptimize(dilation_w);
    benchmark::DoNotOptimize(pad_h);
    benchmark::DoNotOptimize(pad_w);
    benchmark::DoNotOptimize(input_channels);

    using in_dtype  = int32_t;
    using out_dtype = int8_t;

    int64_t group_channels = input_channels;
    int64_t dkernel_h      = dilation_h * (kernel_h - 1) + 1;
    int64_t dkernel_w      = dilation_w * (kernel_w - 1) + 1;
    int64_t input_h        = (output_h + 2 * pad_h - dkernel_h) / stride_h + 1;
    int64_t input_w        = (output_w + 2 * pad_w - dkernel_w) / stride_w + 1;

    std::vector<int64_t> output_shape = { output_h, output_w };
    std::vector<int64_t> kernel_shape = { kernel_h, kernel_w };
    std::vector<int64_t> stride       = { stride_h, stride_w };
    std::vector<int64_t> dilation     = { dilation_h, dilation_w };
    std::vector<int64_t> pad          = { pad_h, pad_w, pad_h, pad_w };

    int64_t data_col_size = input_h * input_w * dkernel_h * dkernel_w * group_channels;
    int64_t output_size   = output_h * output_w * input_channels;

    std::vector<in_dtype>  dataColTensorValues(data_col_size, 1);
    out_dtype              padding_value = 0;
    std::vector<out_dtype> dataImTensorValues(output_size);
    std::vector<float>     scale_tensor_values(input_channels, 1.0f);
    std::vector<float>     bias_tensor_values(input_channels, 0.0f);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(mlir::speir::numeric_limits_min<out_dtype>());
    epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(mlir::speir::numeric_limits_max<out_dtype>());
    epilogue.parameters.AddBias.bias         = bias_tensor_values.data();

    epilogue.parameters.ReQuantAndDeQuant.zero_point = 0;
    epilogue.parameters.ReQuantAndDeQuant.scale      = scale_tensor_values.data();

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_col2im_nwc_function(
        core_info.arch_info.value, typeid(in_dtype), typeid(out_dtype), 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    if (!self_func) {
        throw std::runtime_error("spe_col2im_nwc benchmark config is not registered");
    }
    int64_t rank_cur     = 0;
    int64_t output_start = 0;
    int64_t output_count = output_h * output_w;
    self_func(dataColTensorValues.data(), group_channels, input_channels, output_shape.data(), kernel_shape.data(),
              stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count,
              dataImTensorValues.data(), &padding_value, &epilogue);
    for (auto _ : state) {
        self_func(dataColTensorValues.data(), group_channels, input_channels, output_shape.data(), kernel_shape.data(),
                  stride.data(), dilation.data(), pad.data(), rank_cur, output_start, output_count,
                  dataImTensorValues.data(), &padding_value, &epilogue);
    }
    double volume = data_col_size * sizeof(in_dtype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void col2im_nwc_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(col2im_nwc_arg_names);
    b->Args({ 3, 3, 56,  56,  1, 1, 1, 1, 1, 1, 64  });
    b->Args({ 3, 3, 28,  28,  1, 1, 1, 1, 1, 1, 128 });
    b->Args({ 3, 3, 14,  14,  1, 1, 1, 1, 1, 1, 256 });
    b->Args({ 3, 3, 7,   7,   1, 1, 1, 1, 1, 1, 512 });
    b->Args({ 3, 3, 112, 112, 2, 2, 1, 1, 1, 1, 64  });
    b->Args({ 3, 3, 56,  56,  2, 2, 1, 1, 1, 1, 128 });
    b->Args({ 3, 3, 28,  28,  2, 2, 1, 1, 1, 1, 256 });
    b->Args({ 3, 3, 14,  14,  2, 2, 1, 1, 1, 1, 512 });
    b->Args({ 4, 4, 112, 112, 2, 2, 1, 1, 1, 1, 64  });
    b->Args({ 4, 4, 56,  56,  2, 2, 1, 1, 1, 1, 128 });
    b->Args({ 4, 4, 28,  28,  2, 2, 1, 1, 1, 1, 256 });
    b->Args({ 4, 4, 14,  14,  2, 2, 1, 1, 1, 1, 512 });
    b->Args({ 1, 1, 56,  56,  1, 1, 1, 1, 0, 0, 64  });
    b->Args({ 1, 1, 28,  28,  1, 1, 1, 1, 0, 0, 128 });
    b->Args({ 1, 1, 14,  14,  1, 1, 1, 1, 0, 0, 256 });
    b->Args({ 1, 1, 7,   7,   1, 1, 1, 1, 0, 0, 512 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_col2im_nwc, ScalarBackend)->Apply(col2im_nwc_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_col2im_nwc, RvvBackend)->Apply(col2im_nwc_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
