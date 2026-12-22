// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> avgpool_nc_quantize_single_arg_names = { "pixels", "channels",
                                                                               "kernel_elements" };

template <typename Backend, typename datatype>
void bench_avgpool_nc_quantize_single_k9(benchmark::State & state) {
    const size_t kb = 9;
    int64_t      output_pixels, channels, kernel_elements;
    output_pixels   = state.range(0);
    channels        = state.range(1);
    kernel_elements = state.range(2);
    benchmark::DoNotOptimize(output_pixels);
    benchmark::DoNotOptimize(channels);
    benchmark::DoNotOptimize(kernel_elements);

    int64_t in_stride_0  = sizeof(datatype) * channels;
    int64_t out_stride_0 = sizeof(datatype) * channels;

    int64_t in_offset        = 0;
    int64_t out_offset       = 0;
    int64_t input_increment  = 1;
    int64_t output_increment = 1;
    size_t  out_size         = output_pixels * channels;
    size_t  in_size          = kernel_elements * output_pixels * channels;
    size_t  mask_size        = kernel_elements;

    datatype in_zero_point  = 2;
    float    in_scale       = 1.2;
    datatype out_zero_point = 3;
    float    out_scale      = 2.2;

    std::vector<datatype> pad_tensor_values(channels);
    std::vector<datatype> in_tensor_values(in_size);

    std::vector<int64_t> mask_tensor_values(mask_size, -1);
    std::vector<int64_t> mask_ref_tensor_values(mask_size, -1);
    for (int64_t ii = 0; ii < kernel_elements; ii += 1) {
        mask_tensor_values[ii]     = 22;
        mask_ref_tensor_values[ii] = mask_tensor_values[ii];
    }
    std::vector<int8_t> out_tensor_values(out_size, 0);
    std::vector<int8_t> ref_tensor_values(out_size, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MinMaxClip.min_value;
    epilogue.parameters.MinMaxClip.max_value;
    std::vector<float> buffer(channels, 0);
    epilogue.tls_scratch_buffer      = buffer.data();
    epilogue.tls_scratch_buffer_size = channels * sizeof(float);

    int32_t col_sum                             = 1.0;
    epilogue.parameters.MMT4D.cols_sum          = &col_sum;
    float scale                                 = 1.0;
    epilogue.parameters.ReQuantAndDeQuant.scale = &scale;

    datatype * pptr     = in_tensor_values.data();
    int64_t    mask_max = 100;
    std::vector<datatype *> in_ptr(kernel_elements);
    for (int ii = 0; ii < kernel_elements; ii += 1) {
        in_ptr[ii] = pptr + ii * output_pixels * channels;
    }
    int64_t channel_start = 0;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_avgpool_nc_quantize_single_function(
        core_info.arch_info.value, typeid(int8_t), typeid(int8_t), kb, EPILOGUE_TYPE_MINMAXCLIP);

    self_func((const void **) (in_ptr.data()), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
              pad_tensor_values.data(), out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels,
              kernel_elements, input_increment, output_increment, channel_start, &epilogue);
    for (auto _ : state) {
        self_func((const void **) (in_ptr.data()), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
                  pad_tensor_values.data(), out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels,
                  kernel_elements, input_increment, output_increment, channel_start, &epilogue);
    }
    double volume = channels * kernel_elements * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void avgpool_nc_quantize_single_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_PIXELS_RANGE   = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 32, 33, 64, 1024 };
    const std::vector<int64_t> TEST_DATA_REDUCE_ELEMENTS_RANGE = { 9, 16, 17, 32, 33, 256, 2048 };
    b->ArgNames(avgpool_nc_quantize_single_arg_names);
    for (size_t kk = 0; kk < TEST_DATA_REDUCE_PIXELS_RANGE.size(); kk++) {
        for (size_t ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
            for (size_t jj = 0; jj < TEST_DATA_REDUCE_ELEMENTS_RANGE.size(); jj++) {
                b->Args({ TEST_DATA_REDUCE_PIXELS_RANGE[kk], TEST_DATA_REDUCE_CHANNELS_RANGE[ii],
                          TEST_DATA_REDUCE_ELEMENTS_RANGE[jj] });
            }
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_avgpool_nc_quantize_single_k9, ScalarBackend, int8_t)
    ->Apply(avgpool_nc_quantize_single_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_avgpool_nc_quantize_single_k9, ScalarBackend, uint8_t)
    ->Apply(avgpool_nc_quantize_single_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_avgpool_nc_quantize_single_k9, RvvBackend, int8_t)
    ->Apply(avgpool_nc_quantize_single_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_avgpool_nc_quantize_single_k9, RvvBackend, uint8_t)
    ->Apply(avgpool_nc_quantize_single_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_RVV
