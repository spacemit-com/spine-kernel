// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> dwconv_nc_quantize_channel_arg_names = { "pixels", "channels" };

template <typename Backend, typename in_type, typename out_type, size_t kb, size_t epilogue_type>
void bench_dwconv_nc_quantize_channel(benchmark::State & state) {
    int64_t output_pixels, channels, kernel_elements;
    output_pixels   = state.range(0);
    channels        = state.range(1);
    kernel_elements = channels;

    int64_t in_stride_0     = sizeof(in_type) * channels;
    int64_t kernel_stride_0 = sizeof(in_type);
    int64_t out_stride_0    = sizeof(out_type) * channels;

    int64_t in_offset        = 0;
    int64_t kernel_offset    = 0;
    int64_t out_offset       = 0;
    int64_t input_increment  = 1;
    int64_t output_increment = 1;
    size_t  out_size         = output_pixels * channels;
    size_t  in_size          = output_pixels * kernel_elements * channels;
    size_t  mask_size        = kernel_elements;

    std::vector<in_type> pad_tensor_values(channels);
    std::vector<in_type> in_tensor_values(in_size);
    std::vector<in_type> kernel_tensor_values(kernel_elements * channels);

    std::vector<int32_t> colsum_tensor_values(channels);
    std::vector<float>   scale_tensor_values(channels);
    std::vector<float>   bias_tensor_values(channels);

    std::vector<int64_t> mask_tensor_values(mask_size, -1);
    for (int64_t ii = 0; ii < kernel_elements; ii += 1) {
        mask_tensor_values[ii] = 22;
    }
    std::vector<out_type> out_tensor_values(out_size, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    epilogue.parameters.MinMaxClip.min_value = static_cast<int32_t>(mlir::speir::numeric_limits_min<in_type>());
    epilogue.parameters.MinMaxClip.max_value = static_cast<int32_t>(mlir::speir::numeric_limits_max<in_type>());
    std::vector<float> buffer(channels, 0);
    epilogue.tls_scratch_buffer        = buffer.data();
    epilogue.tls_scratch_buffer_size   = channels * sizeof(float);
    epilogue.parameters.MMT4D.cols_sum = colsum_tensor_values.data();
    epilogue.parameters.AddBias.bias   = bias_tensor_values.data();

    epilogue.parameters.ReQuantAndDeQuant.zero_point = 0;
    epilogue.parameters.ReQuantAndDeQuant.scale      = scale_tensor_values.data();

    in_type *              pptr     = in_tensor_values.data();
    int64_t                mask_max = 100;
    std::vector<in_type *> in_ptr(kernel_elements);
    for (int ii = 0; ii < kernel_elements; ii += 1) {
        in_ptr[ii] = pptr + ii * channels;
    }
    in_type *              weight_pptr = kernel_tensor_values.data();
    std::vector<in_type *> weight_ptr(kernel_elements);
    for (int ii = 0; ii < kernel_elements; ii += 1) {
        weight_ptr[ii] = weight_pptr + ii * channels;
    }
    int64_t channel_start = 0;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_dwconv_nc_quantize_channel_function(
        core_info.arch_info.value, typeid(in_type), typeid(out_type), kb, epilogue_type);
    self_func((const void **) (in_ptr.data()), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
              pad_tensor_values.data(), (const void **) (weight_ptr.data()), kernel_offset, kernel_stride_0,
              out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels, kernel_elements,
              input_increment, output_increment, channel_start, &epilogue);
    for (auto _ : state) {
        self_func((const void **) (in_ptr.data()), in_offset, in_stride_0, mask_tensor_values.data(), mask_max,
                  pad_tensor_values.data(), (const void **) (weight_ptr.data()), kernel_offset, kernel_stride_0,
                  out_tensor_values.data(), out_offset, out_stride_0, output_pixels, channels, kernel_elements,
                  input_increment, output_increment, channel_start, &epilogue);
    }
    double volume = in_size * sizeof(in_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void dwconv_nc_quantize_channel_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_N_RANGE = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_C_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(dwconv_nc_quantize_channel_arg_names);
    for (int kk = 0; kk < TEST_DATA_N_RANGE.size(); kk++) {
        for (int ii = 0; ii < TEST_DATA_C_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_N_RANGE[kk], TEST_DATA_C_RANGE[ii] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, ScalarBackend, int8_t, int8_t, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, ScalarBackend, int8_t, int8_t, 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, ScalarBackend, int8_t, int8_t, 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, ScalarBackend, int8_t, float, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, RvvBackend, int8_t, int8_t, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, RvvBackend, int8_t, int8_t, 25, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, RvvBackend, int8_t, int8_t, 49, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_dwconv_nc_quantize_channel, RvvBackend, int8_t, float, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
    ->Apply(dwconv_nc_quantize_channel_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_RVV
