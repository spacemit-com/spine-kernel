// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> softmax_nc_arg_names = { "pixels", "channels" };

template <typename Backend, typename datatype>
void bench_softmax_nc(benchmark::State & state) {
    int64_t n, c;
    n = state.range(0);
    c = state.range(1);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;
    int64_t size       = n * c;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);
    std::vector<float>    tensor_buffer(c + 8);
    for (int64_t i = 0; i < size; ++i) {
        in_tensor_values[i] = static_cast<datatype>(static_cast<float>((i % 25) - 12) * 0.5f);
    }

    int64_t input_stride  = sizeof(datatype) * c;
    int64_t output_stride = sizeof(datatype) * c;
    float   input_scale   = 1.0f;
    float   output_scale  = 1.0f;

    int32_t input_zero_point  = 0;
    int32_t output_zero_point = 0;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_softmax_nc_function(core_info.arch_info.value, typeid(datatype));
    self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride, n,
              c, tensor_buffer.data());
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  n, c, tensor_buffer.data());
    }
    double volume = n * c * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename datatype>
void bench_softmax_nc_quantize_single(benchmark::State & state) {
    int64_t n, c;
    n                  = state.range(0);
    c                  = state.range(1);
    int64_t in_offset  = 0;
    int64_t out_offset = 0;

    int64_t size = n * c;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);

    std::vector<float> tensor_buffer(c);
    for (int64_t i = 0; i < size; ++i) {
        in_tensor_values[i] = static_cast<datatype>(static_cast<float>((i % 25) - 12) * 0.5f);
    }

    int64_t input_stride  = sizeof(datatype) * c;
    int64_t output_stride = sizeof(datatype) * c;

    float input_scale  = 1;
    float output_scale = 1;

    int32_t input_zero_point  = 0;
    int32_t output_zero_point = 0;

    auto core_info = Backend::GetCoreInfo();
    int64_t precision_mode = 1;
    auto    self_func =
        mlir::speir::spekernel::get_spe_softmax_nc_quantize_single_function(core_info.arch_info.value, typeid(int8_t));
    self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride, n,
              c, tensor_buffer.data(), input_scale, input_zero_point, output_scale, output_zero_point, precision_mode);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  n, c, tensor_buffer.data(), input_scale, input_zero_point, output_scale, output_zero_point,
                  precision_mode);
    }
    double volume = n * c * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void softmax_nc_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_PIXELS_RANGE   = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_REDUCE_CHANNELS_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(softmax_nc_arg_names);
    for (size_t kk = 0; kk < TEST_DATA_REDUCE_PIXELS_RANGE.size(); kk++) {
        for (size_t ii = 0; ii < TEST_DATA_REDUCE_CHANNELS_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_REDUCE_PIXELS_RANGE[kk], TEST_DATA_REDUCE_CHANNELS_RANGE[ii] });
        }
    }

    // Keep the original Cartesian-product cases above for historical comparisons, then add
    // representative single-row, vector-tail, common model-width, and large-N workloads.
    const std::vector<std::pair<int64_t, int64_t>> extended_cases = {
        {1,     1   },
        { 1,    3   },
        { 1,    33  },
        { 1,    257 },
        { 1,    768 },
        { 1,    1024},
        { 1,    4096},
        { 8,    1   },
        { 8,    2   },
        { 16,   31  },
        { 16,   65  },
        { 16,   129 },
        { 16,   257 },
        { 16,   4096},
        { 64,   1   },
        { 64,   2   },
        { 64,   31  },
        { 64,   64  },
        { 64,   65  },
        { 64,   128 },
        { 64,   129 },
        { 64,   257 },
        { 64,   512 },
        { 64,   768 },
        { 64,   1024},
        { 256,  64  },
        { 256,  256 },
        { 256,  1024},
        { 1024, 64  },
        { 1024, 257 },
        { 1024, 1024}
    };
    for (const auto & [pixels, channels] : extended_cases) {
        b->Args({ pixels, channels });
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_softmax_nc, ScalarBackend, float)->Apply(softmax_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_softmax_nc, ScalarBackend, _spe_fp16_)->Apply(softmax_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_softmax_nc_quantize_single, ScalarBackend, int8_t)->Apply(softmax_nc_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_softmax_nc, RvvBackend, float)->Apply(softmax_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_softmax_nc, RvvBackend, _spe_fp16_)->Apply(softmax_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_softmax_nc_quantize_single, RvvBackend, int8_t)->Apply(softmax_nc_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
