// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> resize_nearest_nc_arg_names = { "n", "channels", "h", "w", "scale_w", "scale_h" };

template <typename Backend, typename datatype, size_t rank>
void bench_resize_nearest_nc(benchmark::State & state) {
    int64_t n, channels, h, w;
    float   scale_w, scale_h;
    n        = state.range(0);
    channels = state.range(1);
    h        = state.range(2);
    w        = state.range(3);
    scale_w  = (float) state.range(4);
    scale_h  = (float) state.range(5);

    int64_t in_offset  = 0;
    int64_t out_offset = 0;
    int64_t insize     = n * channels * h * w;
    int64_t outsize    = n * channels * h * w * scale_w * scale_h;

    std::vector<datatype> in_tensor_values(insize);
    std::vector<datatype> out_tensor_values(outsize);

    int64_t input_stride  = sizeof(datatype) * channels;
    int64_t output_stride = sizeof(datatype) * channels;
    int64_t output_start  = 0;
    int64_t output_count  = n * h * w * scale_w * scale_h;

    const std::array<int64_t, 2> InSizeArray  = { h, w };
    const std::array<int64_t, 2> OutSizeArray = { (int64_t) (h * scale_h), (int64_t) (w * scale_w) };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_resize_nearest_nc_function(
        core_info.arch_info.value, typeid(datatype),
        mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC, 2);
    self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
              nullptr, channels, InSizeArray.data(), OutSizeArray.data(), output_start, output_count);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, input_stride, out_tensor_values.data(), out_offset, output_stride,
                  nullptr, channels, InSizeArray.data(), OutSizeArray.data(), output_start, output_count);
    }
    double volume = insize * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void resize_nearest_nc_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_RESIZE_N_RANGE = { 1, 2 };
    const std::vector<int64_t> TEST_DATA_RESIZE_C_RANGE = { 4, 514 };
    const std::vector<int64_t> TEST_DATA_RESIZE_H_RANGE = { 8, 63 };
    const std::vector<int64_t> TEST_DATA_RESIZE_W_RANGE = { 4, 32 };
    const std::vector<int64_t> TEST_DATA_RESIZE_S_RANGE = { 1, 2, 4 };
    b->ArgNames(resize_nearest_nc_arg_names);
    for (size_t i0 = 0; i0 < TEST_DATA_RESIZE_N_RANGE.size(); i0++) {
        for (size_t i1 = 0; i1 < TEST_DATA_RESIZE_C_RANGE.size(); i1++) {
            for (size_t i2 = 0; i2 < TEST_DATA_RESIZE_H_RANGE.size(); i2++) {
                for (size_t i3 = 0; i3 < TEST_DATA_RESIZE_W_RANGE.size(); i3++) {
                    for (size_t i4 = 0; i4 < TEST_DATA_RESIZE_S_RANGE.size(); i4++) {
                        for (size_t i5 = 0; i5 < TEST_DATA_RESIZE_S_RANGE.size(); i5++) {
                            b->Args({ TEST_DATA_RESIZE_N_RANGE[i0], TEST_DATA_RESIZE_C_RANGE[i1],
                                      TEST_DATA_RESIZE_H_RANGE[i2], TEST_DATA_RESIZE_W_RANGE[i3],
                                      TEST_DATA_RESIZE_S_RANGE[i4], TEST_DATA_RESIZE_S_RANGE[i5] });
                        }
                    }
                }
            }
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, ScalarBackend, float, 2)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, ScalarBackend, _spe_fp16_, 2)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, ScalarBackend, int8_t, 2)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, ScalarBackend, float, 1)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, ScalarBackend, _spe_fp16_, 1)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, ScalarBackend, int8_t, 1)->Apply(resize_nearest_nc_cases)->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, RvvBackend, float, 2)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, RvvBackend, _spe_fp16_, 2)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, RvvBackend, int8_t, 2)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, RvvBackend, float, 1)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, RvvBackend, _spe_fp16_, 1)->Apply(resize_nearest_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_resize_nearest_nc, RvvBackend, int8_t, 1)->Apply(resize_nearest_nc_cases)->UseRealTime();
#endif // BENCH_REGISTER_RVV
