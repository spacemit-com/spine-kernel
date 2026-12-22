// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> resize_linear_nc_arg_names = { "n", "channels", "h", "w", "scale_w", "scale_h" };

template <typename Backend,
          typename datatype,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          size_t                                                rank>
void bench_resize_linear_nc(benchmark::State & state) {
    int64_t n, channels, h, w;
    float   scale_w, scale_h;
    n        = state.range(0);
    channels = state.range(1);
    h        = state.range(2);
    w        = state.range(3);
    scale_w  = static_cast<float>(state.range(4));
    scale_h  = static_cast<float>(state.range(5));

    int64_t output_h = static_cast<int64_t>(h * scale_h);
    int64_t output_w = static_cast<int64_t>(w * scale_w);

    std::vector<int64_t> in_size_array;
    std::vector<int64_t> out_size_array;
    int64_t              input_count  = 0;
    int64_t              output_count = 0;
    if constexpr (rank == 2) {
        in_size_array  = { h, w };
        out_size_array = { output_h, output_w };
        input_count    = n * h * w;
        output_count   = n * output_h * output_w;
    } else if constexpr (rank == 1) {
        in_size_array  = { w };
        out_size_array = { output_w };
        input_count    = n * w;
        output_count   = n * output_w;
    }

    int64_t insize  = input_count * channels;
    int64_t outsize = output_count * channels;

    std::vector<datatype> in_tensor_values(insize);
    std::vector<datatype> out_tensor_values(outsize);

    int64_t input_stride  = sizeof(datatype) * channels;
    int64_t output_stride = sizeof(datatype) * channels;
    int64_t output_start  = 0;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_resize_linear_nc_function(core_info.arch_info.value,
                                                                               typeid(datatype), coordinate_mode, rank);

    if (self_func == nullptr) {
        state.SkipWithError("resize_linear_nc function is not available for this benchmark combination");
        return;
    }

    for (auto _ : state) {
        self_func(in_tensor_values.data(), 0, input_stride, out_tensor_values.data(), 0, output_stride, nullptr,
                  channels, in_size_array.data(), out_size_array.data(), output_start, output_count);
    }

    double elements         = static_cast<double>(outsize);
    double bytes            = elements * sizeof(datatype) * (rank == 2 ? 5.0 : 3.0);
    state.counters["Elems"] = benchmark::Counter(uint64_t(state.iterations()) * elements, benchmark::Counter::kIsRate);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * bytes / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <size_t rank> static void resize_linear_nc_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(resize_linear_nc_arg_names);
    if constexpr (rank == 2) {
        b->Args({ 1, 4, 8, 4, 1, 1 });
        b->Args({ 1, 4, 8, 4, 2, 2 });
        b->Args({ 2, 7, 5, 3, 3, 2 });
        b->Args({ 1, 31, 7, 5, 2, 3 });
        b->Args({ 1, 514, 8, 4, 1, 1 });
        b->Args({ 1, 1024, 16, 16, 2, 2 });
    } else {
        b->Args({ 1, 4, 1, 4, 1, 1 });
        b->Args({ 1, 4, 1, 4, 2, 1 });
        b->Args({ 2, 7, 1, 5, 3, 1 });
        b->Args({ 1, 31, 1, 9, 2, 1 });
        b->Args({ 1, 514, 1, 4, 1, 1 });
        b->Args({ 1, 1024, 1, 16, 4, 1 });
    }
}

#define REGISTER_RESIZE_LINEAR_NC_BENCH(NAME, TYPE, MODE, RANK)                                                     \
    static void bench_resize_linear_nc_scalar_##NAME(benchmark::State & state) {                                     \
        bench_resize_linear_nc<ScalarBackend, TYPE, MODE, RANK>(state);                                              \
    }                                                                                                                 \
    static void bench_resize_linear_nc_rvv_##NAME(benchmark::State & state) {                                        \
        bench_resize_linear_nc<RvvBackend, TYPE, MODE, RANK>(state);                                                 \
    }

REGISTER_RESIZE_LINEAR_NC_BENCH(F32Asymmetric2D,
                                float,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(S8Asymmetric2D,
                                int8_t,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(F16Asymmetric2D,
                                _spe_fp16_,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(F32Asymmetric1D,
                                float,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                1)
REGISTER_RESIZE_LINEAR_NC_BENCH(S8Asymmetric1D,
                                int8_t,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                1)
REGISTER_RESIZE_LINEAR_NC_BENCH(F16Asymmetric1D,
                                _spe_fp16_,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
                                1)

REGISTER_RESIZE_LINEAR_NC_BENCH(F32HalfPixel2D,
                                float,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(S8HalfPixel2D,
                                int8_t,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(F16HalfPixel2D,
                                _spe_fp16_,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(F32HalfPixel1D,
                                float,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                1)
REGISTER_RESIZE_LINEAR_NC_BENCH(S8HalfPixel1D,
                                int8_t,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                1)
REGISTER_RESIZE_LINEAR_NC_BENCH(F16HalfPixel1D,
                                _spe_fp16_,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
                                1)

REGISTER_RESIZE_LINEAR_NC_BENCH(F32AlignCorners2D,
                                float,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(S8AlignCorners2D,
                                int8_t,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(F16AlignCorners2D,
                                _spe_fp16_,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                2)
REGISTER_RESIZE_LINEAR_NC_BENCH(F32AlignCorners1D,
                                float,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                1)
REGISTER_RESIZE_LINEAR_NC_BENCH(S8AlignCorners1D,
                                int8_t,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                1)
REGISTER_RESIZE_LINEAR_NC_BENCH(F16AlignCorners1D,
                                _spe_fp16_,
                                mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ALIGN_CORNERS,
                                1)

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK(bench_resize_linear_nc_scalar_F32Asymmetric2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_S8Asymmetric2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F16Asymmetric2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F32Asymmetric1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_S8Asymmetric1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F16Asymmetric1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F32HalfPixel2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_S8HalfPixel2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F16HalfPixel2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F32HalfPixel1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_S8HalfPixel1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F16HalfPixel1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F32AlignCorners2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_S8AlignCorners2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F16AlignCorners2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F32AlignCorners1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_S8AlignCorners1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_scalar_F16AlignCorners1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
#endif

#if defined(BENCH_REGISTER_RVV)
BENCHMARK(bench_resize_linear_nc_rvv_F32Asymmetric2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_S8Asymmetric2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F16Asymmetric2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F32Asymmetric1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_S8Asymmetric1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F16Asymmetric1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F32HalfPixel2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_S8HalfPixel2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F16HalfPixel2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F32HalfPixel1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_S8HalfPixel1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F16HalfPixel1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F32AlignCorners2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_S8AlignCorners2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F16AlignCorners2D)->Apply(resize_linear_nc_cases<2>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F32AlignCorners1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_S8AlignCorners1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
BENCHMARK(bench_resize_linear_nc_rvv_F16AlignCorners1D)->Apply(resize_linear_nc_cases<1>)->UseRealTime();
#endif
