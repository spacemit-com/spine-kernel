// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"
#include "spe_kernel_cxx_v2.h"

static const std::vector<std::string> im2col_pack_2d_arg_names = { "oh", "ow" };

template <typename Backend,
          typename in_type,
          typename out_type,
          int64_t mb,
          int64_t kb,
          int64_t kernel_h,
          int64_t kernel_w,
          int64_t stride_h,
          int64_t stride_w,
          int64_t dilation_h,
          int64_t dilation_w,
          int64_t input_channels>
void bench_im2col_pack_2d_impl(benchmark::State & state) {
    const int64_t in_element_bytes  = sizeof(in_type);
    const int64_t out_element_bytes = sizeof(out_type);

    int64_t oh = state.range(0);
    int64_t ow = state.range(1);
    benchmark::DoNotOptimize(oh);
    benchmark::DoNotOptimize(ow);

    const int64_t output_count = oh * ow;
    const int64_t hi           = 1 + (kernel_h - 1) * dilation_h + (oh - 1) * stride_h;
    const int64_t wi           = 1 + (kernel_w - 1) * dilation_w + (ow - 1) * stride_w;
    const int64_t in_stride_0  = in_element_bytes * wi * input_channels;
    const int64_t in_stride_1  = in_element_bytes * input_channels;
    const int64_t out_size_0   = static_cast<int64_t>(std::ceil((float) output_count / mb));
    const int64_t out_size_1   = static_cast<int64_t>(std::ceil((float) (kernel_h * kernel_w * input_channels) / kb));
    const int64_t out_stride_0 = out_element_bytes * mb * kb * out_size_1;
    const int64_t out_stride_1 = out_element_bytes * mb * kb;

    const int64_t in_size  = hi * wi * (input_channels + kb - 1) / kb * kb;
    const int64_t out_size = out_size_0 * out_size_1 * mb * kb;

    std::vector<in_type>  input_tensor_values(in_size);
    std::vector<out_type> output_tensor_values(out_size);
    out_type              padding_value = static_cast<out_type>(1);

    const std::array<int64_t, 3> in_shape_array   = { hi, wi, input_channels };
    const std::array<int64_t, 2> in_stride_array  = { in_stride_0, in_stride_1 };
    const std::array<int64_t, 4> out_shape_array  = { oh, ow, input_channels };
    const std::array<int64_t, 2> out_stride_array = { out_stride_0, out_stride_1 };

    using Layout   = mlir::speir::PackedPtr<std::array<std::byte, sizeof(out_type)>, mlir::speir::Tile2D<mb, kb>>;
    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_im2col_pack_2d_function_v2(
        core_info.arch_info.value, typeid(Layout), { kernel_h, kernel_w }, { stride_h, stride_w },
        { dilation_h, dilation_w });
    if (!self_func) {
        state.SkipWithError("im2col_pack_2d function is not available for this benchmark combination");
        return;
    }

    self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
              out_stride_array, in_shape_array.data(), out_shape_array.data(), 0, 0, 0, 0, (int64_t) 0, output_count,
              &padding_value);

    for (auto _ : state) {
        self_func(input_tensor_values.data(), (int64_t) 0, in_stride_array, output_tensor_values.data(), (int64_t) 0,
                  out_stride_array, in_shape_array.data(), out_shape_array.data(), 0, 0, 0, 0, (int64_t) 0,
                  output_count, &padding_value);
        benchmark::DoNotOptimize(output_tensor_values.data());
        benchmark::ClobberMemory();
    }

    const double logical_read_bytes =
        static_cast<double>(output_count) * kernel_h * kernel_w * input_channels * sizeof(in_type);
    const double packed_write_bytes = static_cast<double>(out_size) * sizeof(out_type);
    state.counters["GBS"] =
        benchmark::Counter(state.iterations() * (logical_read_bytes + packed_write_bytes) / (1024.0 * 1024.0 * 1024.0),
                           benchmark::Counter::kIsRate);
}

static void im2col_pack_2d_patch_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(im2col_pack_2d_arg_names);
    b->Args({ 1, 1 });
    b->Args({ 1, 15 });
    b->Args({ 4, 4 });
    b->Args({ 5, 7 });
    b->Args({ 16, 16 });
    b->Args({ 40, 40 });
}

static void im2col_pack_2d_s8_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(im2col_pack_2d_arg_names);
    b->Args({ 3, 8 });
    b->Args({ 7, 8 });
    b->Args({ 16, 17 });
    b->Args({ 32, 32 });
    b->Args({ 49, 48 });
    b->Args({ 48, 65 });
    b->Args({ 48, 129 });
}

#if defined(BENCH_REGISTER_RVV)
void bench_rvv_im2col_pack_2d_f32f32_m16k8_k8x8_s8x8_d1x1_c4(benchmark::State & state) {
    bench_im2col_pack_2d_impl<RvvBackend, float, float, 16, 8, 8, 8, 8, 8, 1, 1, 4>(state);
}

void bench_rvv_im2col_pack_2d_f32f32_m16k8_k16x16_s16x16_d1x1_c4(benchmark::State & state) {
    bench_im2col_pack_2d_impl<RvvBackend, float, float, 16, 8, 16, 16, 16, 16, 1, 1, 4>(state);
}

void bench_rvv_im2col_pack_2d_s8s8_m8k8_k7x8_s2x2_d1x1_c4(benchmark::State & state) {
    bench_im2col_pack_2d_impl<RvvBackend, int8_t, int8_t, 8, 8, 7, 8, 2, 2, 1, 1, 4>(state);
}

BENCHMARK(bench_rvv_im2col_pack_2d_f32f32_m16k8_k8x8_s8x8_d1x1_c4)->Apply(im2col_pack_2d_patch_cases)->UseRealTime();
BENCHMARK(bench_rvv_im2col_pack_2d_f32f32_m16k8_k16x16_s16x16_d1x1_c4)
    ->Apply(im2col_pack_2d_patch_cases)
    ->UseRealTime();
BENCHMARK(bench_rvv_im2col_pack_2d_s8s8_m8k8_k7x8_s2x2_d1x1_c4)->Apply(im2col_pack_2d_s8_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
