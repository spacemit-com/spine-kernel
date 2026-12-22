// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> patch_embedding_pack_3d_arg_names = { "ph", "pw" };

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
          int64_t channels>
void bench_patch_embedding_pack_3d_impl(benchmark::State & state) {
    const int64_t in_element_bytes  = sizeof(in_type);
    const int64_t out_element_bytes = sizeof(out_type);

    const int64_t patch_grid_h = state.range(0);
    const int64_t patch_grid_w = state.range(1);
    benchmark::DoNotOptimize(patch_grid_h);
    benchmark::DoNotOptimize(patch_grid_w);

    const int64_t input_h      = 1 + (kernel_h - 1) * dilation_h + (patch_grid_h - 1) * stride_h;
    const int64_t input_w      = 1 + (kernel_w - 1) * dilation_w + (patch_grid_w - 1) * stride_w;
    const int64_t output_count = patch_grid_h * patch_grid_w;
    const int64_t kc           = (kernel_h * kernel_w * channels + kb - 1) / kb;
    const int64_t mc           = (output_count + mb - 1) / mb;

    const int64_t input_size  = input_h * input_w * channels;
    const int64_t output_size = mc * kc * mb * kb;

    std::vector<in_type>  input_tensor_values(input_size);
    std::vector<out_type> output_tensor_values(output_size);
    out_type              padding_value = static_cast<out_type>(1);

    const std::array<int64_t, 3> input_shape = { input_h, input_w, channels };
    const std::array<int64_t, 3> input_stride = {
        in_element_bytes * input_w * channels,
        in_element_bytes * channels,
        in_element_bytes,
    };
    const std::array<int64_t, 4> output_shape = { mc, kc, mb, kb };
    const std::array<int64_t, 4> output_stride = {
        out_element_bytes * kc * mb * kb,
        out_element_bytes * mb * kb,
        out_element_bytes * kb,
        out_element_bytes,
    };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_patch_embedding_pack_3d_function(
        core_info.arch_info.value, in_element_bytes, out_element_bytes, mb, kb, { kernel_h, kernel_w },
        { stride_h, stride_w }, { dilation_h, dilation_w }, { 0, 0, 0, 0 });
    if (!self_func) {
        state.SkipWithError("patch_embedding_pack_3d function is not available for this benchmark combination");
        return;
    }

    self_func(input_tensor_values.data(), 0, input_stride, output_tensor_values.data(), 0, output_stride,
              input_shape.data(), output_shape.data(), 0, mc, output_count, &padding_value);

    for (auto _ : state) {
        self_func(input_tensor_values.data(), 0, input_stride, output_tensor_values.data(), 0, output_stride,
                  input_shape.data(), output_shape.data(), 0, mc, output_count, &padding_value);
        benchmark::DoNotOptimize(output_tensor_values.data());
        benchmark::ClobberMemory();
    }

    const double logical_read_bytes = static_cast<double>(output_count) * kernel_h * kernel_w * channels *
                                      sizeof(in_type);
    const double packed_write_bytes = static_cast<double>(output_size) * sizeof(out_type);
    state.counters["GBS"] = benchmark::Counter(state.iterations() * (logical_read_bytes + packed_write_bytes) /
                                                    (1024.0 * 1024.0 * 1024.0),
                                                benchmark::Counter::kIsRate);
}

static void patch_embedding_pack_3d_patch16_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(patch_embedding_pack_3d_arg_names);
    b->Args({ 1,  1  });
    b->Args({ 1,  15 });
    b->Args({ 1,  16 });
    b->Args({ 1,  17 });
    b->Args({ 2,  9  });
    b->Args({ 4,  4  });
    b->Args({ 5,  7  });
    b->Args({ 5,  16 });
    b->Args({ 16, 5  });
    b->Args({ 16, 16 });
    b->Args({ 1,  40 });
    b->Args({ 40, 1  });
    b->Args({ 10, 40 });
    b->Args({ 40, 10 });
    b->Args({ 40, 40 });
}

#if defined(BENCH_REGISTER_SCALAR)
void bench_scalar_patch_embedding_pack_3d_f16f16_m16k8_k16x16_s16x16_d1x1_c3(benchmark::State & state) {
    bench_patch_embedding_pack_3d_impl<ScalarBackend, _spe_fp16_, _spe_fp16_, 16, 8, 16, 16, 16, 16, 1, 1, 3>(state);
}

void bench_scalar_patch_embedding_pack_3d_f16f16_m16k8_k16x16_s16x16_d1x1_c4(benchmark::State & state) {
    bench_patch_embedding_pack_3d_impl<ScalarBackend, _spe_fp16_, _spe_fp16_, 16, 8, 16, 16, 16, 16, 1, 1, 4>(state);
}

void bench_scalar_patch_embedding_pack_3d_s8s8_m16k16_k16x16_s16x16_d1x1_c3(benchmark::State & state) {
    bench_patch_embedding_pack_3d_impl<ScalarBackend, int8_t, int8_t, 16, 16, 16, 16, 16, 16, 1, 1, 3>(state);
}

void bench_scalar_patch_embedding_pack_3d_s8s8_m16k16_k16x16_s16x16_d1x1_c4(benchmark::State & state) {
    bench_patch_embedding_pack_3d_impl<ScalarBackend, int8_t, int8_t, 16, 16, 16, 16, 16, 16, 1, 1, 4>(state);
}

BENCHMARK(bench_scalar_patch_embedding_pack_3d_f16f16_m16k8_k16x16_s16x16_d1x1_c3)
    ->Apply(patch_embedding_pack_3d_patch16_cases)
    ->UseRealTime();
BENCHMARK(bench_scalar_patch_embedding_pack_3d_f16f16_m16k8_k16x16_s16x16_d1x1_c4)
    ->Apply(patch_embedding_pack_3d_patch16_cases)
    ->UseRealTime();
BENCHMARK(bench_scalar_patch_embedding_pack_3d_s8s8_m16k16_k16x16_s16x16_d1x1_c3)
    ->Apply(patch_embedding_pack_3d_patch16_cases)
    ->UseRealTime();
BENCHMARK(bench_scalar_patch_embedding_pack_3d_s8s8_m16k16_k16x16_s16x16_d1x1_c4)
    ->Apply(patch_embedding_pack_3d_patch16_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_IME2)
void bench_ime2_patch_embedding_pack_3d_f16f16_m16k8_k16x16_s16x16_d1x1_c4(benchmark::State & state) {
    bench_patch_embedding_pack_3d_impl<Ime2Backend, _spe_fp16_, _spe_fp16_, 16, 8, 16, 16, 16, 16, 1, 1, 4>(state);
}

void bench_ime2_patch_embedding_pack_3d_s8s8_m16k16_k16x16_s16x16_d1x1_c4(benchmark::State & state) {
    bench_patch_embedding_pack_3d_impl<Ime2Backend, int8_t, int8_t, 16, 16, 16, 16, 16, 16, 1, 1, 4>(state);
}

BENCHMARK(bench_ime2_patch_embedding_pack_3d_f16f16_m16k8_k16x16_s16x16_d1x1_c4)
    ->Apply(patch_embedding_pack_3d_patch16_cases)
    ->UseRealTime();
BENCHMARK(bench_ime2_patch_embedding_pack_3d_s8s8_m16k16_k16x16_s16x16_d1x1_c4)
    ->Apply(patch_embedding_pack_3d_patch16_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_IME2
