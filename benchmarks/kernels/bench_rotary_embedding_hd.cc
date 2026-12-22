// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> rotary_embedding_hd_arg_names = { "batch", "seq_len", "num_heads", "head_dim" };

template <typename Backend, typename data_type, typename cache_type, bool interleaved>
void bench_rotary_embedding_hd(benchmark::State & state) {
    int64_t batch_size           = state.range(0);
    int64_t sequence_length      = state.range(1);
    int64_t num_heads            = state.range(2);
    int64_t head_dim             = state.range(3);
    int64_t rotary_embedding_dim = head_dim;

    benchmark::DoNotOptimize(batch_size);
    benchmark::DoNotOptimize(sequence_length);
    benchmark::DoNotOptimize(num_heads);
    benchmark::DoNotOptimize(head_dim);

    int64_t input_offset     = 0;
    int64_t cos_cache_offset = 0;
    int64_t sin_cache_offset = 0;
    int64_t output_offset    = 0;

    std::vector<data_type>  input_tensor(batch_size * sequence_length * num_heads * head_dim);
    std::vector<cache_type> cos_cache(sequence_length * rotary_embedding_dim);
    std::vector<cache_type> sin_cache(sequence_length * rotary_embedding_dim);
    std::vector<data_type>  output_tensor(batch_size * sequence_length * num_heads * head_dim);

    std::array<int64_t, 4> input_stride     = { sequence_length * num_heads * head_dim *
                                                    static_cast<int64_t>(sizeof(data_type)),
                                                num_heads * head_dim * static_cast<int64_t>(sizeof(data_type)),
                                                head_dim * static_cast<int64_t>(sizeof(data_type)),
                                                static_cast<int64_t>(sizeof(data_type)) };
    std::array<int64_t, 4> output_stride    = { sequence_length * num_heads * head_dim *
                                                    static_cast<int64_t>(sizeof(data_type)),
                                                num_heads * head_dim * static_cast<int64_t>(sizeof(data_type)),
                                                head_dim * static_cast<int64_t>(sizeof(data_type)),
                                                static_cast<int64_t>(sizeof(data_type)) };
    std::array<int64_t, 2> cos_cache_stride = { rotary_embedding_dim * static_cast<int64_t>(sizeof(cache_type)),
                                                static_cast<int64_t>(sizeof(cache_type)) };
    std::array<int64_t, 2> sin_cache_stride = { rotary_embedding_dim * static_cast<int64_t>(sizeof(cache_type)),
                                                static_cast<int64_t>(sizeof(cache_type)) };

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_rotary_embedding_hd_function(
        core_info.arch_info.value, typeid(data_type), typeid(cache_type), interleaved);
    self_func(input_tensor.data(), input_offset, input_stride, cos_cache.data(), cos_cache_offset, cos_cache_stride,
              sin_cache.data(), sin_cache_offset, sin_cache_stride, output_tensor.data(), output_offset, output_stride,
              batch_size, sequence_length, num_heads, head_dim, rotary_embedding_dim);
    for (auto _ : state) {
        self_func(input_tensor.data(), input_offset, input_stride, cos_cache.data(), cos_cache_offset, cos_cache_stride,
                  sin_cache.data(), sin_cache_offset, sin_cache_stride, output_tensor.data(), output_offset,
                  output_stride, batch_size, sequence_length, num_heads, head_dim, rotary_embedding_dim);
    }
    double volume = batch_size * sequence_length * num_heads * head_dim * sizeof(data_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void rotary_embedding_hd_cases(benchmark::internal::Benchmark * b) {
    b->ArgNames(rotary_embedding_hd_arg_names);
    b->Args({ 1, 128, 8, 64 });
    b->Args({ 1, 128, 16, 64 });
    b->Args({ 1, 256, 8, 64 });
    b->Args({ 1, 512, 8, 64 });
    b->Args({ 1, 1024, 8, 64 });
    b->Args({ 1, 2048, 8, 64 });
    b->Args({ 2, 128, 8, 64 });
    b->Args({ 4, 128, 8, 64 });
    b->Args({ 1, 128, 8, 128 });
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_rotary_embedding_hd, ScalarBackend, float, float, false)
    ->Apply(rotary_embedding_hd_cases)
    ->UseRealTime();
BENCHMARK_TEMPLATE(bench_rotary_embedding_hd, ScalarBackend, _spe_fp16_, _spe_fp16_, false)
    ->Apply(rotary_embedding_hd_cases)
    ->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR
