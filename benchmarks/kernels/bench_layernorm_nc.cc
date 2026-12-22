// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> layernorm_arg_names    = { "pixels" };
static const std::vector<std::string> layernorm_nc_arg_names = { "pixels", "channels" };

template <typename Backend, typename datatype, bool simplified> void bench_skip_layernorm(benchmark::State & state) {
    bool    bstore_in = true, bmean = true, binv_mean_square = true, bbias = true, bbeta = true;
    int64_t size;
    size                    = state.range(0);
    int64_t in_offset       = 0;
    int64_t skip_in_offset  = 0;
    int64_t gamma_offset    = 0;
    int64_t beta_offset     = 0;
    int64_t bias_offset     = 0;
    int64_t out_offset      = 0;
    int64_t skip_out_offset = 0;

    float                 epsilon = 1e-6;
    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> skip_in_tensor_values(size);
    std::vector<datatype> gamma_tensor_values(size);
    std::vector<datatype> beta_tensor_values(size);
    std::vector<datatype> bias_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);

    std::vector<datatype> skip_out_tensor_values(size);

    std::vector<float> mean_out_tensor_values(1);
    std::vector<float> ref_mean_out_tensor_values(1);
    std::vector<float> mean_square_out_tensor_values(1);
    std::vector<float> ref_mean_square_out_tensor_values(1);

    datatype * skip_out_ptr = nullptr;
    if (bstore_in) {
        skip_out_ptr = skip_out_tensor_values.data();
    }
    datatype * bias_ptr = nullptr;
    if (bbias) {
        bias_ptr = bias_tensor_values.data();
    }
    datatype * beta_ptr = nullptr;
    if (bbeta) {
        beta_ptr = beta_tensor_values.data();
    }
    float * mean_ptr = nullptr;
    if (bmean) {
        mean_ptr = mean_out_tensor_values.data();
    }
    float * inv_mean_square_ptr = nullptr;
    if (binv_mean_square) {
        inv_mean_square_ptr = mean_square_out_tensor_values.data();
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_skip_layernorm_function(core_info.arch_info.value,
                                                                             typeid(datatype), simplified);

    self_func(in_tensor_values.data(), in_offset, skip_in_tensor_values.data(), skip_in_offset,
              gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset, bias_ptr, bias_offset,
              out_tensor_values.data(), out_offset, skip_out_ptr, skip_out_offset, size, epsilon, mean_ptr,
              inv_mean_square_ptr);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, skip_in_tensor_values.data(), skip_in_offset,
                  gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset, bias_ptr, bias_offset,
                  out_tensor_values.data(), out_offset, skip_out_ptr, skip_out_offset, size, epsilon, mean_ptr,
                  inv_mean_square_ptr);
    }
    double volume = size * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename datatype, bool simplified> void bench_layernorm(benchmark::State & state) {
    bool    bstore_in = true, bmean = true, binv_mean_square = true, bbias = true, bbeta = true;
    int64_t size;
    size = state.range(0);

    int64_t in_offset       = 0;
    int64_t skip_in_offset  = 0;
    int64_t gamma_offset    = 0;
    int64_t beta_offset     = 0;
    int64_t bias_offset     = 0;
    int64_t out_offset      = 0;
    int64_t skip_out_offset = 0;

    float                 epsilon = 1e-6;
    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> gamma_tensor_values(size);
    std::vector<datatype> beta_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);

    std::vector<float> mean_out_tensor_values(1);
    std::vector<float> mean_square_out_tensor_values(1);

    datatype * beta_ptr = nullptr;
    if (bbeta) {
        beta_ptr = beta_tensor_values.data();
    }
    float * mean_ptr = nullptr;
    if (bmean) {
        mean_ptr = mean_out_tensor_values.data();
    }
    float * inv_mean_square_ptr = nullptr;
    if (binv_mean_square) {
        inv_mean_square_ptr = mean_square_out_tensor_values.data();
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func =
        mlir::speir::spekernel::get_spe_layernorm_function(core_info.arch_info.value, typeid(datatype), simplified);

    self_func(in_tensor_values.data(), in_offset, gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset,
              out_tensor_values.data(), out_offset, size, epsilon, mean_ptr, inv_mean_square_ptr);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset,
                  out_tensor_values.data(), out_offset, size, epsilon, mean_ptr, inv_mean_square_ptr);
    }
    double volume = size * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename datatype, bool simplified> void bench_layernorm_nc(benchmark::State & state) {
    bool    bmean = true, binv_norm = true, bbeta = true;
    int64_t n = state.range(0);
    int64_t c = state.range(1);

    int64_t in_offset    = 0;
    int64_t gamma_offset = 0;
    int64_t beta_offset  = 0;
    int64_t out_offset   = 0;
    int64_t size         = n * c;

    float epsilon = 1e-6;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> gamma_tensor_values(c);
    std::vector<datatype> beta_tensor_values(c);
    std::vector<datatype> out_tensor_values(size);

    for (int64_t i = 0; i < size; ++i) {
        in_tensor_values[i] = static_cast<datatype>(static_cast<float>((i % 31) - 15) * 0.125f);
    }
    for (int64_t i = 0; i < c; ++i) {
        gamma_tensor_values[i] = static_cast<datatype>(1.0f + static_cast<float>(i % 7) * 0.01f);
        beta_tensor_values[i]  = static_cast<datatype>(static_cast<float>((i % 5) - 2) * 0.01f);
    }

    std::vector<float> mean_out_tensor_values(n);
    std::vector<float> inv_norm_tensor_values(n);

    datatype * beta_ptr = nullptr;
    if (bbeta) {
        beta_ptr = beta_tensor_values.data();
    }
    float * mean_ptr = nullptr;
    if (bmean) {
        mean_ptr = mean_out_tensor_values.data();
    }
    float * inv_norm_ptr = nullptr;
    if (binv_norm) {
        inv_norm_ptr = inv_norm_tensor_values.data();
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func =
        mlir::speir::spekernel::get_spe_layernorm_nc_function(core_info.arch_info.value, typeid(datatype), simplified);

    self_func(in_tensor_values.data(), in_offset, gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset,
              out_tensor_values.data(), out_offset, n, c, epsilon, mean_ptr, inv_norm_ptr);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset,
                  out_tensor_values.data(), out_offset, n, c, epsilon, mean_ptr, inv_norm_ptr);
    }
    double volume = size * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

template <typename Backend, typename datatype, bool simplified> void bench_skip_layernorm_nc(benchmark::State & state) {
    bool    bstore_in = true, bmean = true, binv_norm = true, bbias = true, bbeta = true;
    int64_t n = state.range(0);
    int64_t c = state.range(1);

    int64_t in_offset       = 0;
    int64_t skip_in_offset  = 0;
    int64_t gamma_offset    = 0;
    int64_t beta_offset     = 0;
    int64_t bias_offset     = 0;
    int64_t out_offset      = 0;
    int64_t skip_out_offset = 0;
    int64_t size            = n * c;

    float epsilon = 1e-6;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> skip_in_tensor_values(size);
    std::vector<datatype> gamma_tensor_values(c);
    std::vector<datatype> beta_tensor_values(c);
    std::vector<datatype> bias_tensor_values(c);
    std::vector<datatype> out_tensor_values(size);
    std::vector<datatype> skip_out_tensor_values(size);

    for (int64_t i = 0; i < size; ++i) {
        in_tensor_values[i]      = static_cast<datatype>(static_cast<float>((i % 31) - 15) * 0.125f);
        skip_in_tensor_values[i] = static_cast<datatype>(static_cast<float>((i % 17) - 8) * 0.0625f);
    }
    for (int64_t i = 0; i < c; ++i) {
        gamma_tensor_values[i] = static_cast<datatype>(1.0f + static_cast<float>(i % 7) * 0.01f);
        beta_tensor_values[i]  = static_cast<datatype>(static_cast<float>((i % 5) - 2) * 0.01f);
        bias_tensor_values[i]  = static_cast<datatype>(static_cast<float>((i % 3) - 1) * 0.02f);
    }

    std::vector<float> mean_out_tensor_values(n);
    std::vector<float> inv_norm_tensor_values(n);

    datatype * skip_out_ptr = nullptr;
    if (bstore_in) {
        skip_out_ptr = skip_out_tensor_values.data();
    }
    datatype * bias_ptr = nullptr;
    if (bbias) {
        bias_ptr = bias_tensor_values.data();
    }
    datatype * beta_ptr = nullptr;
    if (bbeta) {
        beta_ptr = beta_tensor_values.data();
    }
    float * mean_ptr = nullptr;
    if (bmean) {
        mean_ptr = mean_out_tensor_values.data();
    }
    float * inv_norm_ptr = nullptr;
    if (binv_norm) {
        inv_norm_ptr = inv_norm_tensor_values.data();
    }

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_skip_layernorm_nc_function(core_info.arch_info.value,
                                                                                typeid(datatype), simplified);

    self_func(in_tensor_values.data(), in_offset, skip_in_tensor_values.data(), skip_in_offset,
              gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset, bias_ptr, bias_offset,
              out_tensor_values.data(), out_offset, skip_out_ptr, skip_out_offset, n, c, epsilon, mean_ptr,
              inv_norm_ptr);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, skip_in_tensor_values.data(), skip_in_offset,
                  gamma_tensor_values.data(), gamma_offset, beta_ptr, beta_offset, bias_ptr, bias_offset,
                  out_tensor_values.data(), out_offset, skip_out_ptr, skip_out_offset, n, c, epsilon, mean_ptr,
                  inv_norm_ptr);
    }
    double volume = size * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void layernorm_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_REDUCE_PIXELS_RANGE = {
        16,   17,   32,   33,   64,   128,  256,  512,
        768,  1024, 129,  192,  384,  513,  2048,
    };
    b->ArgNames(layernorm_arg_names);
    for (size_t kk = 0; kk < TEST_DATA_REDUCE_PIXELS_RANGE.size(); kk++) {
        b->Args({ TEST_DATA_REDUCE_PIXELS_RANGE[kk] });
    }
}

static void layernorm_nc_cases(benchmark::internal::Benchmark * b) {
    const std::vector<std::pair<int64_t, int64_t>> test_cases = {
        // n=1: equivalent to 1D layernorm for direct comparison.
        {1,    1   },
        { 1,   16  },
        { 1,   17  },
        { 1,   32  },
        { 1,   33  },
        { 1,   64  },
        { 1,   128 },
        { 1,   129 },
        { 1,   192 },
        { 1,   256 },
        { 1,   384 },
        { 1,   512 },
        { 1,   768 },
        { 1,   1024},

        // Fixed c=64, vary n: measure batching efficiency with 2-row optimization.
        {2,    64  },
        { 4,   64  },
        { 8,   64  },
        { 16,  64  },
        { 32,  64  },
        { 64,  64  },
        { 128, 64  },
        { 256, 64  },
        { 512, 64  },
        { 1024,64  },

        // Fixed c=128, vary n.
        {2,    128 },
        { 4,   128 },
        { 8,   128 },
        { 16,  128 },
        { 32,  128 },
        { 64,  128 },
        { 128, 128 },
        { 256, 128 },

        // Fixed c=256, vary n.
        {2,    256 },
        { 4,   256 },
        { 8,   256 },
        { 16,  256 },
        { 32,  256 },
        { 64,  256 },
        { 128, 256 },

        // Fixed c=768, vary n (typical LLM hidden size).
        {2,    768 },
        { 4,   768 },
        { 8,   768 },
        { 16,  768 },
        { 32,  768 },
        { 64,  768 },
        { 128, 768 },

        // Fixed c=1024, vary n.
        {2,    1024},
        { 4,   1024},
        { 8,   1024},
        { 16,  1024},
        { 32,  1024},
        { 64,  1024},
        { 128, 1024},
        { 256, 1024},

        // Fixed total element count, different (n, c) splits.
        { 16,  64  },   // 1024
        { 4,   256 },   // 1024
        { 2,   512 },   // 1024
        { 64,  64  },   // 4096
        { 16,  256 },   // 4096
        { 4,   1024},   // 4096
        { 256, 64  },   // 16384
        { 64,  256 },   // 16384
        { 16,  1024},   // 16384
        { 1024,64  },   // 65536
        { 256, 256 },   // 65536
        { 64,  1024},   // 65536

        // Original representative cases.
        { 16,  129 },
        { 64,  256 },
        { 128, 768 },
        { 256, 1024},
        { 1024,256 },
    };

    b->ArgNames(layernorm_nc_arg_names);
    for (const auto & [pixels, channels] : test_cases) {
        b->Args({ pixels, channels });
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_layernorm, ScalarBackend, float, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm, ScalarBackend, float, false)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm, ScalarBackend, _spe_fp16_, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm, ScalarBackend, _spe_fp16_, false)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, ScalarBackend, float, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, ScalarBackend, float, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, ScalarBackend, _spe_fp16_, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, ScalarBackend, _spe_fp16_, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, ScalarBackend, float, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, ScalarBackend, float, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, ScalarBackend, _spe_fp16_, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, ScalarBackend, _spe_fp16_, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, ScalarBackend, float, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, ScalarBackend, float, false)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, ScalarBackend, _spe_fp16_, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, ScalarBackend, _spe_fp16_, false)->Apply(layernorm_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_layernorm, RvvBackend, float, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm, RvvBackend, float, false)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm, RvvBackend, _spe_fp16_, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm, RvvBackend, _spe_fp16_, false)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, RvvBackend, float, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, RvvBackend, float, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, RvvBackend, _spe_fp16_, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_nc, RvvBackend, _spe_fp16_, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, RvvBackend, float, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, RvvBackend, float, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, RvvBackend, _spe_fp16_, true)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm_nc, RvvBackend, _spe_fp16_, false)->Apply(layernorm_nc_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, RvvBackend, float, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, RvvBackend, float, false)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, RvvBackend, _spe_fp16_, true)->Apply(layernorm_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_skip_layernorm, RvvBackend, _spe_fp16_, false)->Apply(layernorm_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
