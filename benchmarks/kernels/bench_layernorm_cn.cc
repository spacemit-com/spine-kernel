// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> layernorm_cn_arg_names = { "pixels", "channels" };

template <typename Backend, typename datatype>
void bench_layernorm_cn(benchmark::State & state) {
    int64_t n = state.range(0);
    int64_t c = state.range(1);

    int64_t in_offset = 0, out_offset = 0, gamma_offset = 0, beta_offset = 0;
    int64_t size    = n * c;
    float   epsilon = 1e-5f;

    std::vector<datatype> in_tensor_values(size);
    std::vector<datatype> out_tensor_values(size);
    std::vector<datatype> gamma_tensor_values(c, (datatype) 1);
    std::vector<datatype> beta_tensor_values(c, (datatype) 0);

    int64_t in_stride  = sizeof(datatype) * n;
    int64_t out_stride = sizeof(datatype) * n;

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_layernorm_cn_function(core_info.arch_info.value, typeid(datatype));
    self_func(in_tensor_values.data(), in_offset, in_stride, gamma_tensor_values.data(), gamma_offset,
              beta_tensor_values.data(), beta_offset, out_tensor_values.data(), out_offset, out_stride, n, c, epsilon);
    for (auto _ : state) {
        self_func(in_tensor_values.data(), in_offset, in_stride, gamma_tensor_values.data(), gamma_offset,
                  beta_tensor_values.data(), beta_offset, out_tensor_values.data(), out_offset, out_stride, n, c,
                  epsilon);
    }
    double volume = n * c * sizeof(datatype);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void layernorm_cn_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_PIXELS_RANGE   = { 16, 17, 33, 56 };
    const std::vector<int64_t> TEST_DATA_CHANNELS_RANGE = { 16, 17, 32, 33, 64, 1024, 2048 };
    b->ArgNames(layernorm_cn_arg_names);
    for (size_t kk = 0; kk < TEST_DATA_PIXELS_RANGE.size(); kk++) {
        for (size_t ii = 0; ii < TEST_DATA_CHANNELS_RANGE.size(); ii++) {
            b->Args({ TEST_DATA_PIXELS_RANGE[kk], TEST_DATA_CHANNELS_RANGE[ii] });
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_layernorm_cn, ScalarBackend, float)->Apply(layernorm_cn_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_cn, ScalarBackend, _spe_fp16_)->Apply(layernorm_cn_cases)->UseRealTime();
#endif  // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_layernorm_cn, RvvBackend, float)->Apply(layernorm_cn_cases)->UseRealTime();
BENCHMARK_TEMPLATE(bench_layernorm_cn, RvvBackend, _spe_fp16_)->Apply(layernorm_cn_cases)->UseRealTime();
#endif  // BENCH_REGISTER_RVV
