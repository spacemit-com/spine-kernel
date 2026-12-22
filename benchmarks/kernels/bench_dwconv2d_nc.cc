// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "bench_backend_traits.h"
#include "bench_util.h"

static const std::vector<std::string> bench_dwconv2d_nc_arg_names = { "ho", "wo", "cin", "cout" };

template <typename Backend, typename lhs_type, typename rhs_type, typename out_type, size_t kh, size_t kw,
          size_t stride_h, size_t stride_w, size_t epilogue_type>
void bench_dwconv2d_nc(benchmark::State & state) {
    int64_t ho, wo, cin, cout;
    ho            = state.range(0);
    wo            = state.range(1);
    cin           = state.range(2);
    cout          = state.range(3);
    int64_t group = cin;

    int64_t hi       = ho * stride_h + kh - 1;
    int64_t wi       = wo * stride_w + kw - 1;
    int64_t lhs_size = hi * wi * cin;
    int64_t rhs_size = kh * kw * cout;
    int64_t out_size = ho * wo * cout;

    int64_t                lhs_offset    = 0;
    std::array<int64_t, 2> lhs_stride    = { wi * cin * sizeof(lhs_type), cin * sizeof(lhs_type) };
    int64_t                rhs_offset    = 0;
    std::array<int64_t, 2> rhs_stride    = { kw * cout * sizeof(lhs_type), cout * sizeof(lhs_type) };
    int64_t                out_offset    = 0;
    std::array<int64_t, 2> out_stride    = { wo * cout * sizeof(lhs_type), cout * sizeof(lhs_type) };
    int64_t                channel_start = 0;

    std::vector<lhs_type> lhs_tensor_values(lhs_size, lhs_type(1.0));
    std::vector<rhs_type> rhs_tensor_values(rhs_size, rhs_type(1.0));
    std::vector<out_type> out_tensor_values(out_size, out_type(0.0));
    std::vector<out_type> ref_tensor_values(out_size, out_type(0.0));

    std::vector<int32_t> colsum_tensor_values(cout, 0);
    std::vector<float>   scale_tensor_values(cout, 0);
    std::vector<float>   bias_tensor_values(cout, 0);

    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue;
    std::vector<float>                                   buffer(cout, 0);
    epilogue.tls_scratch_buffer        = buffer.data();
    epilogue.tls_scratch_buffer_size   = cout * sizeof(float);
    epilogue.parameters.MMT4D.cols_sum = nullptr;
    epilogue.parameters.AddBias.bias   = nullptr;
    if constexpr (((0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS)) & epilogue_type) {
        epilogue.parameters.AddBias.bias = bias_tensor_values.data();
    }

    epilogue.parameters.MMT4D.cols_sum = colsum_tensor_values.data();
    epilogue.parameters.AddBias.bias   = bias_tensor_values.data();

    epilogue.parameters.ReQuantAndDeQuant.zero_point = 0;
    epilogue.parameters.ReQuantAndDeQuant.scale      = scale_tensor_values.data();

    auto core_info = Backend::GetCoreInfo();
    auto self_func = mlir::speir::spekernel::get_spe_dwconv2d_nc_function(
        core_info.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), kh, kw, stride_h, stride_w,
        epilogue_type);
    self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
              out_tensor_values.data(), out_offset, out_stride, hi, wi, cin, cout, group, channel_start, &epilogue);
    for (auto _ : state) {
        self_func(lhs_tensor_values.data(), lhs_offset, lhs_stride, rhs_tensor_values.data(), rhs_offset, rhs_stride,
                  out_tensor_values.data(), out_offset, out_stride, hi, wi, cin, cout, group, channel_start, &epilogue);
    }
    double volume = lhs_size * sizeof(lhs_type);
    state.counters["GBS"] =
        benchmark::Counter(uint64_t(state.iterations()) * volume / (1024 * 1024 * 1024), benchmark::Counter::kIsRate);
}

static void bench_dwconv2d_nc_cases(benchmark::internal::Benchmark * b) {
    const std::vector<int64_t> TEST_DATA_DWCONV_N_RANGE = { 16, 17, 21, 32, 33, 53, 64, 128 };
    const std::vector<int64_t> TEST_DATA_DWCONV_C_RANGE = { 8, 9, 16, 17, 32, 33, 128, 256 };
    const std::vector<int64_t> TEST_DATA_DWCONV_R_RANGE = { 2, 4, 8 };
    for (auto H : TEST_DATA_DWCONV_N_RANGE) {
        for (auto W : TEST_DATA_DWCONV_N_RANGE) {
            for (auto C : TEST_DATA_DWCONV_C_RANGE) {
                for (auto R : TEST_DATA_DWCONV_R_RANGE) {
                    b->Args({ H, W, C, C * R });
                }
            }
        }
    }
}

#if defined(BENCH_REGISTER_SCALAR)
BENCHMARK_TEMPLATE(bench_dwconv2d_nc, ScalarBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1, EPILOGUE_TYPE_NONE)
    ->Apply(bench_dwconv2d_nc_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_SCALAR

#if defined(BENCH_REGISTER_RVV)
BENCHMARK_TEMPLATE(bench_dwconv2d_nc, RvvBackend, _spe_fp16_, _spe_fp16_, _spe_fp16_, 3, 3, 1, 1, EPILOGUE_TYPE_NONE)
    ->Apply(bench_dwconv2d_nc_cases)
    ->UseRealTime();
#endif // BENCH_REGISTER_RVV
