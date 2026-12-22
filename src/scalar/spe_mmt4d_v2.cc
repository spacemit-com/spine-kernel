// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include <algorithm>
#include <cmath>

namespace mlir::speir::spekernel::scalar {

template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
auto spe_mmt4d_v2(lhs_type lhs,
                  STATIC_RANGE_ARGS(lhs_stride, 2),
                  rhs_type rhs,
                  STATIC_RANGE_ARGS(rhs_stride, 2),
                  out_type out,
                  STATIC_RANGE_ARGS(out_stride, 2),
                  int64_t                  m,
                  int64_t                  n,
                  int64_t                  k,
                  [[maybe_unused]] int64_t epilogue_m_offset,
                  int64_t                  epilogue_n_offset,
                  void *                   epilogue) ->
    typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::floating::direct::type {
    using T                      = typename out_type::raw_elem_t;
    constexpr bool    transposed = is_col_major_tile<rhs_type>;
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    constexpr bool    blocked = !is_dense_tile<out_type>;
    if (m <= 0 || n <= 0) {
        return;
    }

    const auto *   params    = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    constexpr bool half_bias = has_epilogue_flag<epilogue_type, spe_epilogue_type::HP_ADD_BIAS>();
    constexpr bool add_bias  = half_bias || has_epilogue_flag<epilogue_type, spe_epilogue_type::ADD_BIAS>();
    constexpr bool inplace   = has_epilogue_flag<epilogue_type, spe_epilogue_type::InplaceADD>();
    constexpr bool prelu     = has_epilogue_flag<epilogue_type, spe_epilogue_type::PReLU>();
    constexpr bool leaky     = has_epilogue_flag<epilogue_type, spe_epilogue_type::LeakyRelu>();
    constexpr bool clip      = has_epilogue_flag<epilogue_type, spe_epilogue_type::MinMaxClip>();
    constexpr bool mul       = has_epilogue_flag<epilogue_type, spe_epilogue_type::MulScalar>();
    // Transposed RHS computes the multiply-add in double before rounding to float.
    using Multiplier         = std::conditional_t<transposed, double, float>;
#if defined(FP_FAST_FMAF) || (defined(__riscv_flen) && __riscv_flen >= 32)
    constexpr bool use_fma = std::is_same_v<T, float> && !transposed;
#else
    constexpr bool use_fma = false;
#endif
    const int64_t kc = (k + kb - 1) / kb;
    for (int64_t mi = 0; mi < m; mi += mb) {
        const auto * a      = byte_offset(lhs.data(), mi / mb * lhs_stride[0]);
        auto *       output = byte_offset(out.data(), mi / mb * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const auto *  b  = byte_offset(rhs.data(), ni / nb * rhs_stride[0]);
            const int64_t mr = std::min(m - mi, mb), nr = std::min(n - ni, nb);
            const void *  bias = nullptr;
            if (add_bias && params && params->parameters.AddBias.bias) {
                const auto & p = params->parameters.AddBias;
                bias           = byte_offset(p.bias, (epilogue_n_offset / nb + ni / nb) * p.bias_stride_0);
            }
            for (int64_t i = 0; i < mr; ++i) {
                T * row = blocked ? byte_offset(output, ni / nb * out_stride[1]) + i * nb :
                                    byte_offset(output, i * out_stride[1]) + ni;
                for (int64_t j = 0; j < nr; ++j) {
                    float value = 0.f;
                    // K tiles may have independent byte pitches; each final tile is zero-padded.
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const T * x = byte_offset(a, ki * lhs_stride[1]) + i * kb;
                        const T * y = byte_offset(b, ki * rhs_stride[1]);
                        for (int64_t t = 0; t < kb; ++t) {
                            const float      lhs_value = x[t];
                            const Multiplier rhs_value = y[transposed ? t * nb + j : j * kb + t];
                            if constexpr (use_fma) {
                                value = std::fma(lhs_value, static_cast<float>(rhs_value), value);
                            } else {
                                value += lhs_value * rhs_value;
                            }
                        }
                    }
                    if (bias) {
                        value += half_bias ? static_cast<float>(static_cast<const _spe_fp16_ *>(bias)[j]) :
                                             static_cast<const float *>(bias)[j];
                    }
                    if (inplace) {
                        value += static_cast<float>(row[j]);
                    }
                    if (prelu && !(value > 0.f)) {
                        value *= params ? params->parameters.PReLU.alpha : 0.f;
                    }
                    if (leaky && !(value > 0.f)) {
                        value *= params ? params->parameters.LeakyRelu.alpha : 0.f;
                    }
                    if (clip) {
                        const float lo = params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
                        const float hi = params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
                        value          = std::min(std::max(value, lo), hi);
                    }
                    if (mul) {
                        value *= params ? params->parameters.MulScalar.mul_scalar : 1.f;
                    }
                    row[j] = static_cast<T>(value);
                }
            }
        }
    }
}

spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t /*march*/, std::type_index operands, size_t epilogue) {
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<8, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<8, 16>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<4, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<4, 16>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<4, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<8, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<8, 16>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<4, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<4, 16>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<4, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS>> },
    };
    // clang-format on
    for (const auto & [types, epi, func] : func_table) {
        if (types == operands && epi == epilogue) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
