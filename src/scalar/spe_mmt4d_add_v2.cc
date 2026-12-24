// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

#include <algorithm>
#include <cmath>

namespace mlir::speir::spekernel::scalar {

template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
auto spe_mmt4d_add_v2(lhs_type lhs,
                      STATIC_RANGE_ARGS(lhs_stride, 2),
                      rhs_type rhs,
                      STATIC_RANGE_ARGS(rhs_stride, 2),
                      spe_mmt4d_input_t<out_type> out_rhs,
                      STATIC_RANGE_ARGS(out_rhs_stride, 2),
                      out_type out,
                      STATIC_RANGE_ARGS(out_stride, 2),
                      int64_t                  m,
                      int64_t                  n,
                      int64_t                  k,
                      [[maybe_unused]] int64_t epilogue_m_offset,
                      int64_t                  epilogue_n_offset,
                      void *                   epilogue) ->
    typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::floating::direct::type {
    using T                      = typename out_type::raw_elem_t;
    constexpr bool    transposed = is_col_major_tile<rhs_type>;
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(kb == rhs_type::logical_tile_c, "MMT4D input K tiles must agree");
    static_assert(is_dense_tile<out_type>, "MMT4D add uses dense output");
    if (m <= 0 || n <= 0) {
        return;
    }

    const auto *   params    = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    constexpr bool half_bias = has_epilogue_flag<epilogue_type, spe_epilogue_type::HP_ADD_BIAS>();
    constexpr bool add_bias  = half_bias || has_epilogue_flag<epilogue_type, spe_epilogue_type::ADD_BIAS>();
    constexpr bool clip      = has_epilogue_flag<epilogue_type, spe_epilogue_type::MinMaxClip>();
    using Multiplier         = std::conditional_t<transposed, double, float>;
#if defined(FP_FAST_FMAF) || (defined(__riscv_flen) && __riscv_flen >= 32)
    constexpr bool use_fma = std::is_same_v<T, float> && !transposed;
#else
    constexpr bool use_fma = false;
#endif
    const int64_t kc = (k + kb - 1) / kb;
    for (int64_t mi = 0; mi < m; mi += mb) {
        const auto * a        = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
        const auto * residual = byte_offset(out_rhs.data(), (mi / mb) * out_rhs_stride[0]);
        auto *       output   = byte_offset(out.data(), (mi / mb) * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const auto *  b  = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
            const int64_t mr = std::min(m - mi, mb), nr = std::min(n - ni, nb);
            const void *  bias = nullptr;
            if (add_bias && params && params->parameters.AddBias.bias) {
                const auto & p = params->parameters.AddBias;
                bias           = byte_offset(p.bias, (epilogue_n_offset / nb + ni / nb) * p.bias_stride_0);
            }
            for (int64_t i = 0; i < mr; ++i) {
                const T * res_row = byte_offset(residual, i * out_rhs_stride[1]) + ni;
                T *       out_row = byte_offset(output, i * out_stride[1]) + ni;
                for (int64_t j = 0; j < nr; ++j) {
                    float value = 0.f;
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
                    if constexpr (std::is_same_v<T, _spe_fp16_>) {
                        _spe_fp16_ clipped;
                        if constexpr (half_bias) {
                            clipped = static_cast<_spe_fp16_>(value);
                            if (bias) {
                                const _spe_fp16_ b_val = static_cast<const _spe_fp16_ *>(bias)[j];
#if defined(__riscv) && defined(__riscv_zfh)
                                clipped = clipped + b_val;
#else
                                clipped =
                                    static_cast<_spe_fp16_>(static_cast<float>(clipped) + static_cast<float>(b_val));
#endif
                            }
                        } else {
                            if (bias) {
                                value += static_cast<const float *>(bias)[j];
                            }
                            clipped = static_cast<_spe_fp16_>(value);
                        }
                        if (clip) {
                            const _spe_fp16_ lo = static_cast<_spe_fp16_>(
                                params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>());
                            const _spe_fp16_ hi = static_cast<_spe_fp16_>(
                                params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>());
                            const float f_val = static_cast<float>(clipped);
                            const float f_lo  = static_cast<float>(lo);
                            const float f_hi  = static_cast<float>(hi);
                            clipped           = static_cast<_spe_fp16_>(std::min(std::max(f_val, f_lo), f_hi));
                        }
#if defined(__riscv) && defined(__riscv_zfh)
                        out_row[j] = clipped + res_row[j];
#else
                        out_row[j] =
                            static_cast<_spe_fp16_>(static_cast<float>(clipped) + static_cast<float>(res_row[j]));
#endif
                    } else {
                        if (bias) {
                            value += static_cast<const float *>(bias)[j];
                        }
                        if (clip) {
                            const float lo =
                                params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
                            const float hi =
                                params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
                            value = std::min(std::max(value, lo), hi);
                        }
                        out_row[j] = value + res_row[j];
                    }
                }
            }
        }
    }
}

spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(uint64_t /*march*/,
                                                         std::type_index operands,
                                                         size_t          epilogue) {
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_add_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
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
