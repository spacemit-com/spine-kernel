// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_dequant_v2.h"

#include <algorithm>
#include <cmath>

namespace mlir::speir::spekernel::scalar {

template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
auto spe_mmt4d_add_quantize_v2(lhs_type lhs,
                               STATIC_RANGE_ARGS(lhs_stride, 2),
                               rhs_type rhs,
                               STATIC_RANGE_ARGS(rhs_stride, 2),
                               spe_mmt4d_input_t<out_type> out_rhs,
                               STATIC_RANGE_ARGS(out_rhs_stride, 2),
                               out_type out,
                               STATIC_RANGE_ARGS(out_stride, 2),
                               int64_t m,
                               int64_t n,
                               int64_t k,
                               int64_t epilogue_m_offset,
                               int64_t epilogue_n_offset,
                               void *  epilogue) ->
    typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::quantized::direct::type {
    using out_element    = typename out_type::raw_elem_t;
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(kb == rhs_type::logical_tile_c, "MMT4D input K tiles must agree");
    static_assert(is_dense_tile<out_type>, "quantized MMT4D add uses dense output");
    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                  epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT) {
        detail::dequant_add<scalar::spe_mmt4d_quantize_v2<lhs_type, rhs_type, out_type, epilogue_type>>(
            lhs, lhs_stride, rhs, rhs_stride, out_rhs, out_rhs_stride, out, out_stride, m, n, k, epilogue_m_offset,
            epilogue_n_offset, epilogue);
    } else {
        static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                          epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                      "unsupported quantized MMT4D add epilogue");
        if (m <= 0 || n <= 0) {
            return;
        }

        const auto &  p        = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
        const int64_t kc       = (k + kb - 1) / kb;
        const auto    lo_limit = numeric_limits_min<out_element>();
        const auto    hi_limit = numeric_limits_max<out_element>();

        for (int64_t ni = 0; ni < n; ni += nb) {
            const int64_t nr  = std::min(n - ni, nb);
            const auto *  b   = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
            const auto *  src = out_rhs.data() + ni;
            auto *        dst = out.data() + ni;
            const int64_t nc  = (epilogue_n_offset + ni) / nb;

            if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
                const auto * cols = byte_offset(p.MMT4D.cols_sum, nc * p.MMT4D.cols_sum_stride_0);
                const auto * bias =
                    p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
                const auto * scale = byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
                for (int64_t mi = 0; mi < m; mi += mb) {
                    const auto *  a    = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
                    const auto *  r    = byte_offset(src, (mi / mb) * out_rhs_stride[0]);
                    auto *        c    = byte_offset(dst, (mi / mb) * out_stride[0]);
                    const auto *  rows = p.MMT4D.rows_sum ?
                                             byte_offset(p.MMT4D.rows_sum, (epilogue_m_offset / mb + mi / mb) *
                                                                               p.MMT4D.rows_sum_stride_0) :
                                             nullptr;
                    const int64_t mr   = std::min(m - mi, mb);
                    for (int64_t i = 0; i < mr; ++i) {
                        const auto * residual = byte_offset(r, i * out_rhs_stride[1]);
                        auto *       output   = byte_offset(c, i * out_stride[1]);
                        for (int64_t j = 0; j < nr; ++j) {
                            int64_t dot = 0;
                            for (int64_t ki = 0; ki < kc; ++ki) {
                                const auto * x = byte_offset(a, ki * lhs_stride[1]) + i * kb;
                                const auto * y = byte_offset(b, ki * rhs_stride[1]) + j * kb;
                                for (int64_t t = 0; t < kb; ++t) {
                                    dot += static_cast<int32_t>(x[t]) * static_cast<int32_t>(y[t]);
                                }
                            }
                            const int64_t corrected = dot + cols[j] + (rows ? rows[i] : 0);
                            float         value     = static_cast<float>(corrected) * scale[j] + (bias ? bias[j] : 0.f);
                            value = std::clamp(value, p.MinMaxClip.f_min_value, p.MinMaxClip.f_max_value);
                            value += (static_cast<float>(residual[j]) - p.InplaceAddOrMul.rhs_zero_point) *
                                     p.InplaceAddOrMul.rhs_scale;
                            const double q =
                                std::nearbyintf(value * p.InplaceAddOrMul.out_scale + p.InplaceAddOrMul.out_zero_point);
                            output[j] = static_cast<out_element>(
                                std::clamp(q, static_cast<double>(lo_limit), static_cast<double>(hi_limit)));
                        }
                    }
                }
            } else {
                const auto *  scale = byte_offset(reinterpret_cast<const _spe_fp16_ *>(p.ReQuantAndDeQuant.scale),
                                                  nc * p.ReQuantAndDeQuant.scale_stride_0);
                const auto *  bias  = p.AddBias.bias ? byte_offset(reinterpret_cast<const _spe_fp16_ *>(p.AddBias.bias),
                                                                   nc * p.AddBias.bias_stride_0) :
                                                       nullptr;
                const float   min_f = p.MinMaxClip.f_min_value;
                const float   max_f = p.MinMaxClip.f_max_value;
                const int32_t rhs_zero_point = p.InplaceAddOrMul.rhs_zero_point;
                const float   rhs_scale      = p.InplaceAddOrMul.rhs_scale;
                const int32_t out_zero_point = p.InplaceAddOrMul.out_zero_point;
                const float   out_scale      = p.InplaceAddOrMul.out_scale;

                for (int64_t mi = 0; mi < m; mi += mb) {
                    const auto *  a  = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
                    const auto *  r  = byte_offset(src, (mi / mb) * out_rhs_stride[0]);
                    auto *        c  = byte_offset(dst, (mi / mb) * out_stride[0]);
                    const int64_t mr = std::min(m - mi, mb);
                    for (int64_t i = 0; i < mr; ++i) {
                        const auto * residual = byte_offset(r, i * out_rhs_stride[1]);
                        auto *       output   = byte_offset(c, i * out_stride[1]);
                        for (int64_t j = 0; j < nr; ++j) {
                            int32_t dot = 0;
                            for (int64_t ki = 0; ki < kc; ++ki) {
                                const auto * x = byte_offset(a, ki * lhs_stride[1]) + i * kb;
                                const auto * y = byte_offset(b, ki * rhs_stride[1]) + j * kb;
                                for (int64_t t = 0; t < kb; ++t) {
                                    dot += static_cast<int32_t>(x[t]) * static_cast<int32_t>(y[t]);
                                }
                            }
                            float out_val = static_cast<float>(dot) * static_cast<float>(scale[j]);
                            auto  bias_v  = bias ? bias[j] : _spe_fp16_(0.f);
#if defined(__riscv) && defined(__riscv_zfh)
                            _spe_fp16_ out_val_f16 = static_cast<_spe_fp16_>(out_val) + bias_v;
                            out_val_f16            = std::max(out_val_f16, static_cast<_spe_fp16_>(min_f));
                            out_val_f16            = std::min(out_val_f16, static_cast<_spe_fp16_>(max_f));
                            auto rhs_val           = static_cast<_spe_fp16_>(residual[j]);
                            rhs_val                = static_cast<_spe_fp16_>((rhs_val - rhs_zero_point) * rhs_scale);
                            out_val_f16            = out_val_f16 + rhs_val;
                            out_val_f16            = static_cast<_spe_fp16_>(out_val_f16 * out_scale + out_zero_point);
                            out_val_f16 = static_cast<_spe_fp16_>(std::nearbyintf(static_cast<float>(out_val_f16)));
                            out_val_f16 = std::max(out_val_f16, static_cast<_spe_fp16_>(lo_limit));
                            out_val_f16 = std::min(out_val_f16, static_cast<_spe_fp16_>(hi_limit));
                            output[j]   = static_cast<out_element>(out_val_f16);
#else
                            out_val     = out_val + static_cast<float>(bias_v);
                            out_val     = std::max(out_val, min_f);
                            out_val     = std::min(out_val, max_f);
                            float rhs_v = (static_cast<float>(residual[j]) - rhs_zero_point) * rhs_scale;
                            out_val     = out_val + rhs_v;
                            out_val     = out_val * out_scale + out_zero_point;
                            out_val     = std::nearbyintf(out_val);
                            out_val     = std::max(out_val, static_cast<float>(lo_limit));
                            out_val     = std::min(out_val, static_cast<float>(hi_limit));
                            output[j]   = static_cast<out_element>(out_val);
#endif
                        }
                    }
                }
            }
        }
    }
}

spe_mmt4d_add_quantize_function_def get_spe_mmt4d_add_quantize_function_v2(uint64_t /*march*/,
                                                                           std::type_index operands,
                                                                           size_t          epilogue) {
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_add_quantize_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              scalar::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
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
