// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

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
    constexpr bool hp = epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                        epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT;
    constexpr bool dequant = epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                             epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT;
    static_assert(dequant || epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                      epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                  "unsupported quantized MMT4D add epilogue");
    if (m <= 0 || n <= 0) {
        return;
    }

    using Param         = std::conditional_t<hp, _spe_fp16_, float>;
    const auto &  p     = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
    const int64_t kc    = (k + kb - 1) / kb;
    const float   min_f = p.MinMaxClip.f_min_value;
    const float   max_f = p.MinMaxClip.f_max_value;
    for (int64_t ni = 0; ni < n; ni += nb) {
        const int64_t nr    = std::min(n - ni, nb);
        const auto *  b     = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
        const auto    nc    = (epilogue_n_offset + ni) / nb;
        const auto *  cols  = hp ? nullptr : byte_offset(p.MMT4D.cols_sum, nc * p.MMT4D.cols_sum_stride_0);
        const auto *  scale = byte_offset(reinterpret_cast<const Param *>(p.ReQuantAndDeQuant.scale),
                                          nc * p.ReQuantAndDeQuant.scale_stride_0);
        const auto *  bias  = p.AddBias.bias ? byte_offset(reinterpret_cast<const Param *>(p.AddBias.bias),
                                                           nc * p.AddBias.bias_stride_0) :
                                               nullptr;
        for (int64_t mi = 0; mi < m; mi += mb) {
            const auto * a = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
            const auto * r = byte_offset(out_rhs.data() + ni, (mi / mb) * out_rhs_stride[0]);
            auto *       c = byte_offset(out.data() + ni, (mi / mb) * out_stride[0]);
            const auto * rows =
                !hp && p.MMT4D.rows_sum ?
                    byte_offset(p.MMT4D.rows_sum, (epilogue_m_offset + mi) / mb * p.MMT4D.rows_sum_stride_0) :
                    nullptr;
            const int64_t mr = std::min(m - mi, mb);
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
                    if constexpr (!hp) {
                        dot += cols[j] + static_cast<int64_t>(rows ? rows[i] : 0);
                    }
                    float       value      = static_cast<float>(dot) * static_cast<float>(scale[j]);
                    const float bias_value = bias ? static_cast<float>(bias[j]) : 0.f;
                    if constexpr (dequant) {
                        // Round the producer exactly as a standalone DEQUANT would.
                        // A float residual must never be narrowed to the HP parameter type.
                        const auto product = static_cast<Param>(value);
                        const auto sum     = static_cast<Param>(static_cast<float>(product) + bias_value);
                        const auto clipped =
                            std::clamp(static_cast<float>(sum), static_cast<float>(static_cast<Param>(min_f)),
                                       static_cast<float>(static_cast<Param>(max_f)));
                        const auto producer = static_cast<out_element>(clipped);
                        output[j] =
                            static_cast<out_element>(static_cast<float>(producer) + static_cast<float>(residual[j]));
                    } else {
                        const auto & add      = p.InplaceAddOrMul;
                        const auto   lo_limit = numeric_limits_min<out_element>();
                        const auto   hi_limit = numeric_limits_max<out_element>();
#if defined(__riscv) && defined(__riscv_zfh)
                        if constexpr (hp) {
                            auto half = static_cast<_spe_fp16_>(static_cast<_spe_fp16_>(value) +
                                                                static_cast<_spe_fp16_>(bias_value));
                            half = std::clamp(half, static_cast<_spe_fp16_>(min_f), static_cast<_spe_fp16_>(max_f));
                            const auto rhs_val = static_cast<_spe_fp16_>(
                                (static_cast<_spe_fp16_>(residual[j]) - add.rhs_zero_point) * add.rhs_scale);
                            half      = static_cast<_spe_fp16_>(half + rhs_val);
                            half      = static_cast<_spe_fp16_>(half * add.out_scale + add.out_zero_point);
                            half      = static_cast<_spe_fp16_>(std::nearbyintf(static_cast<float>(half)));
                            output[j] = static_cast<out_element>(
                                std::clamp(half, static_cast<_spe_fp16_>(lo_limit), static_cast<_spe_fp16_>(hi_limit)));
                            continue;
                        }
#endif
                        value = std::clamp(value + bias_value, min_f, max_f);
                        value += (static_cast<float>(residual[j]) - add.rhs_zero_point) * add.rhs_scale;
                        const double q = std::nearbyintf(value * add.out_scale + add.out_zero_point);
                        output[j]      = static_cast<out_element>(
                            std::clamp(q, static_cast<double>(lo_limit), static_cast<double>(hi_limit)));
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
