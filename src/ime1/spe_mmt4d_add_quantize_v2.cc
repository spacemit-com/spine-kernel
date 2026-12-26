// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_dequant_v2.h"
#include "spe_mmt4d_quantize_x8x8_requant_inner_kernel.h"

#include <algorithm>

namespace mlir::speir::spekernel::ime1 {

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
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(mb == 8 && nb == 16 && kb == 8 && is_dense_tile<out_type>,
                  "IME1 quantized MMT4D add needs M8N16K8 tiles and dense output");
    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                  epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT) {
        detail::dequant_add<ime1::spe_mmt4d_quantize_v2<lhs_type, rhs_type, out_type, epilogue_type>>(
            lhs, lhs_stride, rhs, rhs_stride, out_rhs, out_rhs_stride, out, out_stride, m, n, k, epilogue_m_offset,
            epilogue_n_offset, epilogue);
    } else {
        static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                          epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                      "unsupported IME1 quantized MMT4D add epilogue");
        if (m <= 0 || n <= 0) {
            return;
        }

        const int64_t kc  = (k + kb - 1) / kb;
        const auto &  p   = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
        const auto &  add = p.InplaceAddOrMul;

        if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT) {
            const auto min_f = static_cast<_spe_fp16_>(p.MinMaxClip.f_min_value);
            const auto max_f = static_cast<_spe_fp16_>(p.MinMaxClip.f_max_value);
            for (int64_t mi = 0; mi < m; mi += mb) {
                const auto *  a  = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
                const auto *  r  = byte_offset(out_rhs.data(), (mi / mb) * out_rhs_stride[0]);
                auto *        c  = byte_offset(out.data(), (mi / mb) * out_stride[0]);
                const int64_t mr = std::min(m - mi, mb);
                for (int64_t ni = 0; ni < n; ni += nb) {
                    const auto *  b  = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
                    const int64_t nc = (epilogue_n_offset + ni) / nb;
                    const auto *  scale =
                        byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
                    const auto * bias =
                        p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
                    _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_hp_bias_clip_add(
                        a, b, r + ni, c + ni, scale, bias, kc, mr, std::min(n - ni, nb), out_rhs_stride[1],
                        out_stride[1], add.rhs_zero_point, add.rhs_scale, add.out_zero_point, add.out_scale, max_f,
                        min_f);
                }
            }
        } else {
            // Fold the two zero points in the same FP32 order as the IME2 ordinary epilogue.
            const float rhs_out_scale = add.rhs_scale * add.out_scale;
            const float tail_zp       = add.out_zero_point - add.rhs_zero_point * rhs_out_scale;
            for (int64_t mi = 0; mi < m; mi += mb) {
                const auto *  a  = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
                const auto *  r  = byte_offset(out_rhs.data(), (mi / mb) * out_rhs_stride[0]);
                auto *        c  = byte_offset(out.data(), (mi / mb) * out_stride[0]);
                const int64_t mc = (epilogue_m_offset + mi) / mb;
                const auto *  rows =
                    p.MMT4D.rows_sum ? byte_offset(p.MMT4D.rows_sum, mc * p.MMT4D.rows_sum_stride_0) : nullptr;
                const int64_t mr = std::min(m - mi, mb);
                for (int64_t ni = 0; ni < n; ni += nb) {
                    const auto *  b    = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
                    const int64_t nc   = (epilogue_n_offset + ni) / nb;
                    const auto *  cols = byte_offset(p.MMT4D.cols_sum, nc * p.MMT4D.cols_sum_stride_0);
                    const auto *  scale =
                        byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
                    const auto * bias =
                        p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
                    _spe_mmt4d_quantize_s8s8s8_m8n16k8_exact_rq_colrow_bias_clip_add(
                        a, b, r + ni, c + ni, cols, rows, scale, bias, kc, mr, std::min(n - ni, nb), out_rhs_stride[1],
                        out_stride[1], p.MinMaxClip.f_min_value, p.MinMaxClip.f_max_value, add.out_scale, rhs_out_scale,
                        tail_zp);
                }
            }
        }
    }
}

spe_mmt4d_add_quantize_function_def get_spe_mmt4d_add_quantize_function_v2(uint64_t        march,
                                                                           std::type_index operands,
                                                                           size_t          epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME1)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_add_quantize_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime1::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime1::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime1::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime1::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
    };
    // clang-format on
    for (const auto & [types, epi, func] : func_table) {
        if (types == operands && epi == epilogue) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime1
