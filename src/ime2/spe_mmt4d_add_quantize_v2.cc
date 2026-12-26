// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_quantize_x8x8_hp_inner_kernel.h"
#include "spe_mmt4d_quantize_x8x8_inner_kernel.h"

#include <algorithm>

namespace mlir::speir::spekernel::ime2 {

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
    static_assert(kb == rhs_type::logical_tile_c, "MMT4D input K tiles must agree");
    static_assert(is_dense_tile<out_type>, "quantized MMT4D add uses dense output");
    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                  epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT) {
        constexpr bool hp = epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT;
        static_assert(mb == (hp ? 32 : 16) && nb == 32 && kb == 16);
        if (m <= 0 || n <= 0) {
            return;
        }
        const int64_t kc = (k + kb - 1) / kb;
        const auto &  p  = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
        for (int64_t ni = 0; ni < n; ni += nb) {
            const auto   nc    = (epilogue_n_offset + ni) / nb;
            const auto   nr    = std::min(n - ni, nb);
            const auto * b     = byte_offset(rhs.data(), ni / nb * rhs_stride[0]);
            const auto * scale = byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
            const auto * bias  = p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
            for (int64_t mi = 0; mi < m; mi += mb) {
                const auto   mr = std::min(m - mi, mb);
                const auto * a  = byte_offset(lhs.data(), mi / mb * lhs_stride[0]);
                const auto * r  = byte_offset(out_rhs.data() + ni, mi / mb * out_rhs_stride[0]);
                auto *       c  = byte_offset(out.data() + ni, mi / mb * out_stride[0]);
                if constexpr (hp) {
                    mmt4d_hp_dequant<true>(a, b, bias, scale, c, out_stride[1], kc, mr, nr,
                                           static_cast<_spe_fp16_>(p.MinMaxClip.f_min_value),
                                           static_cast<_spe_fp16_>(p.MinMaxClip.f_max_value), r, out_rhs_stride[1]);
                } else {
                    const auto * cols = byte_offset(p.MMT4D.cols_sum, nc * p.MMT4D.cols_sum_stride_0);
                    const auto * rows =
                        p.MMT4D.rows_sum ?
                            byte_offset(p.MMT4D.rows_sum, (epilogue_m_offset + mi) / mb * p.MMT4D.rows_sum_stride_0) :
                            nullptr;
                    mmt4d_dequant_add(a, b, cols, bias, rows, scale, r, out_rhs_stride[1], c, out_stride[1], kc, mr, nr,
                                      p.MinMaxClip.f_min_value, p.MinMaxClip.f_max_value);
                }
            }
        }
    } else {
        static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                          epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                      "unsupported IME2 quantized MMT4D add epilogue");
        if (m <= 0 || n <= 0) {
            return;
        }

        const int64_t kc  = (k + kb - 1) / kb;
        const auto &  p   = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
        const auto &  add = p.InplaceAddOrMul;

        if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT) {
            static_assert(mb == 32 && nb == 32 && kb == 16, "IME2 HP quantized MMT4D add needs M32N32K16 tiles");
            const auto in_scale  = static_cast<_spe_fp16_>(add.rhs_scale);
            const auto in_zp     = static_cast<_spe_fp16_>(add.rhs_zero_point);
            const auto out_scale = static_cast<_spe_fp16_>(add.out_scale);
            const auto out_zp    = static_cast<_spe_fp16_>(add.out_zero_point);
            const auto min_f     = static_cast<_spe_fp16_>(p.MinMaxClip.f_min_value);
            const auto max_f     = static_cast<_spe_fp16_>(p.MinMaxClip.f_max_value);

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
                    _spe_mmt4d_quantize_m32n32k16_hp_rq_bias_clip_add(
                        a, b, bias, scale, r + ni, out_rhs_stride[1], c + ni, out_stride[1], kc, mr,
                        std::min(n - ni, nb), in_zp, in_scale, out_zp, out_scale, min_f, max_f);
                }
            }
        } else {
            static_assert(mb == 16 && nb == 32 && kb == 16, "IME2 ordinary quantized MMT4D add needs M16N32K16 tiles");
            const float out_zp_f32              = static_cast<float>(add.out_zero_point);
            const float out_scale_f32           = add.out_scale;
            const float rhs_zero_point          = static_cast<float>(add.rhs_zero_point);
            const float rhs_scale_mul_out_scale = add.rhs_scale * out_scale_f32;
            const float f32_tail_zp             = out_zp_f32 - rhs_zero_point * rhs_scale_mul_out_scale;
            const float min_f                   = p.MinMaxClip.f_min_value;
            const float max_f                   = p.MinMaxClip.f_max_value;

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
                    _spe_mmt4d_quantize_s8s8s8_m16n32k16_rq_col_row_sum_bias_add_clip(
                        a, b, cols, bias, rows, scale, r + ni, out_rhs_stride[1], c + ni, out_stride[1], kc, mr,
                        std::min(n - ni, nb), min_f, max_f, rhs_scale_mul_out_scale, f32_tail_zp, out_scale_f32);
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
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_add_quantize_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_quantize_v2<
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

}  // namespace mlir::speir::spekernel::ime2
