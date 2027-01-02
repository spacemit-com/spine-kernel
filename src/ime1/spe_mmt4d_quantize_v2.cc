// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_quantize_x8x8_dequant_inner_kernel.h"

namespace mlir::speir::spekernel::ime1 {

template <typename lhs_type, typename rhs_type, typename out_type, size_t epilogue_type>
auto spe_mmt4d_quantize_v2(lhs_type lhs,
                           STATIC_RANGE_ARGS(lhs_stride, 2),
                           rhs_type rhs,
                           STATIC_RANGE_ARGS(rhs_stride, 2),
                           out_type out,
                           STATIC_RANGE_ARGS(out_stride, 2),
                           int64_t m,
                           int64_t n,
                           int64_t k,
                           int64_t epilogue_m_offset,
                           int64_t epilogue_n_offset,
                           void *  epilogue) ->
    typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::quantized::direct::type {
    using lhs_element    = typename lhs_type::raw_elem_t;
    using rhs_element    = typename rhs_type::raw_elem_t;
    using out_element    = typename out_type::raw_elem_t;
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(kb == rhs_type::logical_tile_c, "MMT4D input K tiles must agree");
    static_assert(is_dense_tile<out_type>, "quantized MMT4D uses dense output");
    if (m <= 0 || n <= 0) {
        return;
    }
    const int64_t kc     = (k + kb - 1) / kb;
    int64_t       n_step = n;
    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                  epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT) {
        n_step = nb;  // The dequant assembly consumes one RHS panel.
    } else if constexpr (has_epilogue_flag<epilogue_type, spe_epilogue_type::HP_REQUANT>()) {
        const auto & bias = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters.AddBias;
        // Some HP kernels advance the bias pointer after each panel, even when bias is absent.
        if (!bias.bias && bias.bias_stride_0 != 0) {
            n_step = nb;
        }
    }
    for (int64_t ni = 0; ni < n; ni += n_step) {
        const int64_t nr  = std::min(n - ni, n_step);
        auto *        b   = const_cast<rhs_element *>(byte_offset(rhs.data(), ni / nb * rhs_stride[0]));
        auto *        dst = out.data() + ni / static_cast<int64_t>(out_type::pack_factor);
        if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            const auto & p     = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
            const auto   nc    = (epilogue_n_offset + ni) / nb;
            const auto * scale = byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
            const auto * bias  = p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
            for (int64_t mi = 0; mi < m; mi += mb) {
                const auto * a = byte_offset(lhs.data(), mi / mb * lhs_stride[0]);
                auto *       c = byte_offset(dst, mi / mb * out_stride[0]);
                mmt4d_hp_dequant(a, b, bias, scale, c, out_stride[1], kc, std::min(m - mi, mb), nr,
                                 static_cast<_spe_fp16_>(p.MinMaxClip.f_min_value),
                                 static_cast<_spe_fp16_>(p.MinMaxClip.f_max_value));
            }
        } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            const auto &  p    = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
            const int64_t nc   = (epilogue_n_offset + ni) / nb;
            auto *        cols = byte_offset(p.MMT4D.cols_sum, nc * p.MMT4D.cols_sum_stride_0);
            const float   zp   = static_cast<float>(p.ReQuantAndDeQuant.zero_point);
            const float   lo = p.MinMaxClip.f_min_value, hi = p.MinMaxClip.f_max_value;
            auto *        scale = byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
            auto *        bias  = p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
            for (int64_t mi = 0; mi < m; mi += mb) {
                const int64_t mr = std::min(m - mi, mb);
                const int64_t mc = (epilogue_m_offset + mi) / mb;
                auto *        a  = const_cast<lhs_element *>(byte_offset(lhs.data(), mi / mb * lhs_stride[0]));
                auto *        c  = byte_offset(dst, mi / mb * out_stride[0]);
                auto *        rows =
                    p.MMT4D.rows_sum ? byte_offset(p.MMT4D.rows_sum, mc * p.MMT4D.rows_sum_stride_0) : nullptr;
                if constexpr (std::is_same_v<lhs_element, uint8_t>) {
                    _spe_mmt4d_quantize_u8u8f32_m8n16k8_exact_dq_colrow_bias_clip(
                        a, b, c, cols, rows, scale, bias, kc, k, mr, nr, nb, out_stride[1], zp, hi, lo);
                } else if constexpr (std::is_same_v<out_element, _spe_fp16_>) {
                    _spe_mmt4d_quantize_s8s8f16_m8n16k8_exact_dq_colrow_bias_clip(
                        a, b, c, cols, rows, scale, bias, kc, k, mr, nr, nb, out_stride[1], zp, hi, lo);
                } else {
                    if (__builtin_expect(mr <= 4, 0)) {
                        _spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip_smallm(
                            a, b, c, cols, rows, scale, bias, kc, k, mr, nr, nb, out_stride[1], zp, hi, lo);
                    } else {
                        _spe_mmt4d_quantize_s8s8f32_m8n16k8_exact_dq_colrow_bias_clip(
                            a, b, c, cols, rows, scale, bias, kc, k, mr, nr, nb, out_stride[1], zp, hi, lo);
                    }
                }
            }
        } else {
            using block_type = typename spe_quantized_block<mb, nb, kb>::type;
            detail::ime1_mmt4d_quantize<lhs_element, rhs_element, out_element, block_type, false, epilogue_type>(
                const_cast<lhs_element *>(lhs.data()), 0, lhs_stride, b, 0, rhs_stride, dst, 0, out_stride, m, nr, k,
                epilogue_m_offset, epilogue_n_offset + ni, epilogue);
        }
    }
}

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(uint64_t        march,
                                                                   std::type_index operands,
                                                                   size_t          epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME1)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_quantize_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
                  PackedPtr<uint8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<4, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint8_t, Tile2D<4, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint8_t, Tile2D<4, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint8_t, Tile2D<4, 8>>, ConstPackedPtr<uint8_t, Tile2D<16, 8>>,
                  PackedPtr<uint8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint8_t, Tile2D<8, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>,
                  PackedPtr<uint8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint8_t, Tile2D<16, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint8_t, Tile2D<16, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>,
              PackedPtr<uint8_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint8_t, Tile2D<16, 8>>, ConstPackedPtr<uint8_t, Tile2D<8, 8>>,
                  PackedPtr<uint8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int32_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
              PackedPtr<int32_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                  PackedPtr<int32_t, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int32_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
              PackedPtr<int32_t, Tile2D<1, 1>>,
              ime1::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                  PackedPtr<int32_t, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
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
