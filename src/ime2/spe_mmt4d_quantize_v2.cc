// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_quantize_x8x8_hp_inner_kernel.h"
#include "spe_mmt4d_quantize_x8x8_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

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
    const int64_t kc = (k + kb - 1) / kb;
    for (int64_t ni = 0; ni < n; ni += nb) {
        const int64_t nr  = std::min(n - ni, nb);
        const auto *  b   = byte_offset(rhs.data(), ni / nb * rhs_stride[0]);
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
        } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                             epilogue_type == EPILOGUE_TYPE_NONE) {
            const auto &  p    = static_cast<const spe_epilogue_params_t<float> *>(epilogue)->parameters;
            const int64_t nc   = (epilogue_n_offset + ni) / nb;
            auto *        cols = byte_offset(p.MMT4D.cols_sum, nc * p.MMT4D.cols_sum_stride_0);
            for (int64_t mi = 0; mi < m; mi += mb) {
                const auto * a = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
                auto *       c = byte_offset(dst, (mi / mb) * out_stride[0]);
                auto *       rows =
                    p.MMT4D.rows_sum ?
                              byte_offset(p.MMT4D.rows_sum, (epilogue_m_offset / mb + mi / mb) * p.MMT4D.rows_sum_stride_0) :
                              nullptr;
                const int64_t mr = std::min(m - mi, mb);
                if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                    _spe_mmt4d_quantize_s8s8s32_m16n32k16_row_sum(a, b, cols, rows, c, out_stride[1], kc, mr, nr);
                } else {
                    auto * scale = byte_offset(p.ReQuantAndDeQuant.scale, nc * p.ReQuantAndDeQuant.scale_stride_0);
                    auto * bias  = p.AddBias.bias ? byte_offset(p.AddBias.bias, nc * p.AddBias.bias_stride_0) : nullptr;
                    const float lo = p.MinMaxClip.f_min_value, hi = p.MinMaxClip.f_max_value;
                    if constexpr (std::is_same_v<out_element, _spe_fp16_>) {
                        _spe_mmt4d_quantize_s8s8f16_m16n32k16_dq_col_row_sum_bias_clip(
                            a, b, cols, bias, rows, scale, c, out_stride[1], kc, mr, nr, lo, hi);
                    } else {
                        _spe_mmt4d_quantize_s8s8f32_m16n32k16_dq_col_row_sum_bias_clip(
                            a, b, cols, bias, rows, scale, c, out_stride[1], kc, mr, nr, lo, hi);
                    }
                }
            }
        } else {
            using block_type = typename spe_quantized_block<mb, nb, kb>::type;
            detail::ime2_mmt4d_quantize<lhs_element, rhs_element, out_element, block_type, false, epilogue_type>(
                const_cast<lhs_element *>(lhs.data()), 0, lhs_stride, const_cast<rhs_element *>(b), 0, rhs_stride, dst,
                0, out_stride, m, nr, k, epilogue_m_offset, epilogue_n_offset + ni, epilogue);
        }
    }
}

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function_v2(uint64_t        march,
                                                                   std::type_index operands,
                                                                   size_t          epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_quantize_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
              PackedPtr<int4x2_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
              PackedPtr<int4x2_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                  PackedPtr<int4x2_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
              PackedPtr<uint4x2_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
              PackedPtr<uint4x2_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint4x2_t, Tile2D<16, 16>>, ConstPackedPtr<int4x2_t, Tile2D<16, 16>>,
                  PackedPtr<uint4x2_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>,
              ConstPackedPtr<int4x2_t, Tile2D<16, 16>, RowMajor, alignof(int4x2_t), Axis::R>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>,
              ConstPackedPtr<int4x2_t, Tile2D<16, 16>, RowMajor, alignof(int4x2_t), Axis::R>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                  ConstPackedPtr<int4x2_t, Tile2D<16, 16>, RowMajor, alignof(int4x2_t), Axis::R>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>,
              PackedPtr<int4x2_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>,
              PackedPtr<int4x2_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>,
                  PackedPtr<int4x2_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<uint4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>,
              PackedPtr<uint4x2_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<uint4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>,
              PackedPtr<uint4x2_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<uint4x2_t, Tile2D<32, 16>>, ConstPackedPtr<int4x2_t, Tile2D<32, 16>>,
                  PackedPtr<uint4x2_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int8_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<32, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<int8_t, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<float, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>> },
        { typeid(std::tuple<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int32_t, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
              PackedPtr<int32_t, Tile2D<1, 1>>,
              ime2::spe_mmt4d_quantize_v2<
                  ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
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

}  // namespace mlir::speir::spekernel::ime2
