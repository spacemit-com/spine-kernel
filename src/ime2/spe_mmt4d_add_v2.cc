// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_inner_kernel.h"

#include <algorithm>

namespace mlir::speir::spekernel::ime2 {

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
    typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::normal::direct::type {
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(kb == rhs_type::logical_tile_c, "MMT4D input K tiles must agree");
    static_assert(mb == 16 && nb == 32 && kb == 8 && is_dense_tile<out_type>,
                  "IME2 floating MMT4D add needs M16N32K8 tiles and dense output");
    static_assert(
        epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP || epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
        "unsupported IME2 floating MMT4D add epilogue");
    if (m <= 0 || n <= 0) {
        return;
    }

    const auto &  p = static_cast<const spe_epilogue_params_t<EpilogueBiasType<epilogue_type>> *>(epilogue)->parameters;
    const auto    lo = static_cast<_spe_fp16_>(p.MinMaxClip.f_min_value);
    const auto    hi = static_cast<_spe_fp16_>(p.MinMaxClip.f_max_value);
    const int64_t kc = (k + kb - 1) / kb;

    for (int64_t mi = 0; mi < m; mi += mb) {
        const int64_t mr  = std::min(m - mi, mb);
        const auto *  a   = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
        const auto *  res = byte_offset(out_rhs.data(), (mi / mb) * out_rhs_stride[0]);
        auto *        dst = byte_offset(out.data(), (mi / mb) * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const int64_t nr = std::min(n - ni, nb);
            const auto *  b  = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
            const auto *  r  = reinterpret_cast<const void *>(res + ni);
            auto *        c  = reinterpret_cast<int8_t *>(dst + ni);
            const auto *  bias =
                p.AddBias.bias ?
                     byte_offset(p.AddBias.bias, (epilogue_n_offset / nb + ni / nb) * p.AddBias.bias_stride_0) :
                     nullptr;
            if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP) {
                ime2::_spe_hpgemm_impl_m16n32k8_hp_bias_minmax_add(mr, nr, kc, a, b, bias, r, out_rhs_stride[1], c,
                                                                   out_stride[1], lo, hi);
            } else {
                ime2::_spe_hpgemm_impl_m16n32k8_bias_minmax_add(mr, nr, kc, a, b, bias, r, out_rhs_stride[1], c,
                                                                out_stride[1], lo, hi);
            }
        }
    }
}

spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_add_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_add_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>> },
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
