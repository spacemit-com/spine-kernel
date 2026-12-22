// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_mmt4d_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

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
    typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::normal::direct::type {
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(kb == rhs_type::logical_tile_c, "MMT4D input K tiles must agree");
    static_assert(mb == 16 && nb == 32 && kb == 8 && is_dense_tile<out_type>,
                  "IME2 floating MMT4D needs M16N32K8 tiles and dense output");
    const auto *  params = static_cast<const spe_epilogue_params_t<EpilogueBiasType<epilogue_type>> *>(epilogue);
    const int64_t kc     = (k + kb - 1) / kb;
    for (int64_t mi = 0; mi < m; mi += mb) {
        const int64_t mr  = std::min(m - mi, mb);
        const auto *  a   = byte_offset(lhs.data(), mi / mb * lhs_stride[0]);
        auto *        dst = byte_offset(out.data(), mi / mb * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const int64_t nr = std::min(n - ni, nb);
            const auto *  b  = byte_offset(rhs.data(), ni / nb * rhs_stride[0]);
            auto *        c  = reinterpret_cast<int8_t *>(dst + ni);
            if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                ime2::_spe_hpgemm_impl_m16n32k8_none(mr, nr, kc, a, b, c, out_stride[1]);
            } else if constexpr (epilogue_type == EPILOGUE_TYPE_MULSCALAR) {
                ime2::_spe_hpgemm_impl_m16n32k8_mulscalar(
                    mr, nr, kc, a, b, c, out_stride[1],
                    static_cast<_spe_fp16_>(params->parameters.MulScalar.mul_scalar));
            } else {
                const auto & p = params->parameters;
                const auto * bias =
                    p.AddBias.bias ?
                        byte_offset(p.AddBias.bias, (epilogue_n_offset / nb + ni / nb) * p.AddBias.bias_stride_0) :
                        nullptr;
                const auto lo = static_cast<_spe_fp16_>(p.MinMaxClip.f_min_value);
                const auto hi = static_cast<_spe_fp16_>(p.MinMaxClip.f_max_value);
                if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                    ime2::_spe_hpgemm_impl_m16n32k8_bias_minmax(mr, nr, kc, a, b, bias, c, out_stride[1], lo, hi);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP) {
                    ime2::_spe_hpgemm_impl_m16n32k8_hp_bias_minmax(mr, nr, kc, a, b, bias, c, out_stride[1], lo, hi);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP) {
                    ime2::_spe_hpgemm_impl_m16n32k8_bias_prelu_minmax(mr, nr, kc, a, b, bias, c, out_stride[1],
                                                                      p.PReLU.alpha, lo, hi);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP) {
                    ime2::_spe_hpgemm_impl_m16n32k8_bias_leakyrelu_minmax(mr, nr, kc, a, b, bias, c, out_stride[1],
                                                                          p.LeakyRelu.alpha, lo, hi);
                } else {
                    static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD);
                    ime2::_spe_hpgemm_impl_m16n32k8_bias_minmax_inplace_add(mr, nr, kc, a, b, bias, c, out_stride[1],
                                                                            lo, hi);
                }
            }
        }
    }
}

spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, spe_mmt4d_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              ime2::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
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
