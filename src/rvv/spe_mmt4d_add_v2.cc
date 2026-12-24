// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_transb_inner_kernel.h"

#include <algorithm>

namespace mlir::speir::spekernel::rvv {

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
    typename spe_mmt4d_add_signature<lhs_type, rhs_type, out_type, epilogue_type>::transposed::direct::type {
    using element_type   = typename out_type::raw_elem_t;
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    static_assert(mb == 8 && kb == 8 && kb == rhs_type::logical_tile_c && is_dense_tile<out_type>,
                  "RVV floating MMT4D add needs M8 K8 tiles and dense output");
    static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, "unsupported RVV floating MMT4D add epilogue");
    if (m <= 0 || n <= 0) {
        return;
    }

    const auto *      params      = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t     bias_stride = params ? params->parameters.AddBias.bias_stride_0 : 0;
    const auto *      bias_base   = params ? params->parameters.AddBias.bias : nullptr;
    const float       lo = params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<element_type>();
    const float       hi = params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<element_type>();
    constexpr int64_t a_offset = kb * sizeof(element_type), nbytes = nb * sizeof(element_type);
    const int64_t     kc = (k + kb - 1) / kb;

    for (int64_t mi = 0; mi < m; mi += mb) {
        const int64_t mr     = std::min(m - mi, mb);
        const auto *  a      = byte_offset(lhs.data(), (mi / mb) * lhs_stride[0]);
        const auto *  res    = byte_offset(out_rhs.data(), (mi / mb) * out_rhs_stride[0]);
        auto *        output = byte_offset(out.data(), (mi / mb) * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const int64_t nr  = std::min(n - ni, nb);
            const auto *  b   = byte_offset(rhs.data(), (ni / nb) * rhs_stride[0]);
            const auto *  r   = res + ni;
            auto *        dst = output + ni;
            const auto *  bias =
                bias_base ? byte_offset(bias_base, (epilogue_n_offset / nb + ni / nb) * bias_stride) : nullptr;
            if constexpr (std::is_same_v<element_type, _spe_fp16_>) {
                static_assert(nb == 16, "RVV FP16 MMT4D add needs M8N16K8 tiles");
                _spe_mmt4d_transb_fp16_m8n16k8_exact_bias_clip_add(mr, nr, kc, a, b, bias, r, out_rhs_stride[1], dst,
                                                                   out_stride[1], static_cast<_spe_fp16_>(lo),
                                                                   static_cast<_spe_fp16_>(hi));
            } else if constexpr (nb == 32) {
                _spe_mmt4d_transb_fp32_m8n32k8_exact_bias_clip_add(mr, nr, kc, a, a_offset, b, bias, bias_stride, r,
                                                                   out_rhs_stride[1], dst, nbytes, out_stride[1], lo,
                                                                   hi);
            } else {
                static_assert(nb == 16, "RVV FP32 MMT4D add needs M8N16K8 or M8N32K8 tiles");
                _spe_mmt4d_transb_fp32_m8n16k8_exact_bias_clip_add(mr, nr, kc, a, a_offset, b, bias, bias_stride, r,
                                                                   out_rhs_stride[1], dst, nbytes, out_stride[1], lo,
                                                                   hi);
            }
        }
    }
}

spe_mmt4d_add_function_def get_spe_mmt4d_add_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xff)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, size_t, spe_mmt4d_add_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              rvv::spe_mmt4d_add_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_add_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          128,
          &spe_mmt4d_add_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_add_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
    };
    // clang-format on
    for (const auto & [types, epi, vector_bytes, func] : func_table) {
        if (types == operands && epi == epilogue && (!vector_bytes || vector_bytes == arch_info.fields.vector_info)) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
