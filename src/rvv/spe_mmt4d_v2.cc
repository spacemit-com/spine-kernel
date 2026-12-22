// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_mmt4d_transb_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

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
    typename spe_mmt4d_signature<lhs_type, rhs_type, out_type, epilogue_type>::transposed::direct::type {
    using element_type   = typename out_type::raw_elem_t;
    constexpr int64_t mb = lhs_type::logical_tile_r, nb = rhs_type::logical_tile_r, kb = lhs_type::logical_tile_c;
    constexpr bool    blocked = !is_dense_tile<out_type>;
    static_assert(kb == 8 && kb == rhs_type::logical_tile_c);
    if (m <= 0 || n <= 0) {
        return;
    }

    const auto *      params      = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t     bias_stride = params ? params->parameters.AddBias.bias_stride_0 : 0;
    auto *            bias_base   = params ? params->parameters.AddBias.bias : nullptr;
    const float       lo = params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<element_type>();
    const float       hi = params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<element_type>();
    constexpr int64_t a_offset = kb * sizeof(element_type), nbytes = nb * sizeof(element_type);
    const int64_t     kc           = (k + kb - 1) / kb;
    // The multi-panel assembly advances RHS by one compact N panel internally.
    constexpr bool    single_panel = std::is_same_v<element_type, _spe_fp16_> && mb == 8 && !blocked;
    const int64_t n_step = !single_panel && rhs_stride[0] == kc * static_cast<int64_t>(rhs_type::tile_bytes) ? n : nb;
    for (int64_t mi = 0; mi < m; mi += mb) {
        const int64_t mr     = std::min(m - mi, mb);
        const auto *  a      = byte_offset(lhs.data(), mi / mb * lhs_stride[0]);
        auto *        output = byte_offset(out.data(), mi / mb * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += n_step) {
            const int64_t nr = std::min(n - ni, n_step), nc = (nr + nb - 1) / nb;
            const auto *  b   = byte_offset(rhs.data(), ni / nb * rhs_stride[0]);
            auto *        dst = blocked ? byte_offset(output, ni / nb * out_stride[1]) : output + ni;
            auto *        bias =
                bias_base ? byte_offset(bias_base, (epilogue_n_offset / nb + ni / nb) * bias_stride) : nullptr;
            if constexpr (std::is_same_v<element_type, _spe_fp16_> && mb == 8 && !blocked) {
                if constexpr (epilogue_type == EPILOGUE_TYPE_MULSCALAR) {
                    _spe_mmt4d_transb_fp16_m8n16k8_exact_mulscalar(mr, nr, kc, const_cast<element_type *>(a), b,
                                                                   reinterpret_cast<int8_t *>(dst), out_stride[1],
                                                                   params->parameters.MulScalar.mul_scalar);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                    _spe_mmt4d_transb_fp16_m8n16k8_exact_none(mr, nr, kc, const_cast<element_type *>(a), b, bias,
                                                              reinterpret_cast<int8_t *>(dst), out_stride[1], lo, hi);
                } else {
                    _spe_mmt4d_transb_fp16_m8n16k8_exact_bias_clip(mr, nr, kc, const_cast<element_type *>(a), b, bias,
                                                                   reinterpret_cast<int8_t *>(dst), out_stride[1], lo,
                                                                   hi);
                }
            } else if constexpr (std::is_same_v<element_type, _spe_fp16_>) {
                if constexpr (!blocked) {
                    _spe_mmt4d_transb_fp16_m4n16k8_exact_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride,
                                                                   dst, nbytes, out_stride[1], lo, hi);
                } else if constexpr (mb == 4) {
                    _spe_mmt4d_transb_fp16_m4n16k8_aligned_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride,
                                                                     dst, out_stride[1], lo, hi);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                    _spe_mmt4d_transb_fp16_m8n16k8_aligned_none(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride, dst,
                                                                out_stride[1], lo, hi);
                } else {
                    _spe_mmt4d_transb_fp16_m8n16k8_aligned_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride,
                                                                     dst, out_stride[1], lo, hi);
                }
            } else if constexpr (blocked) {
                if constexpr (mb == 4) {
                    _spe_mmt4d_transb_fp32_m4n16k8_aligned_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride,
                                                                     dst, out_stride[1], lo, hi);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                    _spe_mmt4d_transb_fp32_m8n16k8_aligned_none(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride, dst,
                                                                out_stride[1], lo, hi);
                } else {
                    _spe_mmt4d_transb_fp32_m8n16k8_aligned_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride,
                                                                     dst, out_stride[1], lo, hi);
                }
            } else if constexpr (nb == 32) {
                if constexpr (epilogue_type == EPILOGUE_TYPE_MULSCALAR) {
                    _spe_mmt4d_transb_fp32_m8n32k8_exact_mulscalar(mr, nr, kc, nc, a, a_offset, b, dst, nbytes,
                                                                   out_stride[1],
                                                                   params->parameters.MulScalar.mul_scalar);
                } else if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                    _spe_mmt4d_transb_fp32_m8n32k8_exact_none(mr, nr, kc, nc, a, a_offset, b, dst, nbytes,
                                                              out_stride[1]);
                } else {
                    _spe_mmt4d_transb_fp32_m8n32k8_exact_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride,
                                                                   dst, nbytes, out_stride[1], lo, hi);
                }
            } else if constexpr (mb == 4) {
                _spe_mmt4d_transb_fp32_m4n16k8_exact_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride, dst,
                                                               nbytes, out_stride[1], lo, hi);
            } else if constexpr (epilogue_type == EPILOGUE_TYPE_MULSCALAR) {
                _spe_mmt4d_transb_fp32_m8n16k8_exact_mulscalar(mr, nr, kc, nc, a, a_offset, b, dst, nbytes,
                                                               out_stride[1], params->parameters.MulScalar.mul_scalar);
            } else if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                _spe_mmt4d_transb_fp32_m8n16k8_exact_none(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride, dst,
                                                          nbytes, out_stride[1], lo, hi);
            } else {
                _spe_mmt4d_transb_fp32_m8n16k8_exact_bias_clip(mr, nr, kc, nc, a, a_offset, b, bias, bias_stride, dst,
                                                               nbytes, out_stride[1], lo, hi);
            }
        }
    }
}

spe_mmt4d_function_def get_spe_mmt4d_function_v2(uint64_t march, std::type_index operands, size_t epilogue) {
    SpineArchInfoDef arch_info{};
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xff)) {
        return nullptr;
    }
    // clang-format off
    static const std::vector<std::tuple<std::type_index, size_t, size_t, spe_mmt4d_function_def>> func_table = {
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<8, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_NONE,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<8, 16>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<8, 16>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<4, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<4, 16>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<4, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
        { typeid(std::tuple<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
              PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                  PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<8, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>>),
          EPILOGUE_TYPE_NONE,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<8, 16>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<8, 16>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<4, 16>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<4, 16>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<4, 16>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          32,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
          128,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_NONE,
          128,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>> },
        { typeid(std::tuple<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>>),
          EPILOGUE_TYPE_MULSCALAR,
          128,
          &spe_mmt4d_entry_v2<
              ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
              PackedPtr<float, Tile2D<1, 1>>,
              rvv::spe_mmt4d_v2<
                  ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                  PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_MULSCALAR>> },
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
