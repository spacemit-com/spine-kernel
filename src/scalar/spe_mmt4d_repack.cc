// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
// lhs [mc, kc, mb, kb] rhs [nc, kc, nb, kb] out [mc * mb // 8, nc * nb // 8, 8, 8] if int8
// out [omc, onc, 8, 8]
// m = omc * 8
// n = onc * 8
// lhs_type must equal rhs_type and out_type
template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block, size_t epilogue_type>
void spe_mmt4d_repack(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
                      MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
                      MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                      int64_t m,
                      int64_t n,
                      int64_t k,
                      int64_t m_start,
                      int64_t n_start,
                      void *  epilogue) {
    constexpr int64_t nb     = kernel_block::nb;
    constexpr int64_t mb     = kernel_block::mb;
    constexpr int64_t kb     = kernel_block::kb;
    constexpr int64_t nk_div = nb / kb;
    constexpr int64_t src_mb = 8;
    constexpr int64_t src_nb = 8;
    SPE_ASSERT(mb % src_mb == 0);
    SPE_ASSERT(nb % src_nb == 0);
    constexpr int64_t src_mb_count = mb / src_mb;
    constexpr int64_t src_nb_count = nb / src_nb;

    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci = n_start / nb;
    int64_t mci = m_start / mb;

    auto * scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
                   nci * epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0;
    auto * cols_sum = reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_sum) +
                      nci * epilogue_params->parameters.MMT4D.cols_sum_stride_0;
    // bias may be nullptr
    auto * bias     = epilogue_params->parameters.AddBias.bias ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.AddBias.bias) +
                          nci * epilogue_params->parameters.AddBias.bias_stride_0 :
                          nullptr;
    auto * rows_sum = epilogue_params->parameters.MMT4D.rows_sum ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.rows_sum) +
                              mci * epilogue_params->parameters.MMT4D.rows_sum_stride_0 :
                          nullptr;
    auto * cols_zp  = epilogue_params->parameters.MMT4D.cols_zp ?
                          reinterpret_cast<int8_t *>(epilogue_params->parameters.MMT4D.cols_zp) +
                             nci * epilogue_params->parameters.MMT4D.cols_zp_stride_0 :
                          nullptr;

    [[maybe_unused]] int32_t zero_point = epilogue_params->parameters.ReQuantAndDeQuant.zero_point;

    [[maybe_unused]] int32_t rhs_zero_point = epilogue_params->parameters.InplaceAddOrMul.rhs_zero_point;
    [[maybe_unused]] float   rhs_scale      = epilogue_params->parameters.InplaceAddOrMul.rhs_scale;

    [[maybe_unused]] int32_t out_zero_point = epilogue_params->parameters.InplaceAddOrMul.out_zero_point;
    [[maybe_unused]] float   out_scale      = epilogue_params->parameters.InplaceAddOrMul.out_scale;

    [[maybe_unused]] int32_t min_i = epilogue_params->parameters.MinMaxClip.min_value;
    [[maybe_unused]] int32_t max_i = epilogue_params->parameters.MinMaxClip.max_value;
    [[maybe_unused]] float   min_f = epilogue_params->parameters.MinMaxClip.f_min_value;
    [[maybe_unused]] float   max_f = epilogue_params->parameters.MinMaxClip.f_max_value;

    constexpr auto numeric_min = numeric_limits_min<out_type>();
    constexpr auto numeric_max = numeric_limits_max<out_type>();

    const int64_t kc            = (k + kb - 1) / kb;
    auto *        lhs_ptr       = reinterpret_cast<int8_t *>(lhs) + lhs_offset;
    auto *        rhs_ptr       = reinterpret_cast<int8_t *>(rhs) + rhs_offset;
    auto *        out_ptr       = reinterpret_cast<int8_t *>(out) + out_offset;
    int8_t *      temp_rows_sum = reinterpret_cast<int8_t *>(rows_sum);

    float    accumulator[mb * nb];
    out_type output_temp[mb * nb];
    int64_t  valid_m, valid_n;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0],
                 out_ptr += out_stride[0] * src_mb_count,
                 temp_rows_sum += epilogue_params->parameters.MMT4D.rows_sum_stride_0) {
        valid_m               = std::min(m - mi, mb);
        auto *   lhs_data     = reinterpret_cast<lhs_type *>(lhs_ptr);
        auto     temp_rhs     = rhs_ptr;
        int8_t * temp_col_sum = reinterpret_cast<int8_t *>(cols_sum);
        int8_t * temp_scale   = reinterpret_cast<int8_t *>(scale);
        int8_t * temp_bias    = reinterpret_cast<int8_t *>(bias);

        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, nc += 1, temp_rhs += rhs_stride[0],
                     temp_col_sum += epilogue_params->parameters.MMT4D.cols_sum_stride_0,
                     temp_scale += epilogue_params->parameters.ReQuantAndDeQuant.scale_stride_0,
                     temp_bias += epilogue_params->parameters.AddBias.bias_stride_0) {
            valid_n = std::min(n - ni, nb);

            auto * temp_rhs_data = reinterpret_cast<rhs_type *>(temp_rhs);
            auto * temp_lhs_data = reinterpret_cast<lhs_type *>(lhs_data);
            memset(accumulator, 0, sizeof(float) * mb * nb);
            for (int64_t ki = 0; ki < kc; ki++, temp_rhs_data += (nb * kb), temp_lhs_data += (mb * kb)) {
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                    for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                        for (int64_t ki_idx = 0; ki_idx < kb; ki_idx++) {
                            double lhs_val = temp_lhs_data[mi_idx * kb + ki_idx];
                            double rhs_val = temp_rhs_data[ni_idx * kb + ki_idx];
                            accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                        }
                    }
                }
            }

            if constexpr (AnyBitSet<epilogue_type, static_cast<size_t>(spe_epilogue_type::InplaceADD)>::value) {
                memset(output_temp, 0, sizeof(out_type) * mb * nb);
                auto * out_blk = out_ptr + out_stride[1] * nc * src_nb_count;
                for (int64_t mi_idx = 0; mi_idx < src_mb_count; mi_idx++, out_blk += out_stride[0]) {
                    for (int64_t ni_idx = 0; ni_idx < src_nb_count; ni_idx++) {
                        if (mi_idx * src_mb < valid_m && ni_idx * src_nb < valid_n) {
                            auto * dst_blk = out_blk + ni_idx * out_stride[1];
                            auto * src_blk = output_temp + (mi_idx * src_mb * nb + ni_idx * src_nb);
                            for (int64_t mb_idx = 0; mb_idx < src_mb;
                                 mb_idx++, dst_blk += src_nb * sizeof(out_type), src_blk += nb) {
                                spe_memcpy(src_blk, dst_blk, src_nb * sizeof(out_type));
                            }
                        }
                    }
                }
            }

            auto * temp_scale_data   = reinterpret_cast<EpilogueScaleType<epilogue_type> *>(temp_scale);
            auto * temp_col_sum_data = reinterpret_cast<int32_t *>(temp_col_sum);
            auto * temp_bias_data    = reinterpret_cast<EpilogueBiasType<epilogue_type> *>(temp_bias);

            // epilogue
            for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                    float out_val = (float) (accumulator[mi_idx * nb + ni_idx]);
                    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                        auto bias_val                     = bias ? temp_bias_data[ni_idx] : 0;
                        out_val                           = out_val + bias_val;
                        out_val                           = std::max(out_val, min_f);
                        out_val                           = std::min(out_val, max_f);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD) {
                        auto bias_val                     = bias ? temp_bias_data[ni_idx] : 0;
                        out_val                           = out_val + bias_val;
                        auto rhs_val                      = (float) (output_temp[mi_idx * nb + ni_idx]);
                        out_val                           = out_val + rhs_val;
                        out_val                           = std::max(out_val, min_f);
                        out_val                           = std::min(out_val, max_f);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);

                    } else {
                        throw std::invalid_argument("epilogue not implemented " + std::to_string(epilogue_type));
                    }
                }
            }

            auto * out_blk = out_ptr + out_stride[1] * nc * src_nb_count;
            for (int64_t mi_idx = 0; mi_idx < src_mb_count; mi_idx++, out_blk += out_stride[0]) {
                for (int64_t ni_idx = 0; ni_idx < src_nb_count; ni_idx++) {
                    if (mi_idx * src_mb < valid_m && ni_idx * src_nb < valid_n) {
                        auto * dst_blk = out_blk + ni_idx * out_stride[1];
                        auto * src_blk = output_temp + (mi_idx * src_mb * nb + ni_idx * src_nb);
                        for (int64_t mb_idx = 0; mb_idx < src_mb;
                             mb_idx++, dst_blk += src_nb * sizeof(out_type), src_blk += nb) {
                            spe_memcpy(dst_blk, src_blk, src_nb * sizeof(out_type));
                        }
                    }
                }
            }
        }
    }
}

spe_mmt4d_repack_function_def get_spe_mmt4d_repack_function(const uint64_t         march,
                                                            const std::type_info & lhs_type,
                                                            const std::type_info & rhs_type,
                                                            const std::type_info & out_type,
                                                            std::array<int, 3>     kernel_block,
                                                            size_t                 epilogue_type) {
    static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, size_t,
                                        spe_mmt4d_repack_function_def>>
        func_table = {
            {
             { typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  { 16, 32, 8 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  spe_mmt4d_repack<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8,
                                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
             { typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  typeid(_spe_fp16_),
                  { 16, 32, 8 },
                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD,
                  spe_mmt4d_repack<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8,
                                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD> },
             }
    };
    for (const auto & [lhs_type_def, rhs_type_def, out_type_def, kernel_block_def, epilogue_type_def, func_def] :
         func_table) {
        if (lhs_type_def == std::type_index(lhs_type) && rhs_type_def == std::type_index(rhs_type) &&
            out_type_def == std::type_index(out_type) && kernel_block_def[0] == kernel_block[0] &&
            kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
            epilogue_type_def == epilogue_type) {
            return func_def;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
