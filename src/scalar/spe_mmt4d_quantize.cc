// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {
template <typename lhs_type,
          typename rhs_type,
          typename out_type,
          typename kernel_block,
          bool   blockwise_output,
          size_t epilogue_type>
void spe_mmt4d_quantize(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                        int64_t m,
                        int64_t n,
                        int64_t k,
                        int64_t m_start,
                        int64_t n_start,
                        void *  epilogue) {
    constexpr int64_t nb = kernel_block::nb;
    constexpr int64_t mb = kernel_block::mb;
    constexpr int64_t kb = kernel_block::kb;

    auto * epilogue_params = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);

    int64_t nci   = n_start / nb;
    int64_t mci   = m_start / mb;
    auto *  scale = reinterpret_cast<int8_t *>(epilogue_params->parameters.ReQuantAndDeQuant.scale) +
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

    [[maybe_unused]] int32_t activation_out_zero_point = epilogue_params->parameters.FuseActivationQuant.out_zero_point;
    [[maybe_unused]] float   activation_out_scale      = epilogue_params->parameters.FuseActivationQuant.out_scale;
    [[maybe_unused]] float   prelu_alpha               = epilogue_params->parameters.PReLU.alpha;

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

    int32_t  accumulator[mb * nb];
    out_type output_temp[mb * nb];
    int64_t  valid_m, valid_n;
    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, mc += 1, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0],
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
            memset(accumulator, 0, sizeof(int32_t) * mb * nb);
            for (int64_t ki = 0; ki < kc; ki++, temp_rhs_data += (nb * kb), temp_lhs_data += (mb * kb)) {
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++) {
                    for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                        for (int64_t ki_idx = 0; ki_idx < kb; ki_idx++) {
                            int32_t rhs_val = temp_rhs_data[ni_idx * kb + ki_idx];
                            int32_t lhs_val = temp_lhs_data[mi_idx * kb + ki_idx];
                            accumulator[mi_idx * nb + ni_idx] += lhs_val * rhs_val;
                        }
                    }
                }
            }

            if constexpr (AnyBitSet<epilogue_type, static_cast<size_t>(spe_epilogue_type::InplaceADD)>::value) {
                if constexpr (blockwise_output) {
                    auto * temp_out = out_ptr + out_stride[1] * nc;
                    for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++, temp_out += nb * sizeof(out_type)) {
                        auto * out_data = reinterpret_cast<out_type *>(temp_out);
                        for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                            output_temp[mi_idx * nb + ni_idx] = out_data[ni_idx];
                        }
                    }
                } else {
                    auto * temp_out = out_ptr + nc * nb * sizeof(out_type);
                    for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++, temp_out += out_stride[1]) {
                        auto * out_data = reinterpret_cast<out_type *>(temp_out);
                        for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                            output_temp[mi_idx * nb + ni_idx] = out_data[ni_idx];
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
                    if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
                        auto scale_val   = temp_scale_data[ni_idx];
                        auto col_sum_val = temp_col_sum_data[ni_idx];
                        auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;
                        auto row_sum_val = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                        out_val          = (out_val + col_sum_val + row_sum_val) * scale_val + bias_val;
                        out_val          = std::nearbyintf(out_val);
                        auto out_val_i32 = static_cast<int32_t>(out_val) + zero_point;
                        out_val_i32      = std::max(out_val_i32, min_i);
                        out_val_i32      = std::min(out_val_i32, max_i);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val_i32);
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT) {
                        auto scale_val   = temp_scale_data[ni_idx];
                        auto col_sum_val = temp_col_sum_data[ni_idx];
                        auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;
                        auto row_sum_val = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                        out_val          = (out_val + col_sum_val + row_sum_val) * scale_val + bias_val;
                        out_val          = out_val > 0.0f ? out_val : prelu_alpha * out_val;
                        out_val          = std::max(out_val, min_f);
                        out_val          = std::min(out_val, max_f);
                        out_val          = std::nearbyintf(out_val * activation_out_scale);
                        auto out_val_i32 = static_cast<int32_t>(out_val) + activation_out_zero_point;
                        out_val_i32      = std::max(out_val_i32, static_cast<int32_t>(numeric_min));
                        out_val_i32      = std::min(out_val_i32, static_cast<int32_t>(numeric_max));
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val_i32);
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT) {
                        auto scale_val   = temp_scale_data[ni_idx];
                        auto col_sum_val = temp_col_sum_data[ni_idx];
                        auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;
                        auto row_sum_val = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                        out_val          = (out_val + col_sum_val + row_sum_val) * scale_val + bias_val;
                        // Apply Swish activation: x * sigmoid(x)
                        out_val          = out_val * (1.0f / (1.0f + std::exp(-out_val)));
                        // Requantize
                        out_val          = out_val * out_scale + out_zero_point;
                        out_val          = std::nearbyintf(out_val);
                        auto out_val_i32 = static_cast<int32_t>(out_val);
                        out_val_i32      = std::max(out_val_i32, min_i);
                        out_val_i32      = std::min(out_val_i32, max_i);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val_i32);
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT) {
                        auto scale_val = temp_scale_data[ni_idx];
                        auto bias_val  = bias ? temp_bias_data[ni_idx] : _spe_fp16_(0.f);
                        out_val        = out_val * static_cast<float>(scale_val);

#if defined(__riscv) && defined(__riscv_zfh)
                        _spe_fp16_ out_val_f16            = (_spe_fp16_) out_val + bias_val;
                        out_val_f16                       = (_spe_fp16_) std::nearbyintf((float) out_val_f16);
                        out_val_f16                       = std::max(out_val_f16, (_spe_fp16_) min_i);
                        out_val_f16                       = std::min(out_val_f16, (_spe_fp16_) max_i);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val_f16);
#else
                        out_val                           = out_val + (float) bias_val;
                        out_val                           = std::nearbyintf(out_val);
                        out_val                           = std::max(out_val, (float) min_i);
                        out_val                           = std::min(out_val, (float) max_i);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);
#endif
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT) {
                        auto scale_val = temp_scale_data[ni_idx];
                        auto bias_val  = bias ? temp_bias_data[ni_idx] : _spe_fp16_(0.f);
                        out_val        = out_val * static_cast<float>(scale_val);
#if defined(__riscv) && defined(__riscv_zfh)
                        _spe_fp16_ out_val_f16            = (_spe_fp16_) out_val + bias_val;
                        out_val_f16                       = std::max(out_val_f16, (_spe_fp16_) min_f);
                        out_val_f16                       = std::min(out_val_f16, (_spe_fp16_) max_f);
                        auto rhs_val                      = (_spe_fp16_) (output_temp[mi_idx * nb + ni_idx]);
                        rhs_val                           = (_spe_fp16_) ((rhs_val - rhs_zero_point) * rhs_scale);
                        out_val_f16                       = out_val_f16 + rhs_val;
                        out_val_f16                       = (_spe_fp16_) (out_val_f16 * out_scale + out_zero_point);
                        out_val_f16                       = (_spe_fp16_) std::nearbyintf((float) out_val_f16);
                        out_val_f16                       = std::max(out_val_f16, (_spe_fp16_) numeric_min);
                        out_val_f16                       = std::min(out_val_f16, (_spe_fp16_) numeric_max);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val_f16);
#else
                        out_val                           = out_val + (float) bias_val;
                        out_val                           = std::max(out_val, min_f);
                        out_val                           = std::min(out_val, max_f);
                        auto rhs_val                      = (float) (output_temp[mi_idx * nb + ni_idx]);
                        rhs_val                           = (rhs_val - rhs_zero_point) * rhs_scale;
                        out_val                           = out_val + rhs_val;
                        out_val                           = out_val * out_scale + out_zero_point;
                        out_val                           = std::nearbyintf(out_val);
                        out_val                           = std::max(out_val, (float) numeric_min);
                        out_val                           = std::min(out_val, (float) numeric_max);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);
#endif
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
                        auto scale_val   = temp_scale_data[ni_idx];
                        auto col_sum_val = temp_col_sum_data[ni_idx];
                        auto row_sum_val = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                        auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;
                        out_val          = (out_val + col_sum_val + row_sum_val) * scale_val + bias_val;
                        out_val          = std::max(out_val, min_f);
                        out_val          = std::min(out_val, max_f);
                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);
                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT) {
                        auto scale_val   = temp_scale_data[ni_idx];
                        auto col_sum_val = temp_col_sum_data[ni_idx];
                        auto bias_val    = bias ? temp_bias_data[ni_idx] : 0;
                        auto row_sum_val = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                        out_val          = (out_val + col_sum_val + row_sum_val) * scale_val + bias_val;
                        out_val          = std::max(out_val, min_f);
                        out_val          = std::min(out_val, max_f);
                        auto rhs_val     = (float) (output_temp[mi_idx * nb + ni_idx]);
                        rhs_val          = (rhs_val - rhs_zero_point) * rhs_scale;
                        out_val          = out_val + rhs_val;
                        out_val          = out_val * out_scale + out_zero_point;
                        out_val          = std::nearbyintf(out_val);
                        out_val          = std::max(out_val, (float) numeric_min);
                        out_val          = std::min(out_val, (float) numeric_max);

                        output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(out_val);

                    } else if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                        if constexpr (std::is_same_v<out_type, _spe_fp16_>) {
                            auto col_sum_val                  = temp_col_sum_data[ni_idx];
                            auto row_sum_val                  = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                            output_temp[mi_idx * nb + ni_idx] = static_cast<out_type>(
                                static_cast<float>((accumulator[mi_idx * nb + ni_idx] + col_sum_val + row_sum_val)));
                        } else {
                            auto col_sum_val = temp_col_sum_data[ni_idx];
                            auto row_sum_val = rows_sum ? ((int32_t *) temp_rows_sum)[mi_idx] : 0;
                            output_temp[mi_idx * nb + ni_idx] =
                                static_cast<out_type>(accumulator[mi_idx * nb + ni_idx] + col_sum_val + row_sum_val);
                        }
                    } else {
                        throw std::invalid_argument("epilogue not implemented " + std::to_string(epilogue_type));
                    }
                }
            }

            if constexpr (blockwise_output) {
                auto * temp_out = out_ptr + out_stride[1] * nc;
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++, temp_out += nb * sizeof(out_type)) {
                    auto * out_data = reinterpret_cast<out_type *>(temp_out);
                    for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                        out_data[ni_idx] = output_temp[mi_idx * nb + ni_idx];
                    }
                }
            } else {
                auto * temp_out = out_ptr + nc * nb * sizeof(out_type);
                for (int64_t mi_idx = 0; mi_idx < valid_m; mi_idx++, temp_out += out_stride[1]) {
                    auto * out_data = reinterpret_cast<out_type *>(temp_out);
                    for (int64_t ni_idx = 0; ni_idx < valid_n; ni_idx++) {
                        out_data[ni_idx] = output_temp[mi_idx * nb + ni_idx];
                    }
                }
            }
        }
    }
}

template <>
void spe_mmt4d_quantize<int4x2_t,
                        int4x2_t,
                        int4x2_t,
                        spe_kernel_block_m16n16k32,
                        false,
                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, lhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, out, 2),
                                                                   int64_t m,
                                                                   int64_t n,
                                                                   int64_t k,
                                                                   int64_t m_start,
                                                                   int64_t n_start,
                                                                   void *  epilogue);

template <>
void spe_mmt4d_quantize<uint4x2_t,
                        int4x2_t,
                        uint4x2_t,
                        spe_kernel_block_m16n16k32,
                        false,
                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, lhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, out, 2),
                                                                   int64_t m,
                                                                   int64_t n,
                                                                   int64_t k,
                                                                   int64_t m_start,
                                                                   int64_t n_start,
                                                                   void *  epilogue);

template <>
void spe_mmt4d_quantize<int4x2_t,
                        int4x2_t,
                        int4x2_t,
                        spe_kernel_block_m32n32k32,
                        false,
                        EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, lhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, out, 2),
                                                                      int64_t m,
                                                                      int64_t n,
                                                                      int64_t k,
                                                                      int64_t m_start,
                                                                      int64_t n_start,
                                                                      void *  epilogue);

template <>
void spe_mmt4d_quantize<int8_t,
                        int4x2_t,
                        int8_t,
                        spe_kernel_block_m16n32k16,
                        false,
                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, lhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                   MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                                   int64_t m,
                                                                   int64_t n,
                                                                   int64_t k,
                                                                   int64_t m_start,
                                                                   int64_t n_start,
                                                                   void *  epilogue);

template <>
void spe_mmt4d_quantize<uint4x2_t,
                        int4x2_t,
                        uint4x2_t,
                        spe_kernel_block_m32n32k32,
                        false,
                        EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, lhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(int4x2_t, rhs, 2),
                                                                      MEMREF_ARGDEF_STRIDEN_CXX(uint4x2_t, out, 2),
                                                                      int64_t m,
                                                                      int64_t n,
                                                                      int64_t k,
                                                                      int64_t m_start,
                                                                      int64_t n_start,
                                                                      void *  epilogue);

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function(const uint64_t         march,
                                                                const std::type_info & lhs_type,
                                                                const std::type_info & rhs_type,
                                                                const std::type_info & out_type,
                                                                std::array<int, 3>     kernel_block,
                                                                bool                   blockwise_output,
                                                                size_t                 epilogue_type) {
    struct spe_mmt4d_quantize_dispatch_entry_t {
        std::type_index                 lhs_type;
        std::type_index                 rhs_type;
        std::type_index                 out_type;
        std::array<int, 3>              kernel_block;
        bool                            blockwise_output;
        size_t                          epilogue_type;
        spe_mmt4d_quantize_function_def func;
    };

    // clang-format off
    static const std::vector<spe_mmt4d_quantize_dispatch_entry_t> func_table = {
        { typeid(int4x2_t), typeid(int4x2_t), typeid(int4x2_t),
          { 16, 16, 32 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int4x2_t, int4x2_t, int4x2_t, spe_kernel_block_m16n16k32, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint4x2_t), typeid(int4x2_t), typeid(uint4x2_t),
          { 16, 16, 32 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint4x2_t, int4x2_t, uint4x2_t, spe_kernel_block_m16n16k32, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int4x2_t), typeid(int8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int4x2_t, int8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int4x2_t), typeid(int4x2_t), typeid(int4x2_t),
          { 32, 32, 32 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int4x2_t, int4x2_t, int4x2_t, spe_kernel_block_m32n32k32, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint4x2_t), typeid(int4x2_t), typeid(uint4x2_t),
          { 32, 32, 32 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint4x2_t, int4x2_t, uint4x2_t, spe_kernel_block_m32n32k32, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        // ime1_dequant
        { typeid(int8_t), typeid(int8_t), typeid(float),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, float, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

        { typeid(uint8_t), typeid(uint8_t), typeid(float),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          spe_mmt4d_quantize<uint8_t, uint8_t, float, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

        // hp_requant
        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 4, 16, 8 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m4n16k8, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 16, 8, 8 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n8k8, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },

        // ime1_requant
        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 8, 8, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n8k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
          { 8, 8, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m8n8k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 8, 8, 8 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n8k8, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m8n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int32_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_NONE,
          spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m8n16k8, false,
                            EPILOGUE_TYPE_NONE> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 16, 8, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n8k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
          { 16, 8, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m16n8k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 4, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m4n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
          { 4, 16, 8 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m4n16k8, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        // ime2_requant
        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT> },

        { typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        // ime2_requant_hp
        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 32, 32, 16 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
          { 32, 32, 16 },
          false,
          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false,
                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_),
          { 32, 32, 32 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m32n32k32, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int32_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_NONE,
          spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n32k16, false,
                            EPILOGUE_TYPE_NONE> },

        { typeid(int8_t), typeid(int8_t), typeid(int32_t),
          { 8, 16, 8 },
          false,
          EPILOGUE_TYPE_NONE,
          spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m8n16k8, false,
                            EPILOGUE_TYPE_NONE> },

        { typeid(int8_t), typeid(int8_t), typeid(int32_t),
          { 16, 8, 8 },
          false,
          EPILOGUE_TYPE_NONE,
          spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n8k8, false,
                            EPILOGUE_TYPE_NONE> },

        { typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_),
          { 32, 32, 16 },
          false,
          EPILOGUE_TYPE_NONE,
          spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m32n32k16, false,
                             EPILOGUE_TYPE_NONE> },

        // ime2_dequant
        { typeid(int8_t), typeid(int8_t), typeid(float),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, float, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
          spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },
    };

    // clang-format on
    const std::type_index lhs_type_index(lhs_type);
    const std::type_index rhs_type_index(rhs_type);
    const std::type_index out_type_index(out_type);

    for (const auto & entry : func_table) {
        if (entry.lhs_type == lhs_type_index && entry.rhs_type == rhs_type_index && entry.out_type == out_type_index &&
            entry.kernel_block == kernel_block && entry.blockwise_output == blockwise_output &&
            entry.epilogue_type == epilogue_type) {
            return entry.func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
