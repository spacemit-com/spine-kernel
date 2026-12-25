// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

template <bool kRequant>
void spe_direct_conv2d_quantize_channel_1xn_m16n32k16(void *                         feature,
                                                      int64_t                        feature_offset,
                                                      const std::array<int64_t, 4> & feature_stride,
                                                      void *                         weight,
                                                      int64_t                        weight_offset,
                                                      const std::array<int64_t, 4> & weight_stride,
                                                      void *                         out,
                                                      int64_t                        out_offset,
                                                      const std::array<int64_t, 3> & out_stride,
                                                      int64_t                        b,
                                                      int64_t                        h,
                                                      int64_t                        m,
                                                      int64_t                        n,
                                                      int64_t                        k,
                                                      int64_t                        m_start,
                                                      int64_t                        n_start,
                                                      void *                         epilogue,
                                                      int64_t                        kernel_w);

spe_direct_conv2d_quantize_channel_function_def get_spe_direct_conv2d_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_dtype,
    const std::type_info & weight_dtype,
    const std::type_info & out_dtype,
    std::array<int, 3>     kernel_block,
    int                    slide_h,
    std::array<int, 2>     kernel_shape,
    std::array<int, 2>     strides,
    std::array<int, 2>     dilations,
    size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    // Generalized 1xKW (kw >= 2, stride=1, dilation=1, m16n32k16) for both DEQUANT and REQUANT.
    if (std::type_index(in_dtype) == std::type_index(typeid(int8_t)) &&
        std::type_index(weight_dtype) == std::type_index(typeid(int8_t)) &&
        kernel_block == std::array<int, 3>{ spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb,
                                            spe_kernel_block_m16n32k16::kb } &&
        slide_h == 1 && kernel_shape[0] == 1 && kernel_shape[1] >= 2 && strides == std::array<int, 2>{ 1, 1 } &&
        dilations == std::array<int, 2>{ 1, 1 }) {
        const int64_t kw = kernel_shape[1];
        if (std::type_index(out_dtype) == std::type_index(typeid(float)) &&
            epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
            return [kw](void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride,
                        void * weight, int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out,
                        int64_t out_offset, const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m,
                        int64_t n, int64_t k, int64_t m_start, int64_t n_start, void * epilogue) {
                spe_direct_conv2d_quantize_channel_1xn_m16n32k16<false>(
                    feature, feature_offset, feature_stride, weight, weight_offset, weight_stride, out, out_offset,
                    out_stride, b, h, m, n, k, m_start, n_start, epilogue, kw);
            };
        }
        if (std::type_index(out_dtype) == std::type_index(typeid(int8_t)) &&
            epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
            return [kw](void * feature, int64_t feature_offset, const std::array<int64_t, 4> & feature_stride,
                        void * weight, int64_t weight_offset, const std::array<int64_t, 4> & weight_stride, void * out,
                        int64_t out_offset, const std::array<int64_t, 3> & out_stride, int64_t b, int64_t h, int64_t m,
                        int64_t n, int64_t k, int64_t m_start, int64_t n_start, void * epilogue) {
                spe_direct_conv2d_quantize_channel_1xn_m16n32k16<true>(
                    feature, feature_offset, feature_stride, weight, weight_offset, weight_stride, out, out_offset,
                    out_stride, b, h, m, n, k, m_start, n_start, epilogue, kw);
            };
        }
    }

    struct direct_conv2d_quantize_channel_dispatch_entry_t {
        std::type_index                                 in_dtype;
        std::type_index                                 weight_dtype;
        std::type_index                                 out_dtype;
        std::array<int, 3>                              kernel_block;
        int                                             slide_h;
        std::array<int, 2>                              kernel_shape;
        std::array<int, 2>                              strides;
        std::array<int, 2>                              dilations;
        size_t                                          epilogue_type;
        spe_direct_conv2d_quantize_channel_function_def func;
    };

    // clang-format off
    static const std::vector<direct_conv2d_quantize_channel_dispatch_entry_t> func_table = {
        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
            { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
            1,
            { 7, 7 },
            { 2, 2 },
            { 1, 1 },
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
            spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 7, 7, 2, 2, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
        // TODO
        // { typeid(int8_t), typeid(int8_t), typeid(float),
        //   { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
        //   1, { 7, 7 }, { 2, 2 }, { 1, 1 },
        //   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
        //   spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m16n32k16,
        //                                      1, 7, 7, 2, 2, 1, 1,
        //                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
            { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
            1,
            { 5, 5 },
            { 1, 1 },
            { 1, 1 },
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
            spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 5, 5, 1, 1, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
            { spe_kernel_block_m8n32k16::mb, spe_kernel_block_m8n32k16::nb, spe_kernel_block_m8n32k16::kb },
            2,
            { 3, 3 },
            { 1, 1 },
            { 1, 1 },
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
            spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m8n32k16, 2, 3, 3, 1, 1, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
        // TODO
        // { typeid(int8_t), typeid(int8_t), typeid(float),
        //   { spe_kernel_block_m8n32k16::mb, spe_kernel_block_m8n32k16::nb, spe_kernel_block_m8n32k16::kb },
        //   2, { 3, 3 }, { 1, 1 }, { 1, 1 },
        //   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
        //   spe_direct_conv2d_quantize_channel<int8_t, int8_t, float, spe_kernel_block_m8n32k16,
        //                                      2, 3, 3, 1, 1, 1, 1,
        //                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
            { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
            1,
            { 3, 3 },
            { 1, 1 },
            { 1, 1 },
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
            spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 3, 3, 1, 1, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(int8_t), typeid(int8_t), typeid(int8_t),
            { spe_kernel_block_m16n32k16::mb, spe_kernel_block_m16n32k16::nb, spe_kernel_block_m16n32k16::kb },
            1,
            { 3, 3 },
            { 2, 2 },
            { 1, 1 },
            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
            spe_direct_conv2d_quantize_channel<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, 1, 3, 3, 2, 2, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
    };
    // clang-format on

    for (const auto & entry : func_table) {
        if (entry.in_dtype == std::type_index(in_dtype) && entry.weight_dtype == std::type_index(weight_dtype) &&
            entry.out_dtype == std::type_index(out_dtype) && entry.kernel_block[0] == kernel_block[0] &&
            entry.kernel_block[1] == kernel_block[1] && entry.kernel_block[2] == kernel_block[2] &&
            entry.slide_h == slide_h && entry.kernel_shape[0] == kernel_shape[0] &&
            entry.kernel_shape[1] == kernel_shape[1] && entry.strides[0] == strides[0] &&
            entry.strides[1] == strides[1] && entry.dilations[0] == dilations[0] &&
            entry.dilations[1] == dilations[1] && entry.epilogue_type == epilogue_type) {
            return entry.func;
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::ime2
