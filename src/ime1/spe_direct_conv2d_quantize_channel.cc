// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime1 {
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
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME1) {
        using dispatch_entry_t =
            std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>, int, std::array<int, 2>,
                       std::array<int, 2>, std::array<int, 2>, size_t, spe_direct_conv2d_quantize_channel_function_def>;
#define SPE_IME1_DIRECT_CONV_ENTRY(OUT_T, BLOCK, SLIDE_H, KH, KW, SH, SW, EPI)                               \
    {                                                                                                        \
        typeid(int8_t),                                                                                      \
        typeid(int8_t),                                                                                      \
        typeid(OUT_T),                                                                                       \
        { BLOCK::mb, BLOCK::nb, BLOCK::kb },                                                                 \
        SLIDE_H,                                                                                             \
        { KH, KW },                                                                                          \
        { SH, SW },                                                                                          \
        { 1, 1 },                                                                                            \
        EPI,                                                                                                 \
        spe_direct_conv2d_quantize_channel<int8_t, int8_t, OUT_T, BLOCK, SLIDE_H, KH, KW, SH, SW, 1, 1, EPI> \
}
#define SPE_IME1_DIRECT_CONV_TRIPLE(BLOCK, SLIDE_H, KH, KW, SH, SW)                                                   \
    SPE_IME1_DIRECT_CONV_ENTRY(int8_t, BLOCK, SLIDE_H, KH, KW, SH, SW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),    \
        SPE_IME1_DIRECT_CONV_ENTRY(float, BLOCK, SLIDE_H, KH, KW, SH, SW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT), \
        SPE_IME1_DIRECT_CONV_ENTRY(_spe_fp16_, BLOCK, SLIDE_H, KH, KW, SH, SW,                                        \
                                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
        static const std::vector<dispatch_entry_t> func_table = {
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n16k8, 1, 1, 3, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n16k8, 1, 1, 5, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n16k8, 1, 1, 7, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n16k8, 1, 1, 11, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n8k8, 2, 3, 3, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m16n4k8, 1, 3, 3, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m16n8k8, 1, 3, 3, 1, 1),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n16k8, 1, 3, 3, 2, 2),
            SPE_IME1_DIRECT_CONV_TRIPLE(spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1),
            SPE_IME1_DIRECT_CONV_ENTRY(_spe_fp16_, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1,
                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT),
        };
#undef SPE_IME1_DIRECT_CONV_TRIPLE
#undef SPE_IME1_DIRECT_CONV_ENTRY
        for (const auto & [in_dtype_def, weight_dtype_def, out_dtype_def, kernel_block_def, slide_h_def,
                           kernel_shape_def, strides_def, dilations_def, epilogue_type_def, func_def] : func_table) {
            if (in_dtype_def == std::type_index(in_dtype) && weight_dtype_def == std::type_index(weight_dtype) &&
                out_dtype_def == std::type_index(out_dtype) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                slide_h_def == slide_h && kernel_shape_def[0] == kernel_shape[0] &&
                kernel_shape_def[1] == kernel_shape[1] && strides_def[0] == strides[0] &&
                strides_def[1] == strides[1] && dilations_def[0] == dilations[0] && dilations_def[1] == dilations[1] &&
                epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::ime1
