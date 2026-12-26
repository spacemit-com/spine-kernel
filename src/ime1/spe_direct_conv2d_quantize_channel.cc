// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime1 {

SPE_DIRECT_V2_TEMPLATE
typename spe_direct_signature<A, B, C>::direct::type spe_direct_conv2d_quantize_v2(SPE_DIRECT_V2_ARGS) {
    using Block = typename spe_quantized_block<A::logical_tile_r, B::logical_tile_r, A::logical_tile_c>::type;
    spe_direct_conv2d_quantize_channel<int8_t, int8_t, typename C::raw_elem_t, Block, slide_h, kernel_h, kernel_w,
                                       stride_h, stride_w, dilation_h, dilation_w, epilogue_type>(
        const_cast<int8_t *>(feature.data()), 0, feature_stride, const_cast<int8_t *>(weight.data()), 0, weight_stride,
        out.data(), 0, out_stride, b, h, m, n, k, m_start, n_start, epilogue);
}

spe_direct_conv2d_function_def get_spe_direct_conv2d_quantize_function_v2(uint64_t                   march,
                                                                          std::type_index            operands,
                                                                          int                        slide_h,
                                                                          const std::array<int, 2> & kernel_shape,
                                                                          const std::array<int, 2> & strides,
                                                                          const std::array<int, 2> & dilations,
                                                                          size_t                     epilogue) {
    SpineArchInfoDef info{};
    info.value = march;
    if (!(info.fields.core_ext_info.fields.ime & SPE_ARCH_IME1)) {
        return nullptr;
    }
    static const detail::DirectEntry entries[] = {
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 5, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 7, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 1, 11, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 3, 3, 2),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 5, 5, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n16k8, 1, 7, 7, 2),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m8n8k8, 2, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n4k8, 1, 3, 3, 1),
        SPE_DIRECT_OUTPUTS(spe_kernel_block_m16n8k8, 1, 3, 3, 1),
        SPE_DIRECT_INT8(_spe_fp16_, spe_kernel_block_m8n16k8, 1, 3, 3, 1, 1,
                        EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT),
    };
    return detail::select_direct(entries, operands, slide_h, kernel_shape, strides, dilations, epilogue);
}
}  // namespace mlir::speir::spekernel::ime1
