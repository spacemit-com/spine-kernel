// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_patch_embedding_pack_3d_inner_kernel.h"

#include <cassert>

namespace mlir::speir::spekernel::ime2 {

template <typename data_type>
SPINE_FORCE_INLINE bool can_use_patch_embedding_640x640_c4_fast_path(
    const std::array<int64_t, 3> & in_stride,
    const int64_t *                input_shape,
    const int64_t *                output_shape,
    int64_t                        mc_start,
    int64_t                        mc_count,
    int64_t                        token_total
) {
    constexpr int64_t input_h     = 640;
    constexpr int64_t input_w     = 640;
    constexpr int64_t channels    = 4;
    constexpr int64_t token_count = 1600;
    constexpr int64_t mc_total    = token_count / 16;

    return input_shape[0] == input_h && input_shape[1] == input_w && input_shape[2] == channels &&
           output_shape[0] == mc_total && token_total == token_count && mc_start >= 0 && mc_count >= 0 &&
           mc_start + mc_count <= mc_total && in_stride[2] == static_cast<int64_t>(sizeof(data_type)) &&
           in_stride[1] == channels * static_cast<int64_t>(sizeof(data_type));
}

// fp16 Patch Embedding: NHWC C=4, kernel=16x16, stride=16x16, mb=16, kb=8.
template <>
void spe_patch_embedding_pack_3d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 16, 16, 16, 16, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, in, 3),
    MEMREF_ARGDEF_STRIDEN_CXX(_spe_fp16_, out, 4),
    const int64_t * input_shape,
    const int64_t * output_shape,
    int64_t         mc_start,
    int64_t         mc_count,
    int64_t         token_total,
    void *          pad_raw
) {
    constexpr int64_t mb       = 16;
    constexpr int64_t kb       = 8;
    constexpr int64_t kernel_h = 16;
    constexpr int64_t kernel_w = 16;
    constexpr int64_t stride_h = 16;
    constexpr int64_t stride_w = 16;

    assert(output_shape[1] == (kernel_h * kernel_w * input_shape[2] + kb - 1) / kb);
    assert(out_stride[2] == static_cast<int64_t>(kb * sizeof(_spe_fp16_)));

    if (!can_use_patch_embedding_640x640_c4_fast_path<_spe_fp16_>(in_stride, input_shape, output_shape, mc_start,
                                                                  mc_count, token_total)) {
        spe_patch16_pack_fallback<_spe_fp16_, mb, kb, kernel_h, kernel_w, stride_h, stride_w>(
            in, in_offset, in_stride, out, out_offset, out_stride, input_shape, output_shape, mc_start, mc_count,
            token_total, pad_raw);
        return;
    }

    auto * input_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto * output_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    spe_patch_embedding_pack_3d_f16_m16k8_fast_path_ime2(input_ptr, output_ptr, in_stride, out_stride, mc_start,
                                                              mc_count);
}

// int8 Patch Embedding: NHWC C=4, kernel=16x16, stride=16x16, mb=16, kb=16.
template <>
void spe_patch_embedding_pack_3d<sizeof(int8_t), sizeof(int8_t), 16, 16, 16, 16, 16, 16, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 3),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 4),
    const int64_t * input_shape,
    const int64_t * output_shape,
    int64_t         mc_start,
    int64_t         mc_count,
    int64_t         token_total,
    void *          pad_raw
) {
    constexpr int64_t mb       = 16;
    constexpr int64_t kb       = 16;
    constexpr int64_t kernel_h = 16;
    constexpr int64_t kernel_w = 16;
    constexpr int64_t stride_h = 16;
    constexpr int64_t stride_w = 16;

    assert(output_shape[1] == (kernel_h * kernel_w * input_shape[2] + kb - 1) / kb);
    assert(out_stride[2] == static_cast<int64_t>(kb * sizeof(int8_t)));

    if (!can_use_patch_embedding_640x640_c4_fast_path<int8_t>(in_stride, input_shape, output_shape, mc_start, mc_count,
                                                              token_total)) {
        spe_patch16_pack_fallback<int8_t, mb, kb, kernel_h, kernel_w, stride_h, stride_w>(
            in, in_offset, in_stride, out, out_offset, out_stride, input_shape, output_shape, mc_start, mc_count,
            token_total, pad_raw);
        return;
    }

    auto * input_ptr  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto * output_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    spe_patch_embedding_pack_3d_s8_m16k16_fast_path_ime2(input_ptr, output_ptr, in_stride, out_stride, mc_start,
                                                              mc_count);
}

spe_patch_embedding_pack_3d_function_def get_spe_patch_embedding_pack_3d_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             nb,
    const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides,
    const std::array<int, 2> format_dilations,
    const std::array<int, 4> expand_pad
) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<
            std::tuple<size_t, size_t, size_t, size_t, const std::array<int, 2>, const std::array<int, 2>,
                       const std::array<int, 2>, const std::array<int, 4>, spe_patch_embedding_pack_3d_function_def>>
            func_table = {
                // ViT patch embedding: NHWC C=4 tile pack fast path, kernel=16x16, stride=16x16.
                { sizeof(_spe_fp16_),
                  sizeof(_spe_fp16_),
                  16,
                  8,
                  { 16, 16 },
                  { 16, 16 },
                  { 1, 1 },
                  { 0, 0, 0, 0 },
                  spe_patch_embedding_pack_3d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 16, 16, 16, 16, 1, 1> },
                { sizeof(int8_t),
                  sizeof(int8_t),
                  16,
                  16,
                  { 16, 16 },
                  { 16, 16 },
                  { 1, 1 },
                  { 0, 0, 0, 0 },
                  spe_patch_embedding_pack_3d<sizeof(int8_t), sizeof(int8_t), 16, 16, 16, 16, 16, 16, 1, 1> },
        };

        for (const auto & [in_element_bytes_def, out_element_bytes_def, mb_def, nb_def, expand_kernel_shape_def,
                           format_strides_def, format_dilations_def, expand_pad_def, func] : func_table) {
            if (in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def &&
                mb == mb_def && nb == nb_def && expand_kernel_shape_def[0] == expand_kernel_shape[0] &&
                expand_kernel_shape_def[1] == expand_kernel_shape[1] && format_strides_def[0] == format_strides[0] &&
                format_strides_def[1] == format_strides[1] && format_dilations_def[0] == format_dilations[0] &&
                format_dilations_def[1] == format_dilations[1] && expand_pad_def[0] == expand_pad[0] &&
                expand_pad_def[1] == expand_pad[1] && expand_pad_def[2] == expand_pad[2] &&
                expand_pad_def[3] == expand_pad[3]) {
                return func;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
