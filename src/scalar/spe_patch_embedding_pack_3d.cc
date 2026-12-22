// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

// [H, W, C] -> [mc, kc, mb, kb] patch embedding pack kernel for 3D input.
namespace mlir::speir::spekernel::scalar {

template <size_t in_element_bytes,
          size_t out_element_bytes,
          size_t mb,
          size_t nb,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w>
void spe_patch_embedding_pack_3d(
    void *                         in,
    int64_t                        in_offset,
    const std::array<int64_t, 3> & in_stride,
    void *                         out,
    int64_t                        out_offset,
    const std::array<int64_t, 4> & out_stride,
    const int64_t *                input_shape,
    const int64_t *                output_shape,
    int64_t                        mc_start,
    int64_t                        mc_count,
    int64_t                        token_total,
    void *                         pad_raw
) {
    constexpr int64_t pad_left   = 0;
    constexpr int64_t pad_right  = 0;
    constexpr int64_t pad_top    = 0;
    constexpr int64_t pad_bottom = 0;
    constexpr int64_t kb         = nb;

    using in_type          = typename type_selector<in_element_bytes>::type;
    using out_type         = typename type_selector<out_element_bytes>::type;
    auto * input_ptr       = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_ptr      = reinterpret_cast<int8_t *>(out) + out_offset;
    auto   padding_value   = (reinterpret_cast<const out_type *>(pad_raw))[0];
    const int64_t input_h  = input_shape[0];
    const int64_t input_w  = input_shape[1];
    const int64_t channels = input_shape[2];
    const int64_t kc       = output_shape[1];
    const int64_t patch_k  = kernel_h * kernel_w * channels;

    const int64_t effective_kh      = (kernel_h - 1) * dilation_h + 1;
    const int64_t effective_kw      = (kernel_w - 1) * dilation_w + 1;
    const int64_t patch_grid_w      = (input_w + pad_left + pad_right - effective_kw) / stride_w + 1;
    const int64_t patch_grid_h      = (input_h + pad_top + pad_bottom - effective_kh) / stride_h + 1;
    const int64_t valid_token_total =
        token_total < patch_grid_h * patch_grid_w ? token_total : patch_grid_h * patch_grid_w;
    const int64_t token_begin       = mc_start * mb;
    const int64_t requested_end     = token_begin + mc_count * mb;
    const int64_t token_end         = requested_end < valid_token_total ? requested_end : valid_token_total;

    int64_t local_mc = 0;
    for (int64_t token_block_start = token_begin; token_block_start < requested_end;
         token_block_start += mb, ++local_mc) {
        for (int64_t mb_i = 0; mb_i < static_cast<int64_t>(mb); ++mb_i) {
            const int64_t token_index = token_block_start + mb_i;
            auto * packed_token = output_ptr + local_mc * out_stride[0] + mb_i * out_stride[2];

            if (token_index >= token_end) {
                for (int64_t kc_i = 0; kc_i < kc; ++kc_i) {
                    auto * packed_k_tile = reinterpret_cast<out_type *>(packed_token + kc_i * out_stride[1]);
                    for (int64_t kb_i = 0; kb_i < kb; ++kb_i) {
                        packed_k_tile[kb_i] = padding_value;
                    }
                }
                continue;
            }

            const int64_t patch_y = token_index / patch_grid_w;
            const int64_t patch_x = token_index % patch_grid_w;
            const int64_t base_y  = patch_y * stride_h - pad_top;
            const int64_t base_x  = patch_x * stride_w - pad_left;

            for (int64_t kc_i = 0; kc_i < kc; ++kc_i) {
                auto * packed_k_tile = reinterpret_cast<out_type *>(packed_token + kc_i * out_stride[1]);
                for (int64_t kb_i = 0; kb_i < kb; ++kb_i) {
                    const int64_t k = kc_i * kb + kb_i;
                    if (k >= patch_k) {
                        packed_k_tile[kb_i] = padding_value;
                        continue;
                    }

                    const int64_t kernel_area = kernel_w * channels;
                    const int64_t kernel_y    = k / kernel_area;
                    const int64_t kernel_xc   = k % kernel_area;
                    const int64_t kernel_x    = kernel_xc / channels;
                    const int64_t channel     = kernel_xc % channels;
                    const int64_t input_y     = base_y + kernel_y * dilation_h;
                    const int64_t input_x     = base_x + kernel_x * dilation_w;

                    if (input_y < 0 || input_y >= input_h || input_x < 0 || input_x >= input_w) {
                        packed_k_tile[kb_i] = padding_value;
                    } else {
                        auto * input_element = input_ptr + input_y * in_stride[0] + input_x * in_stride[1] +
                                               channel * in_stride[2];
                        packed_k_tile[kb_i] = static_cast<out_type>(*reinterpret_cast<const in_type *>(input_element));
                    }
                }
            }
        }
    }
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
    (void) march;
    static const std::vector<
        std::tuple<size_t, size_t, size_t, size_t, const std::array<int, 2>, const std::array<int, 2>,
                   const std::array<int, 2>, const std::array<int, 4>, spe_patch_embedding_pack_3d_function_def>>
        func_table = {
            // ViT patch embedding: NHWC tile pack, kernel=16x16, stride=16x16.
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
        if (in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def && mb == mb_def &&
            nb == nb_def && expand_kernel_shape_def[0] == expand_kernel_shape[0] &&
            expand_kernel_shape_def[1] == expand_kernel_shape[1] && format_strides_def[0] == format_strides[0] &&
            format_strides_def[1] == format_strides[1] && format_dilations_def[0] == format_dilations[0] &&
            format_dilations_def[1] == format_dilations[1] && expand_pad_def[0] == expand_pad[0] &&
            expand_pad_def[1] == expand_pad[1] && expand_pad_def[2] == expand_pad[2] &&
            expand_pad_def[3] == expand_pad[3]) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
