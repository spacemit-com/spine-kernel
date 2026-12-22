// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

#include <cassert>
#include <cstdint>

// Offset-driven [H, W, C] -> [mc, kc, mb, kb] patch embedding pack.
namespace mlir::speir::spekernel::scalar {

template <size_t in_element_bytes,
          size_t out_element_bytes,
          size_t mb,
          size_t kb,
          size_t channels,
          size_t kernel_h,
          size_t kernel_w,
          size_t dilation_h,
          size_t dilation_w>
void spe_patch_embedding_pack_3d_v2(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 3),
                                    MEMREF_ARGDEF_STRIDEN_CXX(uint32_t, token_offsets, 1),
                                    MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 4),
                                    int64_t token_count,
                                    void *  pad_raw) {
    using in_type  = typename type_selector<in_element_bytes>::type;
    using out_type = typename type_selector<out_element_bytes>::type;

    static_assert(mb > 0 && kb > 0 && channels > 0);
    static_assert(kernel_h > 0 && kernel_w > 0);
    static_assert(dilation_h > 0 && dilation_w > 0);
    assert(token_count >= 0);
    if (token_count == 0) {
        return;
    }

    assert(in != nullptr);
    assert(token_offsets != nullptr);
    assert(out != nullptr);
    assert(pad_raw != nullptr);
    assert(token_offsets_stride[0] >= static_cast<int64_t>(sizeof(uint32_t)));

    constexpr int64_t patch_k = kernel_h * kernel_w * channels;
    constexpr int64_t kc      = (patch_k + kb - 1) / kb;

    const auto *  input_base    = reinterpret_cast<const int8_t *>(in) + in_offset;
    const auto *  offsets_base  = reinterpret_cast<const int8_t *>(token_offsets) + token_offsets_offset;
    auto *        output_base   = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto    padding_value = *reinterpret_cast<const out_type *>(pad_raw);
    const int64_t block_count   = (token_count + static_cast<int64_t>(mb) - 1) / static_cast<int64_t>(mb);

    for (int64_t mc_i = 0; mc_i < block_count; ++mc_i) {
        for (int64_t mb_i = 0; mb_i < static_cast<int64_t>(mb); ++mb_i) {
            const int64_t token_i           = mc_i * mb + mb_i;
            uint32_t      token_byte_offset = 0;
            if (token_i < token_count) {
                token_byte_offset =
                    *reinterpret_cast<const uint32_t *>(offsets_base + token_i * token_offsets_stride[0]);
            }

            for (int64_t kc_i = 0; kc_i < kc; ++kc_i) {
                for (int64_t kb_i = 0; kb_i < static_cast<int64_t>(kb); ++kb_i) {
                    const int64_t k              = kc_i * kb + kb_i;
                    auto *        output_element = output_base + mc_i * out_stride[0] + kc_i * out_stride[1] +
                                            mb_i * out_stride[2] + kb_i * out_stride[3];
                    auto * output_value = reinterpret_cast<out_type *>(output_element);

                    if (token_i >= token_count || k >= patch_k) {
                        *output_value = padding_value;
                        continue;
                    }

                    constexpr int64_t kernel_row_elements = kernel_w * channels;
                    const int64_t     kernel_y            = k / kernel_row_elements;
                    const int64_t     kernel_xc           = k % kernel_row_elements;
                    const int64_t     kernel_x            = kernel_xc / channels;
                    const int64_t     channel             = kernel_xc % channels;
                    const auto *      input_element       = input_base + static_cast<uint64_t>(token_byte_offset) +
                                                 kernel_y * dilation_h * in_stride[0] +
                                                 kernel_x * dilation_w * in_stride[1] + channel * in_stride[2];
                    *output_value = static_cast<out_type>(*reinterpret_cast<const in_type *>(input_element));
                }
            }
        }
    }
}

spe_patch_embedding_pack_3d_v2_function_def get_spe_patch_embedding_pack_3d_v2_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             kb,
    const size_t             channels,
    const std::array<int, 2> kernel_shape,
    const std::array<int, 2> dilations) {
    (void) march;
    static const std::vector<std::tuple<size_t, size_t, size_t, size_t, size_t, const std::array<int, 2>,
                                        const std::array<int, 2>, spe_patch_embedding_pack_3d_v2_function_def>>
        func_table = {
            {sizeof(_spe_fp16_),
             sizeof(_spe_fp16_),
             16, 8,
             4, { 16, 16 },
             { 1, 1 },
             spe_patch_embedding_pack_3d_v2<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 4, 16, 16, 1, 1>},
    };

    for (const auto & [in_element_bytes_def, out_element_bytes_def, mb_def, kb_def, channels_def, kernel_shape_def,
                       dilations_def, func] : func_table) {
        if (in_element_bytes == in_element_bytes_def && out_element_bytes == out_element_bytes_def && mb == mb_def &&
            kb == kb_def && channels == channels_def && kernel_shape == kernel_shape_def &&
            dilations == dilations_def) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::scalar
