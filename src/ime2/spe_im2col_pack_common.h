// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "spe_pack_inner_kernel.h"

namespace mlir::speir::spekernel::ime2 {

template <typename element_type,
          size_t mb,
          size_t kb,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w>
SPINE_FORCE_INLINE void _spe_im2col_pack_2d_padded_fallback(const int8_t *                 input_ptr,
                                                            int8_t *                       output_ptr,
                                                            const std::array<int64_t, 2> & in_stride,
                                                            const std::array<int64_t, 2> & out_stride,
                                                            const int64_t *                input_shape,
                                                            const int64_t *                output_shape,
                                                            int64_t                        pad_left,
                                                            int64_t                        pad_right,
                                                            int64_t                        pad_top,
                                                            int64_t                        pad_bottom,
                                                            int64_t                        output_start,
                                                            int64_t                        output_count,
                                                            const void *                   padding_value_raw) {
    const auto padding_value = reinterpret_cast<const element_type *>(padding_value_raw)[0];

    const int64_t in_h               = input_shape[0];
    const int64_t in_w               = input_shape[1];
    const int64_t out_h              = output_shape[0];
    const int64_t out_w              = output_shape[1];
    const int64_t input_channels     = in_stride[1] / sizeof(element_type);
    const int64_t k                  = kernel_h * kernel_w * input_channels;
    const int64_t kc                 = (k + kb - 1) / kb;
    const int64_t effective_kernel_h = (kernel_h - 1) * dilation_h + 1;
    const int64_t effective_kernel_w = (kernel_w - 1) * dilation_w + 1;
    const int64_t padded_h           = in_h + pad_top + pad_bottom;
    const int64_t padded_w           = in_w + pad_left + pad_right;
    const int64_t expected_out_h = padded_h >= effective_kernel_h ? (padded_h - effective_kernel_h) / stride_h + 1 : 0;
    const int64_t expected_out_w = padded_w >= effective_kernel_w ? (padded_w - effective_kernel_w) / stride_w + 1 : 0;
    const int64_t output_end     = output_start + output_count;

    SPE_ASSERT(in_stride[1] % sizeof(element_type) == 0);
    SPE_ASSERT(input_channels > 0);
    SPE_ASSERT(pad_left >= 0 && pad_right >= 0 && pad_top >= 0 && pad_bottom >= 0);
    SPE_ASSERT(expected_out_h == out_h && expected_out_w == out_w);
    SPE_ASSERT(output_start >= 0 && output_count >= 0 && output_end <= out_h * out_w);

    for (int64_t mci = 0, m_block_start = output_start; m_block_start < output_end; mci++, m_block_start += mb) {
        for (int64_t mbi = 0; mbi < mb; mbi++) {
            const int64_t output_index = m_block_start + mbi;
            const int64_t oh           = output_index < output_end ? output_index / out_w : 0;
            const int64_t ow           = output_index < output_end ? output_index % out_w : 0;

            for (int64_t kci = 0; kci < kc; kci++) {
                auto * output_tile_data = reinterpret_cast<element_type *>(
                    output_ptr + mci * out_stride[0] + kci * out_stride[1] + mbi * kb * sizeof(element_type));
                const int64_t ki = kci * kb;

                if (output_index >= output_end || ki >= k) {
                    std::fill_n(output_tile_data, kb, padding_value);
                    continue;
                }

                const int64_t valid_k = std::min<int64_t>(kb, k - ki);
                const int64_t kh      = ki / (kernel_w * input_channels);
                const int64_t row_ki  = ki % (kernel_w * input_channels);
                const int64_t kw      = row_ki / input_channels;
                const int64_t ic      = row_ki % input_channels;
                const int64_t ih      = oh * stride_h + kh * dilation_h - pad_top;
                const int64_t iw      = ow * stride_w + kw * dilation_w - pad_left;

                if (ic + valid_k <= input_channels) {
                    if (is_a_ge_zero_and_a_lt_b(ih, in_h) && is_a_ge_zero_and_a_lt_b(iw, in_w)) {
                        const auto * input_pixel =
                            reinterpret_cast<const element_type *>(input_ptr + ih * in_stride[0] + iw * in_stride[1]);
                        std::memcpy(output_tile_data, input_pixel + ic, valid_k * sizeof(element_type));
                    } else {
                        std::fill_n(output_tile_data, valid_k, padding_value);
                    }
                } else {
                    for (int64_t kbi = 0; kbi < valid_k; kbi++) {
                        const int64_t cur_ki     = ki + kbi;
                        const int64_t cur_kh     = cur_ki / (kernel_w * input_channels);
                        const int64_t cur_row_ki = cur_ki % (kernel_w * input_channels);
                        const int64_t cur_kw     = cur_row_ki / input_channels;
                        const int64_t cur_ic     = cur_row_ki % input_channels;
                        const int64_t cur_ih     = oh * stride_h + cur_kh * dilation_h - pad_top;
                        const int64_t cur_iw     = ow * stride_w + cur_kw * dilation_w - pad_left;
                        if (is_a_ge_zero_and_a_lt_b(cur_ih, in_h) && is_a_ge_zero_and_a_lt_b(cur_iw, in_w)) {
                            const auto * input_pixel = reinterpret_cast<const element_type *>(
                                input_ptr + cur_ih * in_stride[0] + cur_iw * in_stride[1]);
                            output_tile_data[kbi] = input_pixel[cur_ic];
                        } else {
                            output_tile_data[kbi] = padding_value;
                        }
                    }
                }
                std::fill(output_tile_data + valid_k, output_tile_data + kb, padding_value);
            }
        }
    }
}

template <typename element_type, size_t kb>
SPINE_FORCE_INLINE void _spe_im2col_pack_2d_3x3_s2x2_d1x1_mb16_kb(void *                         in,
                                                                  int64_t                        in_offset,
                                                                  const std::array<int64_t, 2> & in_stride,
                                                                  void *                         out,
                                                                  int64_t                        out_offset,
                                                                  const std::array<int64_t, 2> & out_stride,
                                                                  const int64_t *                input_shape,
                                                                  const int64_t *                output_shape,
                                                                  int64_t                        pad_left,
                                                                  int64_t                        pad_right,
                                                                  int64_t                        pad_top,
                                                                  int64_t                        pad_bottom,
                                                                  int64_t                        output_start,
                                                                  int64_t                        output_count,
                                                                  void *                         padding_value_raw) {
    static_assert(kb == 16 || kb == 8);
    static_assert(std::is_same_v<element_type, int8_t> || std::is_same_v<element_type, _spe_fp16_>);

    constexpr int64_t mb = 16;

    auto * input_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * output_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    const int64_t in_h           = input_shape[0];
    const int64_t in_w           = input_shape[1];
    const int64_t out_h          = output_shape[0];
    const int64_t out_w          = output_shape[1];
    const int64_t input_channels = in_stride[1] / sizeof(element_type);
    const int64_t output_end     = output_start + output_count;

    const int64_t effective_kernel = 3;
    const int64_t padded_h         = in_h + pad_top + pad_bottom;
    const int64_t padded_w         = in_w + pad_left + pad_right;
    const int64_t expected_out_h   = padded_h >= effective_kernel ? (padded_h - effective_kernel) / 2 + 1 : 0;
    const int64_t expected_out_w   = padded_w >= effective_kernel ? (padded_w - effective_kernel) / 2 + 1 : 0;

    SPE_ASSERT(in_stride[1] % sizeof(element_type) == 0);
    SPE_ASSERT(input_channels > 0);
    SPE_ASSERT(pad_left >= 0 && pad_right >= 0 && pad_top >= 0 && pad_bottom >= 0);
    SPE_ASSERT(expected_out_h == out_h && expected_out_w == out_w);
    SPE_ASSERT(output_start >= 0 && output_count >= 0 && output_end <= out_h * out_w);

    if (output_count == 0) {
        return;
    }
    SPE_ASSERT(out_w > 0);

    if (input_channels % kb != 0) {
        _spe_im2col_pack_2d_padded_fallback<element_type, mb, kb, 3, 3, 2, 2, 1, 1>(
            input_ptr, output_ptr, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top,
            pad_bottom, output_start, output_count, padding_value_raw);
        return;
    }

    const int64_t kernel_row_k      = 3 * input_channels;
    const int64_t kc_per_kernel_row = kernel_row_k / kb;
    for (int64_t mci = 0, m_block_start = output_start; m_block_start < output_end; mci++, m_block_start += mb) {
        const int64_t block_count  = std::min<int64_t>(mb, output_end - m_block_start);
        auto *        output_block = output_ptr + mci * out_stride[0];

        const int64_t block_last         = m_block_start + mb - 1;
        const int64_t oh                 = m_block_start / out_w;
        const int64_t ow                 = m_block_start % out_w;
        const int64_t ih                 = oh * 2 - pad_top;
        const int64_t iw                 = ow * 2 - pad_left;
        const bool full_horizontal_block = block_count == mb && block_last / out_w == oh && ih >= 0 && ih + 2 < in_h &&
                                           iw >= 0 && iw + (mb - 1) * 2 + 2 < in_w;

        if (!full_horizontal_block) {
            _spe_im2col_pack_2d_padded_fallback<element_type, mb, kb, 3, 3, 2, 2, 1, 1>(
                input_ptr, output_block, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top,
                pad_bottom, m_block_start, block_count, padding_value_raw);
            continue;
        }

        for (int64_t kh = 0; kh < 3; kh++) {
            const auto * src = input_ptr + (ih + kh) * in_stride[0] + iw * in_stride[1];
            auto *       dst = output_block + kh * kc_per_kernel_row * out_stride[1];
            if constexpr (std::is_same_v<element_type, int8_t>) {
                const auto pad_value = reinterpret_cast<const int8_t *>(padding_value_raw)[0];
                _spe_pack_x8_m16n16_inner0_outer0_p0(src, kernel_row_k, 2 * in_stride[1], dst, 1, kc_per_kernel_row,
                                                     out_stride[0], out_stride[1], pad_value, 1);
            } else {
                const auto pad_value = reinterpret_cast<const int16_t *>(padding_value_raw)[0];
                _spe_pack_x16_m16n8_inner0_outer0_p0(src, kernel_row_k, 2 * in_stride[1], dst, 1, kc_per_kernel_row,
                                                     out_stride[0], out_stride[1], pad_value, 1);
            }
        }
    }
}

}  // namespace mlir::speir::spekernel::ime2
