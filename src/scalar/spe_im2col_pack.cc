// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::scalar {

// Fused 2D im2col + lhs pack.
// Logical im2col layout: NHWC input -> A[M, K], where M is output_count and K is kernel_h * kernel_w * C.
// Packed lhs layout: A[M, K] -> [mc, kc, mb, kb].
// input_shape = [input_h, input_w]
// output_shape = [output_h, output_w]
// mc * mb = ceil_align(M, mb), kc * kb = ceil_align(K, kb).
// Registered cases use dilation 1; this implementation copies each kernel row as contiguous kernel_w * C elements.
template <
    size_t in_element_bytes,
    size_t out_element_bytes,
    size_t mb,
    size_t kb,
    size_t kernel_h,
    size_t kernel_w,
    size_t stride_h,
    size_t stride_w,
    size_t dilation_h,
    size_t dilation_w>
void spe_im2col_pack_2d(
    void *                         in,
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
    void *                         pad_raw) {
    using in_type          = typename type_selector<in_element_bytes>::type;
    using out_type         = typename type_selector<out_element_bytes>::type;
    int8_t * input_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * output_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
    auto     padding_value = (reinterpret_cast<const out_type *>(pad_raw))[0];

    const int64_t in_h               = input_shape[0];
    const int64_t in_w               = input_shape[1];
    const int64_t out_h              = output_shape[0];
    const int64_t out_w              = output_shape[1];
    const int64_t input_channels     = in_stride[1] / sizeof(in_type);
    const int64_t k                  = kernel_h * kernel_w * input_channels;
    const int64_t kc                 = (k + kb - 1) / kb;
    const int64_t effective_kernel_h = (kernel_h - 1) * dilation_h + 1;
    const int64_t effective_kernel_w = (kernel_w - 1) * dilation_w + 1;
    const int64_t padded_h           = in_h + pad_top + pad_bottom;
    const int64_t padded_w           = in_w + pad_left + pad_right;
    const int64_t expected_out_h = padded_h >= effective_kernel_h ? (padded_h - effective_kernel_h) / stride_h + 1 : 0;
    const int64_t expected_out_w = padded_w >= effective_kernel_w ? (padded_w - effective_kernel_w) / stride_w + 1 : 0;
    const int64_t output_end     = output_start + output_count;

    SPE_ASSERT(in_stride[1] % sizeof(in_type) == 0);
    SPE_ASSERT(input_channels > 0);
    SPE_ASSERT(pad_left >= 0 && pad_right >= 0 && pad_top >= 0 && pad_bottom >= 0);
    SPE_ASSERT(expected_out_h == out_h && expected_out_w == out_w);
    SPE_ASSERT(output_start >= 0 && output_count >= 0 && output_end <= out_h * out_w);

    int64_t mci = 0;
    for (int64_t m_block_start = output_start; m_block_start < output_start + output_count; m_block_start += mb, mci++) {
        for (int64_t mbi = 0; mbi < mb; mbi++) {
            const int64_t output_index = m_block_start + mbi;
            const int64_t oh           = output_index < output_end ? output_index / out_w : 0;
            const int64_t ow           = output_index < output_end ? output_index % out_w : 0;

            for (int64_t kci = 0; kci < kc; kci++) {
                auto * output_tile_data = reinterpret_cast<out_type *>(
                    output_ptr + mci * out_stride[0] + kci * out_stride[1] + mbi * kb * sizeof(out_type));
                for (int64_t kbi = 0; kbi < kb; kbi++) {
                    const int64_t ki = kci * kb + kbi;
                    if (output_index >= output_end || ki >= k) {
                        output_tile_data[kbi] = padding_value;
                        continue;
                    }

                    const int64_t kh     = ki / (kernel_w * input_channels);
                    const int64_t row_ki = ki % (kernel_w * input_channels);
                    const int64_t kw     = row_ki / input_channels;
                    const int64_t ic     = row_ki % input_channels;
                    const int64_t ih     = oh * stride_h + kh * dilation_h - pad_top;
                    const int64_t iw     = ow * stride_w + kw * dilation_w - pad_left;
                    if (!is_a_ge_zero_and_a_lt_b(ih, in_h) || !is_a_ge_zero_and_a_lt_b(iw, in_w)) {
                        output_tile_data[kbi] = padding_value;
                        continue;
                    }

                    const auto * input_pixel =
                        reinterpret_cast<const in_type *>(input_ptr + ih * in_stride[0] + iw * in_stride[1]);
                    output_tile_data[kbi] = static_cast<out_type>(input_pixel[ic]);
                }
            }
        }
    }
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function(
    const uint64_t           march,
    const size_t             in_element_bytes,
    const size_t             out_element_bytes,
    const size_t             mb,
    const size_t             kb,
    const std::array<int, 2> expand_kernel_shape,
    const std::array<int, 2> format_strides,
    const std::array<int, 2> format_dilations) {

    struct spe_im2col_pack_2d_dispatch_entry_t {
        size_t                          in_element_bytes;
        size_t                          out_element_bytes;
        size_t                          mb;
        size_t                          kb;
        std::array<int, 2>              expand_kernel_shape;
        std::array<int, 2>              format_strides;
        std::array<int, 2>              format_dilations;
        spe_im2col_pack_2d_function_def func;
    };

    // clang-format off
    static const std::vector<spe_im2col_pack_2d_dispatch_entry_t> func_table = {
        {	sizeof(float), sizeof(float),
			16, 8,
			{ 8, 8 },
			{ 8, 8 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(float), sizeof(float), 16, 8, 8, 8, 8, 8, 1, 1> },

        { 	sizeof(float), sizeof(float),
			16, 8,
			{ 16, 16 },
			{ 16, 16 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(float), sizeof(float), 16, 8, 16, 16, 16, 16, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			32, 16,
			{ 7, 8 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 32, 16, 7, 8, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			16, 16,
			{ 7, 8 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 7, 8, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			32, 16,
			{ 6, 8 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 32, 16, 6, 8, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			16, 16,
			{ 6, 8 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 6, 8, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			32, 16,
			{ 3, 4 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 32, 16, 3, 4, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			16, 16,
			{ 3, 3 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 3, 3, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			16, 16,
			{ 3, 4 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 3, 4, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			8, 8,
			{ 7, 8 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 7, 8, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			8, 8,
			{ 6, 6 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 6, 6, 2, 2, 1, 1> },

        { 	sizeof(int8_t), sizeof(int8_t),
			8, 8,
			{ 3, 4 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 3, 4, 2, 2, 1, 1> },

        { 	sizeof(_spe_fp16_), sizeof(_spe_fp16_),
			16, 8,
			{ 3, 3 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 3, 3, 2, 2, 1, 1> },

        { 	sizeof(_spe_fp16_), sizeof(_spe_fp16_),
			16, 8,
			{ 3, 4 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 3, 4, 2, 2, 1, 1> },

        { 	sizeof(_spe_fp16_), sizeof(_spe_fp16_),
			8, 8,
			{ 3, 4 },
			{ 2, 2 },
			{ 1, 1 },
			spe_im2col_pack_2d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 8, 8, 3, 4, 2, 2, 1, 1> },
		};
    // clang-format on

    for (const auto & entry : func_table) {
        if (entry.in_element_bytes == in_element_bytes &&
            entry.out_element_bytes == out_element_bytes &&
            entry.mb == mb &&
            entry.kb == kb &&
            entry.expand_kernel_shape == expand_kernel_shape &&
            entry.format_strides == format_strides &&
            entry.format_dilations == format_dilations) {
            return entry.func;
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::scalar
