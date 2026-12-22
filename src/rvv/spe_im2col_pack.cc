// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_im2col_pack_inner_kernel.h"
#include "spe_kernel_helper.h"

#include <algorithm>

namespace mlir::speir::spekernel::rvv {

template <typename element_type,
          size_t mb,
          size_t kb,
          size_t kernel_h,
          size_t kernel_w,
          size_t stride_h,
          size_t stride_w,
          size_t dilation_h,
          size_t dilation_w>
SPINE_FORCE_INLINE void spe_im2col_pack_2d_padded_fallback(MEMREF_ARGDEF_STRIDEN_CXX(element_type, in, 2),
                                                           MEMREF_ARGDEF_STRIDEN_CXX(element_type, out, 2),
                                                           const int64_t * input_shape,
                                                           const int64_t * output_shape,
                                                           int64_t         pad_left,
                                                           int64_t         pad_right,
                                                           int64_t         pad_top,
                                                           int64_t         pad_bottom,
                                                           int64_t         output_start,
                                                           int64_t         output_count,
                                                           void *          padding_value_raw) {
    auto *     input_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *     output_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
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
                auto * output_tile = reinterpret_cast<element_type *>(
                    output_ptr + mci * out_stride[0] + kci * out_stride[1] + mbi * kb * sizeof(element_type));
                for (int64_t kbi = 0; kbi < kb; kbi++) {
                    const int64_t ki = kci * kb + kbi;
                    if (output_index >= output_end || ki >= k) {
                        output_tile[kbi] = padding_value;
                        continue;
                    }
                    const int64_t kh     = ki / (kernel_w * input_channels);
                    const int64_t row_ki = ki % (kernel_w * input_channels);
                    const int64_t kw     = row_ki / input_channels;
                    const int64_t ic     = row_ki % input_channels;
                    const int64_t ih     = oh * stride_h + kh * dilation_h - pad_top;
                    const int64_t iw     = ow * stride_w + kw * dilation_w - pad_left;
                    if (!is_a_ge_zero_and_a_lt_b(ih, in_h) || !is_a_ge_zero_and_a_lt_b(iw, in_w)) {
                        output_tile[kbi] = padding_value;
                        continue;
                    }
                    const auto * input_pixel =
                        reinterpret_cast<const element_type *>(input_ptr + ih * in_stride[0] + iw * in_stride[1]);
                    output_tile[kbi] = input_pixel[ic];
                }
            }
        }
    }
}

template <size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w>
void spe_im2col_pack_2d_f32_m16k8_patch(MEMREF_ARGDEF_STRIDEN_CXX(float, in, 2),
                                        MEMREF_ARGDEF_STRIDEN_CXX(float, out, 2),
                                        const int64_t * input_shape,
                                        const int64_t * output_shape,
                                        int64_t         pad_left,
                                        int64_t         pad_right,
                                        int64_t         pad_top,
                                        int64_t         pad_bottom,
                                        int64_t         output_start,
                                        int64_t         output_count,
                                        void *          pad_raw) {
    constexpr int64_t mb = 16;
    constexpr int64_t kb = 8;

    int8_t * input_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * output_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
    auto     padding_value = (reinterpret_cast<const float *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        spe_im2col_pack_2d_padded_fallback<float, 16, 8, kernel_h, kernel_w, stride_h, stride_w, 1, 1>(
            in, in_offset, in_stride, out, out_offset, out_stride, input_shape, output_shape, pad_left, pad_right,
            pad_top, pad_bottom, output_start, output_count, pad_raw);
        return;
    }

    const int64_t out_w        = output_shape[1];
    const int64_t wb_ic        = kernel_w * in_stride[1] / sizeof(float);
    const int64_t wb_ic_divide = (wb_ic + kb - 1) / kb;
    const int64_t output_end   = output_start + output_count;

    int64_t mci = 0;
    for (int64_t mz = output_start; mz < output_end; mz += mb, mci++) {
        for (int64_t mbi = 0; mbi < mb; mbi++) {
            int64_t mzi             = mz + mbi;
            auto *  output_tile_ptr = output_ptr + mci * out_stride[0] + mbi * kb * sizeof(float);
            if (mzi >= output_end) {
                for (int64_t kh = 0; kh < static_cast<int64_t>(kernel_h);
                     kh++, output_tile_ptr += wb_ic_divide * out_stride[1]) {
                    auto * output_tile_data = reinterpret_cast<float *>(output_tile_ptr);
                    for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                        for (int64_t kbi = 0; kbi < kb; kbi++) {
                            output_tile_data[wb_ic_i * mb * kb + kbi] = padding_value;
                        }
                    }
                }
                continue;
            }

            int64_t oh          = mzi / out_w;
            int64_t ow          = mzi % out_w;
            int64_t ih          = oh * stride_h;
            int64_t iw          = ow * stride_w;
            auto *  input_w_ptr = input_ptr + ih * in_stride[0] + iw * in_stride[1];

            for (int64_t kh = 0; kh < static_cast<int64_t>(kernel_h);
                 kh++, input_w_ptr += in_stride[0], output_tile_ptr += wb_ic_divide * out_stride[1]) {
                auto * input_w_data     = reinterpret_cast<float *>(input_w_ptr);
                auto * output_tile_data = reinterpret_cast<float *>(output_tile_ptr);
                for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                    if ((wb_ic_i + 1) * kb <= wb_ic) {
                        _spe_im2col_pack_copy_8_f32(output_tile_data + wb_ic_i * mb * kb, input_w_data + wb_ic_i * kb);
                    } else {
                        for (int64_t kbi = 0; kbi < kb; kbi++) {
                            if ((wb_ic_i * kb + kbi) >= wb_ic) {
                                output_tile_data[wb_ic_i * mb * kb + kbi] = padding_value;
                            } else {
                                output_tile_data[wb_ic_i * mb * kb + kbi] = input_w_data[wb_ic_i * kb + kbi];
                            }
                        }
                    }
                }
            }
        }
    }
}

SPINE_FORCE_INLINE void spe_im2col_pack_2d_s8_m8k8_fallback(MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
                                                            MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
                                                            const int64_t * input_shape,
                                                            const int64_t * output_shape,
                                                            int64_t         pad_left,
                                                            int64_t         pad_right,
                                                            int64_t         pad_top,
                                                            int64_t         pad_bottom,
                                                            int64_t         output_start,
                                                            int64_t         output_count,
                                                            void *          pad_raw) {
    constexpr int64_t mb       = 8;
    constexpr int64_t kb       = 8;
    constexpr int64_t kernel_h = 7;
    constexpr int64_t kernel_w = 8;
    constexpr int64_t stride_h = 2;
    constexpr int64_t stride_w = 2;

    int8_t * input_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * output_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
    auto     padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        spe_im2col_pack_2d_padded_fallback<int8_t, 8, 8, 7, 8, 2, 2, 1, 1>(
            in, in_offset, in_stride, out, out_offset, out_stride, input_shape, output_shape, pad_left, pad_right,
            pad_top, pad_bottom, output_start, output_count, pad_raw);
        return;
    }

    const int64_t out_w        = output_shape[1];
    const int64_t wb_ic        = kernel_w * in_stride[1] / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + kb - 1) / kb;
    const int64_t output_end   = output_start + output_count;

    int64_t mci = 0;
    for (int64_t mz = output_start; mz < output_end; mz += mb, mci++) {
        for (int64_t mbi = 0; mbi < mb; mbi++) {
            int64_t mzi             = mz + mbi;
            auto *  output_tile_ptr = output_ptr + mci * out_stride[0] + mbi * kb * sizeof(int8_t);
            if (mzi >= output_end) {
                for (int64_t kh = 0; kh < kernel_h; kh++, output_tile_ptr += wb_ic_divide * out_stride[1]) {
                    auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                    for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                        for (int64_t kbi = 0; kbi < kb; kbi++) {
                            output_tile_data[wb_ic_i * mb * kb + kbi] = padding_value;
                        }
                    }
                }
                continue;
            }

            int64_t oh          = mzi / out_w;
            int64_t ow          = mzi % out_w;
            int64_t ih          = oh * stride_h;
            int64_t iw          = ow * stride_w;
            auto *  input_w_ptr = input_ptr + ih * in_stride[0] + iw * in_stride[1];
            for (int64_t kh = 0; kh < kernel_h;
                 kh++, input_w_ptr += in_stride[0], output_tile_ptr += wb_ic_divide * out_stride[1]) {
                auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                    for (int64_t kbi = 0; kbi < kb; kbi++) {
                        output_tile_data[wb_ic_i * mb * kb + kbi] = input_w_data[wb_ic_i * kb + kbi];
                    }
                }
            }
        }
    }
}

// [h, w, c] -> [mc, kc, mb, kb]
// kc * kb = ceil_align(kernel_size * kernel_size * c, kb)
// input_shape = [h, w]
// output_shape = [im2col_h, im2col_w]
// mc * mb = ceil_align(output_count, mb)
// ic * kernel_size
template <>
void spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 7, 8, 2, 2, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    const int64_t * input_shape,
    const int64_t * output_shape,
    int64_t         pad_left,
    int64_t         pad_right,
    int64_t         pad_top,
    int64_t         pad_bottom,
    int64_t         output_start,
    int64_t         output_count,
    void *          pad_raw) {
    int8_t * input_ptr     = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * output_ptr    = reinterpret_cast<int8_t *>(out) + out_offset;
    auto     padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        spe_im2col_pack_2d_s8_m8k8_fallback(in, in_offset, in_stride, out, out_offset, out_stride, input_shape,
                                            output_shape, pad_left, pad_right, pad_top, pad_bottom, output_start,
                                            output_count, pad_raw);
        return;
    }
    // kernel_w * in_stride[1] = kb * K
    const int64_t in_h         = input_shape[0];
    const int64_t in_w         = input_shape[1];
    const int64_t out_h        = output_shape[0];
    const int64_t out_w        = output_shape[1];
    const int64_t wb_ic        = 8 * in_stride[1] / sizeof(int8_t);
    const int64_t wb_ic_divide = wb_ic / 8;

    int64_t oh      = output_start / out_w;
    int64_t ih      = oh * 2;
    int64_t oh_size = output_count / out_w;

    input_ptr += ih * in_stride[0];
#if defined(__riscv_vector)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 256) {
        _spe_im2col_pack_2d_s8_m8k8_k7x8s2_vlen256(input_ptr, output_ptr, in_stride, out_stride, out_w, oh_size,
                                                   wb_ic_divide);
    } else {
        spe_im2col_pack_2d_s8_m8k8_fallback(in, in_offset, in_stride, out, out_offset, out_stride, input_shape,
                                            output_shape, pad_left, pad_right, pad_top, pad_bottom, output_start,
                                            output_count, pad_raw);
    }
#else
    spe_im2col_pack_2d_s8_m8k8_fallback(in, in_offset, in_stride, out, out_offset, out_stride, input_shape,
                                        output_shape, pad_left, pad_right, pad_top, pad_bottom, output_start,
                                        output_count, pad_raw);
#endif
}

template <>
void spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 3, 4, 2, 2, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    const int64_t * input_shape,
    const int64_t * output_shape,
    int64_t         pad_left,
    int64_t         pad_right,
    int64_t         pad_top,
    int64_t         pad_bottom,
    int64_t         output_start,
    int64_t         output_count,
    void *          pad_raw) {
    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        spe_im2col_pack_2d_s8_m8k8_fallback(in, in_offset, in_stride, out, out_offset, out_stride, input_shape,
                                            output_shape, pad_left, pad_right, pad_top, pad_bottom, output_start,
                                            output_count, pad_raw);
        return;
    }
#if defined(__riscv_vector)
    constexpr int64_t mb         = 8;
    int8_t *          input_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t *          output_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    const int64_t     out_w      = output_shape[1];
    const int64_t     output_end = output_start + output_count;

    if (in_stride[1] == 4 * static_cast<int64_t>(sizeof(int8_t))) {
        for (int64_t mz = output_start, mc = 0; mz < output_end; mz += mb, ++mc) {
            const int64_t count = std::min(mb, output_end - mz);
            const int64_t oh = mz / out_w, ow = mz % out_w;
            // The inner kernel copies complete adjacent-M panels. A short
            // or row-crossing block retains the scalar reference's padding.
            if (count == mb && ow + mb <= out_w) {
                _spe_im2col_pack_2d_s8_m8k8_k3x4s2_ic4(input_ptr + oh * 2 * in_stride[0] + ow * 2 * in_stride[1],
                                                       output_ptr + mc * out_stride[0], in_stride, out_stride);
            } else {
                scalar::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>(
                    in, in_offset, in_stride, out, out_offset + mc * out_stride[0], out_stride, input_shape,
                    output_shape, 0, 0, 0, 0, mz, count, pad_raw);
            }
        }
        return;
    }
#endif
    scalar::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>(in, in_offset, in_stride, out, out_offset, out_stride,
                                                             input_shape, output_shape, pad_left, pad_right, pad_top,
                                                             pad_bottom, output_start, output_count, pad_raw);
}

template <>
void spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 6, 6, 2, 2, 1, 1>(
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2),
    MEMREF_ARGDEF_STRIDEN_CXX(int8_t, out, 2),
    const int64_t * input_shape,
    const int64_t * output_shape,
    int64_t         pad_left,
    int64_t         pad_right,
    int64_t         pad_top,
    int64_t         pad_bottom,
    int64_t         output_start,
    int64_t         output_count,
    void *          pad_raw) {
    constexpr auto scalar_pack = &scalar::spe_im2col_pack_2d<1, 1, 8, 8, 6, 6, 2, 2, 1, 1>;
#if defined(__riscv_vector)
    constexpr int64_t mb = 8, stride = 2, channels = 4;
    if (in_stride[1] == channels && pad_left == 0 && pad_right == 0 && pad_top == 0 && pad_bottom == 0) {
        const auto *  input  = static_cast<const int8_t *>(in) + in_offset;
        auto *        output = static_cast<int8_t *>(out) + out_offset;
        const int64_t out_w = output_shape[1], end = output_start + output_count;
        for (int64_t start = output_start, mc = 0; start < end; start += mb, ++mc) {
            const int64_t count = std::min(mb, end - start);
            const int64_t oh = start / out_w, ow = start % out_w;
            auto *        panel = output + mc * out_stride[0];
            if (count == mb && mb <= out_w - ow) {
                const auto * row = input + stride * (oh * in_stride[0] + ow * channels);
                _spe_im2col_pack_2d_s8_m8k8_k6x6s2_ic4(row, panel, in_stride, out_stride);
            } else {
                scalar_pack(in, in_offset, in_stride, panel, 0, out_stride, input_shape, output_shape, 0, 0, 0, 0,
                            start, count, pad_raw);
            }
        }
        return;
    }
#endif
    scalar_pack(in, in_offset, in_stride, out, out_offset, out_stride, input_shape, output_shape, pad_left, pad_right,
                pad_top, pad_bottom, output_start, output_count, pad_raw);
}

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function(const uint64_t           march,
                                                                const size_t             in_element_bytes,
                                                                const size_t             out_element_bytes,
                                                                const size_t             mb,
                                                                const size_t             kb,
                                                                const std::array<int, 2> expand_kernel_shape,
                                                                const std::array<int, 2> format_strides,
                                                                const std::array<int, 2> format_dilations) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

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
        { sizeof(float), sizeof(float),
          16, 8,
          { 8, 8 },
          { 8, 8 },
          { 1, 1 },
          spe_im2col_pack_2d_f32_m16k8_patch<8, 8, 8, 8> },

        { sizeof(float), sizeof(float),
          16, 8,
          { 16, 16 },
          { 16, 16 },
          { 1, 1 },
          spe_im2col_pack_2d_f32_m16k8_patch<16, 16, 16, 16> },

        { sizeof(int8_t), sizeof(int8_t),
          8, 8,
          { 3, 4 },
          { 2, 2 },
          { 1, 1 },
          spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 3, 4, 2, 2, 1, 1> },

        { sizeof(int8_t), sizeof(int8_t),
          8, 8,
          { 6, 6 },
          { 2, 2 },
          { 1, 1 },
          spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 6, 6, 2, 2, 1, 1> },

        { sizeof(int8_t), sizeof(int8_t),
          8, 8,
          { 7, 8 },
          { 2, 2 },
          { 1, 1 },
          spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 8, 8, 7, 8, 2, 2, 1, 1> },
    };
    // clang-format on

    for (const auto & entry : func_table) {
        if (entry.in_element_bytes == in_element_bytes && entry.out_element_bytes == out_element_bytes &&
            entry.mb == mb && entry.kb == kb && entry.expand_kernel_shape == expand_kernel_shape &&
            entry.format_strides == format_strides && entry.format_dilations == format_dilations) {
            return entry.func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
