// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

template <size_t in_element_bytes, size_t RANK>
void spe_im2col(const void *    data_im_raw,
                int64_t         group_channels,
                int64_t         input_channels,
                const int64_t * input_shape,
                const int64_t * output_shape,
                const int64_t * kernel_shape,
                const int64_t * stride,
                const int64_t * dilation,
                const int64_t * pad,
                int64_t         rank_cur,
                int64_t         output_start,
                int64_t         output_count,
                void *          data_col_raw,
                const void *    padding_value_raw) {
    using in_type = typename type_selector<in_element_bytes>::type;

    const auto * data_im       = reinterpret_cast<const in_type *>(data_im_raw);
    auto *       data_col      = reinterpret_cast<in_type *>(data_col_raw);
    auto         padding_value = (reinterpret_cast<const in_type *>(padding_value_raw))[0];

    if constexpr (RANK == 2) {
        int64_t stride_h   = stride[0];
        int64_t stride_w   = stride[1];
        int64_t kernel_h   = kernel_shape[0];
        int64_t kernel_w   = kernel_shape[1];
        int64_t dilation_h = dilation[0];
        int64_t dilation_w = dilation[1];
        int64_t pad_t      = pad[0];
        int64_t pad_l      = pad[1];
        int64_t input_h    = input_shape[0];
        int64_t input_w    = input_shape[1];
        int64_t output_w   = output_shape[1];

        int64_t mh = output_start / output_w;
        int64_t mw = output_start % output_w;
        for (int64_t mz = output_start; mz < output_start + output_count; mz++) {
            int64_t oh = mh * stride_h;
            int64_t ow = mw * stride_w;

            for (int64_t kh = 0; kh < kernel_h; kh++) {
                int64_t ih = kh * dilation_h + oh - pad_t;

                if (is_a_ge_zero_and_a_lt_b(ih, input_h)) {
                    int64_t iw = ow - pad_l;
                    if (dilation_w == 1 && group_channels == input_channels) {
                        int64_t kw = kernel_w;
                        while (kw > 0) {
                            if (is_a_ge_zero_and_a_lt_b(iw, input_w)) {
                                int64_t batch_w = std::min(kw, input_w - iw);
                                spe_memcpy(data_col, data_im + (ih * input_w + iw) * group_channels,
                                           (sizeof(in_type) * batch_w * group_channels));
                                data_col += batch_w * group_channels;
                                iw += batch_w;
                                kw -= batch_w;
                            } else {
                                data_col = reinterpret_cast<in_type *>(
                                    spe_fill_n<sizeof(in_type)>(data_col, group_channels, padding_value_raw));
                                iw++;
                                kw--;
                            }
                        }
                    } else {
                        for (int64_t kw = 0; kw < kernel_w; kw++) {
                            if (is_a_ge_zero_and_a_lt_b(iw, input_w)) {
                                spe_memcpy(data_col, data_im + (ih * input_w + iw) * input_channels,
                                           (sizeof(in_type) * group_channels));
                                data_col += group_channels;
                            } else {
                                data_col = reinterpret_cast<in_type *>(
                                    spe_fill_n<sizeof(in_type)>(data_col, group_channels, padding_value_raw));
                            }
                            iw += dilation_w;
                        }
                    }
                } else {
                    data_col = reinterpret_cast<in_type *>(
                        spe_fill_n<sizeof(in_type)>(data_col, kernel_w * group_channels, padding_value_raw));
                }
            }

            if (++mw == output_w) {
                ++mh;
                mw = 0;
            }
        }
    } else if constexpr (RANK == 1) {
        int64_t stride_w   = stride[0];
        int64_t kernel_w   = kernel_shape[0];
        int64_t dilation_w = dilation[0];
        int64_t pad_t      = pad[0];
        int64_t input_w    = input_shape[0];
        int64_t output_w   = output_shape[0];

        for (int64_t mw = output_start; mw < output_start + output_count; mw++) {
            int64_t ow = mw * stride_w;
            int64_t iw = ow - pad_t;
            if (dilation_w == 1 && group_channels == input_channels) {
                int64_t kw = kernel_w;
                while (kw > 0) {
                    if (is_a_ge_zero_and_a_lt_b(iw, input_w)) {
                        int64_t batch_w = std::min(kw, input_w - iw);
                        spe_memcpy(data_col, data_im + (iw) *group_channels,
                                   (sizeof(in_type) * batch_w * group_channels));
                        data_col += batch_w * group_channels;
                        iw += batch_w;
                        kw -= batch_w;
                    } else {
                        data_col = reinterpret_cast<in_type *>(
                            spe_fill_n<sizeof(in_type)>(data_col, group_channels, padding_value_raw));
                        iw++;
                        kw--;
                    }
                }
            } else {
                for (int64_t kw = 0; kw < kernel_w; kw++) {
                    if (is_a_ge_zero_and_a_lt_b(iw, input_w)) {
                        spe_memcpy(data_col, data_im + (iw) *input_channels, (sizeof(in_type) * group_channels));
                        data_col += group_channels;
                    } else {
                        data_col = reinterpret_cast<in_type *>(
                            spe_fill_n<sizeof(in_type)>(data_col, group_channels, padding_value_raw));
                    }
                    iw += dilation_w;
                }
            }
        }
    } else if constexpr (RANK == 3) {
        int64_t stride_d   = stride[0];
        int64_t stride_h   = stride[1];
        int64_t stride_w   = stride[2];
        int64_t kernel_d   = kernel_shape[0];
        int64_t kernel_h   = kernel_shape[1];
        int64_t kernel_w   = kernel_shape[2];
        int64_t dilation_d = dilation[0];
        int64_t dilation_h = dilation[1];
        int64_t dilation_w = dilation[2];
        int64_t pad_f      = pad[0];  // front padding
        int64_t pad_t      = pad[1];  // top padding
        int64_t pad_l      = pad[2];  // left padding
        int64_t input_d    = input_shape[0];
        int64_t input_h    = input_shape[1];
        int64_t input_w    = input_shape[2];
        int64_t output_h   = output_shape[1];
        int64_t output_w   = output_shape[2];

        int64_t output_hw = output_h * output_w;
        int64_t md        = output_start / output_hw;
        int64_t mh        = (output_start % output_hw) / output_w;
        int64_t mw        = output_start % output_w;

        for (int64_t mz = output_start; mz < output_start + output_count; mz++) {
            int64_t od = md * stride_d;
            int64_t oh = mh * stride_h;
            int64_t ow = mw * stride_w;

            for (int64_t kd = 0; kd < kernel_d; kd++) {
                int64_t id = kd * dilation_d + od - pad_f;

                if (is_a_ge_zero_and_a_lt_b(id, input_d)) {
                    for (int64_t kh = 0; kh < kernel_h; kh++) {
                        int64_t ih = kh * dilation_h + oh - pad_t;

                        if (is_a_ge_zero_and_a_lt_b(ih, input_h)) {
                            int64_t iw = ow - pad_l;
                            if (dilation_w == 1 && group_channels == input_channels) {
                                int64_t kw = kernel_w;
                                while (kw > 0) {
                                    if (is_a_ge_zero_and_a_lt_b(iw, input_w)) {
                                        int64_t batch_w = std::min(kw, input_w - iw);
                                        spe_memcpy(data_col,
                                                   data_im + ((id * input_h + ih) * input_w + iw) * group_channels,
                                                   (sizeof(in_type) * batch_w * group_channels));
                                        data_col += batch_w * group_channels;
                                        iw += batch_w;
                                        kw -= batch_w;
                                    } else {
                                        data_col = reinterpret_cast<in_type *>(
                                            spe_fill_n<sizeof(in_type)>(data_col, group_channels, padding_value_raw));
                                        iw++;
                                        kw--;
                                    }
                                }
                            } else {
                                for (int64_t kw = 0; kw < kernel_w; kw++) {
                                    if (is_a_ge_zero_and_a_lt_b(iw, input_w)) {
                                        spe_memcpy(data_col,
                                                   data_im + ((id * input_h + ih) * input_w + iw) * input_channels,
                                                   (sizeof(in_type) * group_channels));
                                        data_col += group_channels;
                                    } else {
                                        data_col = reinterpret_cast<in_type *>(
                                            spe_fill_n<sizeof(in_type)>(data_col, group_channels, padding_value_raw));
                                    }
                                    iw += dilation_w;
                                }
                            }
                        } else {
                            data_col = reinterpret_cast<in_type *>(
                                spe_fill_n<sizeof(in_type)>(data_col, kernel_w * group_channels, padding_value_raw));
                        }
                    }
                } else {
                    data_col = reinterpret_cast<in_type *>(
                        spe_fill_n<sizeof(in_type)>(data_col, kernel_h * kernel_w * group_channels, padding_value_raw));
                }
            }

            if (++mw == output_w) {
                mw = 0;
                if (++mh == output_h) {
                    mh = 0;
                    ++md;
                }
            }
        }
    } else {
        // TODO: RANK > 3
    }
}

spe_im2col_function_def get_spe_im2col_function(const uint64_t march, const size_t element_bytes, const size_t rank) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<std::tuple<size_t, size_t, spe_im2col_function_def>> func_table = {
            {{ 1UL, 0, spe_im2col<1UL, 0> },
             { 1UL, 1, spe_im2col<1UL, 1> },
             { 1UL, 2, spe_im2col<1UL, 2> },
             { 1UL, 3, spe_im2col<1UL, 3> },
             { 2UL, 0, spe_im2col<2UL, 0> },
             { 2UL, 1, spe_im2col<2UL, 1> },
             { 2UL, 2, spe_im2col<2UL, 2> },
             { 2UL, 3, spe_im2col<2UL, 3> },
             { 4UL, 0, spe_im2col<4UL, 0> },
             { 4UL, 1, spe_im2col<4UL, 1> },
             { 4UL, 2, spe_im2col<4UL, 2> },
             { 4UL, 3, spe_im2col<4UL, 3> }}
        };
        for (const auto & [element_bytes_def, rank_def, func] : func_table) {
            if (element_bytes == element_bytes_def && rank == rank_def) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
