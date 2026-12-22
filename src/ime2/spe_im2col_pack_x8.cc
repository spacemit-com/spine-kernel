// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_im2col_pack_common.h"
#include "spe_im2col_pack_x8_inner_kernel.h"
#include "spe_im2col_pack_x8_inner_kernel_intrinsic.h"

namespace mlir::speir::spekernel::ime2 {

// [h, w, c] -> [mc, kc, mb, kb]
// kc * kb = ceil_align(kernel_size * kernel_size * c, kb)
// input_shape = [h, w]
// output_shape = [im2col_h, im2col_w]
// mc * mb = ceil_align(output_count, mb)
// ic * kernel_size
template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    32, 16,
    7, 8,
    2, 2,
    1, 1>(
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
    int8_t * src = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    // TODO pack pad, ceil(output_count / mb) * mb - output_count
    auto padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        _spe_im2col_pack_2d_padded_fallback<int8_t, 32, 16, 7, 8, 2, 2, 1, 1>(
            src, dst, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
            output_start, output_count, pad_raw);
        return;
    }

    SPE_ASSERT(in_stride[1] == 4);
    SPE_ASSERT(output_shape[1] > 0);
    SPE_ASSERT(output_count > 0 && output_count % 32 == 0);
    SPE_ASSERT(output_start >= 0 && output_start <= output_shape[0] * output_shape[1] - output_count);

    const int64_t ic           = in_stride[1] / sizeof(int8_t);
    int64_t       out_w        = output_shape[1];
    const int64_t out_h        = output_count / out_w;
    const int64_t wb_ic_divide = (7 * ic + 16 - 1) / 16;
    int64_t       in_stride_0  = in_stride[0];

    SPE_ASSERT(wb_ic_divide == 2);  // for ic == 4
    if ((0 == out_w % 16) && (32 <= out_w)) {
        src += (output_start / out_w) * 2 * in_stride[0];
        _spe_im2col_pack_2d_x8_khx8_s2x2_d1x1_m32n16(src, dst, out_h, out_w, in_stride_0, out_stride[0], 7);
    } else {
        _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m32n16_intrinsic(src, dst, in_stride[0], in_stride[1], out_stride[0],
                                                               out_stride[1], output_shape[1], output_start,
                                                               output_count, padding_value);
    }
}

// output of [mb kb] is [16x16]
template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    16, 16,
    7, 8,
    2, 2,
    1, 1>(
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
    int8_t * src = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    // TODO pack pad, ceil(output_count / mb) * mb - output_count
    auto padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        _spe_im2col_pack_2d_padded_fallback<int8_t, 16, 16, 7, 8, 2, 2, 1, 1>(
            src, dst, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
            output_start, output_count, pad_raw);
        return;
    }

    SPE_ASSERT(in_stride[1] == 4);
    SPE_ASSERT(output_shape[1] > 0);
    SPE_ASSERT(output_count > 0 && output_count % 16 == 0);
    SPE_ASSERT(output_start >= 0 && output_start <= output_shape[0] * output_shape[1] - output_count);

    const int64_t ic           = in_stride[1] / sizeof(int8_t);
    const int64_t out_h        = output_count / output_shape[1];
    const int64_t out_w        = output_shape[1] * ic;
    const int64_t wb_ic_divide = (7 * ic + 16 - 1) / 16;
    int64_t       in_stride_0  = in_stride[0];
    SPE_ASSERT(wb_ic_divide == 2);  // for ic == 4

    if (0 == output_shape[1] % 16) {
        src += (output_start / output_shape[1]) * 2 * in_stride[0];
        _spe_im2col_pack_2d_x8_khx8_s2x2_d1x1_m16n16(src, dst, out_h, output_shape[1], in_stride[0], out_stride[0], 7);
    } else {
        _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m16n16_intrinsic(src, dst, in_stride[0], in_stride[1], out_stride[0],
                                                               out_stride[1], output_shape[1], output_start,
                                                               output_count, padding_value);
    }
}

template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    32, 16,
    6, 8,
    2, 2,
    1, 1>(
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
    int8_t * src = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    // TODO pack pad, ceil(output_count / mb) * mb - output_count
    auto padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        _spe_im2col_pack_2d_padded_fallback<int8_t, 32, 16, 6, 8, 2, 2, 1, 1>(
            src, dst, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
            output_start, output_count, pad_raw);
        return;
    }

    SPE_ASSERT(in_stride[1] == 4);
    SPE_ASSERT(output_shape[1] > 0);
    SPE_ASSERT(output_count > 0 && output_count % 32 == 0);
    SPE_ASSERT(output_start >= 0 && output_start <= output_shape[0] * output_shape[1] - output_count);

    const int64_t ic           = in_stride[1] / sizeof(int8_t);
    int64_t       out_w        = output_shape[1];
    const int64_t out_h        = output_count / out_w;
    const int64_t wb_ic_divide = (6 * ic + 16 - 1) / 16;
    int64_t       in_stride_0  = in_stride[0];

    SPE_ASSERT(wb_ic_divide == 2);  // for ic == 4
    if ((0 == out_w % 16) && (32 <= out_w)) {
        src += (output_start / out_w) * 2 * in_stride[0];
        _spe_im2col_pack_2d_x8_khx8_s2x2_d1x1_m32n16(src, dst, out_h, out_w, in_stride_0, out_stride[0], 6);
    } else {
        _spe_im2col_pack_2d_x8_k6x8_s2x2_d1x1_m32n16_intrinsic(src, dst, in_stride[0], in_stride[1], out_stride[0],
                                                               out_stride[1], output_shape[1], output_start,
                                                               output_count, padding_value);
    }
}

// output of [mb kb] is [16x16]
template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    16, 16,
    6, 8,
    2, 2,
    1, 1>(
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
    int8_t * src = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    // TODO pack pad, ceil(output_count / mb) * mb - output_count
    auto padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        _spe_im2col_pack_2d_padded_fallback<int8_t, 16, 16, 6, 8, 2, 2, 1, 1>(
            src, dst, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
            output_start, output_count, pad_raw);
        return;
    }

    SPE_ASSERT(in_stride[1] == 4);
    SPE_ASSERT(output_shape[1] > 0);
    SPE_ASSERT(output_count > 0 && output_count % 16 == 0);
    SPE_ASSERT(output_start >= 0 && output_start <= output_shape[0] * output_shape[1] - output_count);

    const int64_t ic           = in_stride[1] / sizeof(int8_t);
    int64_t       out_w        = output_shape[1];
    const int64_t out_h        = output_count / out_w;
    const int64_t wb_ic_divide = (6 * ic + 16 - 1) / 16;

    SPE_ASSERT(wb_ic_divide == 2);  // for ic == 4
    if (0 == out_w % 16) {
        src += (output_start / out_w) * 2 * in_stride[0];
        _spe_im2col_pack_2d_x8_khx8_s2x2_d1x1_m16n16(src, dst, out_h, out_w, in_stride[0], out_stride[0], 6);
    } else {
        _spe_im2col_pack_2d_x8_k6x8_s2x2_d1x1_m16n16_intrinsic(src, dst, in_stride[0], in_stride[1], out_stride[0],
                                                               out_stride[1], output_shape[1], output_start,
                                                               output_count, padding_value);
    }
}

// output of [mb kb] is [32x16]
template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    32, 16,
    3, 4,
    2, 2,
    1, 1>(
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
    int8_t * src = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    // TODO pack pad, ceil(output_count / mb) * mb - output_count
    auto padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        _spe_im2col_pack_2d_padded_fallback<int8_t, 32, 16, 3, 4, 2, 2, 1, 1>(
            src, dst, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
            output_start, output_count, pad_raw);
        return;
    }

    SPE_ASSERT(in_stride[1] == 4);
    SPE_ASSERT(output_shape[1] > 0);
    SPE_ASSERT(output_count > 0 && output_count % 32 == 0);
    SPE_ASSERT(output_start >= 0 && output_start <= output_shape[0] * output_shape[1] - output_count);

    const int64_t ic           = in_stride[1] / sizeof(int8_t);
    int64_t       out_w        = output_shape[1];
    const int64_t out_h        = output_count / out_w;
    const int64_t wb_ic_divide = (4 * ic + 16 - 1) / 16;
    int64_t       in_stride_0  = in_stride[0];
    int64_t       out_stride_0 = out_stride[0];

    SPE_ASSERT(wb_ic_divide == 1);  // for ic == 4
    if ((0 == out_w % 16) && (32 <= out_w)) {
        src += (output_start / out_w) * 2 * in_stride[0];
        _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m32n16(src, dst, out_h, out_w, in_stride_0, out_stride_0);
    } else {
        _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m32n16_intrinsic(src, dst, in_stride[0], in_stride[1], out_stride[0],
                                                               out_stride[1], output_shape[1], output_start,
                                                               output_count, padding_value);
    }
}

// output of [mb kb] is [16x16]
template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    16, 16,
    3, 4,
    2, 2,
    1, 1>(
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
    int8_t * src = reinterpret_cast<int8_t *>(in) + in_offset;
    int8_t * dst = reinterpret_cast<int8_t *>(out) + out_offset;

    // TODO pack pad, ceil(output_count / mb) * mb - output_count
    auto padding_value = (reinterpret_cast<const int8_t *>(pad_raw))[0];

    if (pad_left != 0 || pad_right != 0 || pad_top != 0 || pad_bottom != 0) {
        _spe_im2col_pack_2d_padded_fallback<int8_t, 16, 16, 3, 4, 2, 2, 1, 1>(
            src, dst, in_stride, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top, pad_bottom,
            output_start, output_count, pad_raw);
        return;
    }

    SPE_ASSERT(in_stride[1] == 4);
    SPE_ASSERT(output_shape[1] > 0);
    SPE_ASSERT(output_count > 0 && output_count % 16 == 0);
    SPE_ASSERT(output_start >= 0 && output_start <= output_shape[0] * output_shape[1] - output_count);

    const int64_t ic           = in_stride[1] / sizeof(int8_t);
    int64_t       out_w        = output_shape[1];
    const int64_t out_h        = output_count / out_w;
    const int64_t wb_ic_divide = (4 * ic + 16 - 1) / 16;

    SPE_ASSERT(wb_ic_divide == 1);  // for ic == 4
    if (0 == out_w % 16) {
        src += (output_start / out_w) * 2 * in_stride[0];
        _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m16n16(src, dst, out_h, out_w, in_stride[0], out_stride[0]);
    } else {
        _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m16n16_intrinsic(src, dst, in_stride[0], in_stride[1], out_stride[0],
                                                               out_stride[1], output_shape[1], output_start,
                                                               output_count, padding_value);
    }
}

template <>
void spe_im2col_pack_2d<
    sizeof(int8_t), sizeof(int8_t),
    16, 16,
    3, 3,
    2, 2,
    1, 1>(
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
    _spe_im2col_pack_2d_3x3_s2x2_d1x1_mb16_kb<int8_t, 16>(
        in, in_offset, in_stride, out, out_offset, out_stride, input_shape, output_shape, pad_left, pad_right, pad_top,
        pad_bottom, output_start, output_count, pad_raw);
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

    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    struct spe_im2col_pack_2d_dispatch_entry_t {
        size_t                          vector_info;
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
        {   128,
            sizeof(int8_t), sizeof(int8_t),
            32, 16,
            { 7, 8 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 32, 16, 7, 8, 2, 2, 1, 1> },

        {   128,
            sizeof(int8_t), sizeof(int8_t),
            16, 16,
            { 7, 8 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 7, 8, 2, 2, 1, 1> },

        {   128,
            sizeof(int8_t), sizeof(int8_t),
            32, 16,
            { 6, 8 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 32, 16, 6, 8, 2, 2, 1, 1> },

        {   128,
            sizeof(int8_t), sizeof(int8_t),
            16, 16,
            { 6, 8 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 6, 8, 2, 2, 1, 1> },

        {   128,
            sizeof(int8_t), sizeof(int8_t),
            32, 16,
            { 3, 4 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 32, 16, 3, 4, 2, 2, 1, 1> },

        {   128,
            sizeof(int8_t), sizeof(int8_t),
            16, 16,
            { 3, 4 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 3, 4, 2, 2, 1, 1> },

        {   128,
            sizeof(int8_t), sizeof(int8_t),
            16, 16,
            { 3, 3 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(int8_t), sizeof(int8_t), 16, 16, 3, 3, 2, 2, 1, 1> },

        {   128,
            sizeof(_spe_fp16_), sizeof(_spe_fp16_),
            16, 8,
            { 3, 3 },
            { 2, 2 },
            { 1, 1 },
            spe_im2col_pack_2d<sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8, 3, 3, 2, 2, 1, 1> },
    };
    // clang-format on

    for (const auto & entry : func_table) {
        if (entry.vector_info == arch_info.fields.vector_info &&
            entry.in_element_bytes == in_element_bytes &&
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
}  // namespace mlir::speir::spekernel::ime2
