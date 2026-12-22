// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m32n16_intrinsic(void *        input_ptr,
                                                                               void *        output_ptr,
                                                                               const int64_t in_stride_0,
                                                                               const int64_t in_stride_1,
                                                                               const int64_t out_stride_0,
                                                                               const int64_t out_stride_1,
                                                                               const int64_t out_w,  //out_shape[1]
                                                                               int64_t       output_start,
                                                                               int64_t       output_count,
                                                                               int8_t        padding_value) {
    const int64_t mb           = 32;
    const int64_t nb           = 16;
    int64_t       mci          = 0;
    int64_t       kernel_h     = 7;
    const int64_t wb_ic        = 8 * in_stride_1 / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + 15) / 16;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 1024) {
        size_t  avl = out_w;
        size_t  vl  = __riscv_vsetvl_e64m1(16);
        int64_t i   = 0;
        for (int64_t mz = output_start; mz < output_start + output_count; mz += mb, mci++) {
            int64_t stride_h = 2;
            int64_t stride_w = 2;
            int64_t mz_next  = mz + mb - 1;
            int64_t oh_ori   = mz / out_w;
            int64_t oh_next  = mz_next / out_w;

            if (oh_next <= oh_ori) {
                int64_t ow_ori          = mz % out_w;
                int64_t iw              = ow_ori * stride_w;
                auto *  output_tile_ptr = reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0;
                int64_t ih              = oh_ori * stride_h;
                auto *  input_w_ptr     = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;

                auto * input_k_ptr  = input_w_ptr;
                auto * output_k_ptr = output_tile_ptr;
                for (int64_t k = 0; k < wb_ic_divide; k++, input_k_ptr += 16, output_k_ptr += out_stride_1) {
                    auto * in_16row_ptr  = input_k_ptr;
                    auto * out_16row_ptr = output_k_ptr;
                    for (int64_t k = 0; k < 2; k++, in_16row_ptr += 128, out_16row_ptr += 256) {
                        vint64m1_t h0   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr), vl);
                        vint64m1_t h0_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + 8), vl);
                        vint64m1_t h1   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 1), vl);
                        vint64m1_t h1_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 1 + 8), vl);
                        vint64m1_t h2   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 2), vl);
                        vint64m1_t h2_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 2 + 8), vl);
                        vint64m1_t h3   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 3), vl);
                        vint64m1_t h3_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 3 + 8), vl);
                        vint64m1_t h4   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 4), vl);
                        vint64m1_t h4_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 4 + 8), vl);
                        vint64m1_t h5   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 5), vl);
                        vint64m1_t h5_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 5 + 8), vl);
                        vint64m1_t h6   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 6), vl);
                        vint64m1_t h6_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 6 + 8), vl);

                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr), 16, h0, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + 8), 16, h0_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide), 16, h1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide + 8), 16, h1_1,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 2), 16, h2,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 2 + 8), 16,
                                               h2_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 3), 16, h3,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 3 + 8), 16,
                                               h3_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 4), 16, h4,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 4 + 8), 16,
                                               h4_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 5), 16, h5,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 5 + 8), 16,
                                               h5_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 6), 16, h6,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 6 + 8), 16,
                                               h6_1, vl);
                    }
                }
            } else {
                for (int64_t mbi = 0; mbi < mb; mbi++) {
                    int64_t mzi = mz + mbi;
                    int64_t oh  = mzi / out_w;
                    int64_t ow  = mzi % out_w;
                    int64_t ih  = oh * stride_h;
                    int64_t iw  = ow * stride_w;
                    // => [kc, mb, nb]
                    auto *  output_tile_ptr =
                        reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0 + mbi * nb * sizeof(int8_t);
                    auto * input_w_ptr = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;
                    for (int64_t kh = 0; kh < kernel_h;
                         kh++, input_w_ptr += in_stride_0, output_tile_ptr += wb_ic_divide * out_stride_1) {
                        // => [wb_ic_divide, 1, nb]
                        auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                        auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                        for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                            for (int64_t nbi = 0; nbi < nb; nbi++) {
                                if ((wb_ic_i * nb + nbi) >= wb_ic) {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = padding_value;
                                } else {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = input_w_data[wb_ic_i * nb + nbi];
                                }
                            }
                        }
                    }
                }
                //}
            }
        }
    } else {
    }
#endif
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m16n16_intrinsic(void *        input_ptr,
                                                                               void *        output_ptr,
                                                                               const int64_t in_stride_0,
                                                                               const int64_t in_stride_1,
                                                                               const int64_t out_stride_0,
                                                                               const int64_t out_stride_1,
                                                                               const int64_t out_w,  //out_shape[1]
                                                                               int64_t       output_start,
                                                                               int64_t       output_count,
                                                                               int8_t        padding_value) {
    const int64_t mb           = 16;
    const int64_t nb           = 16;
    int64_t       mci          = 0;
    int64_t       kernel_h     = 7;
    const int64_t wb_ic        = 8 * in_stride_1 / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + 15) / 16;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 1024) {
        size_t  avl = out_w;
        size_t  vl  = __riscv_vsetvl_e64m1(16);
        int64_t i   = 0;
        for (int64_t mz = output_start; mz < output_start + output_count; mz += mb, mci++) {
            int64_t stride_h = 2;
            int64_t stride_w = 2;
            int64_t mz_next  = mz + mb - 1;
            int64_t oh_ori   = mz / out_w;
            int64_t oh_next  = mz_next / out_w;

            if (oh_next <= oh_ori) {
                int64_t ow_ori          = mz % out_w;
                int64_t iw              = ow_ori * stride_w;
                auto *  output_tile_ptr = reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0;
                int64_t ih              = oh_ori * stride_h;
                auto *  input_w_ptr     = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;

                auto * input_k_ptr  = input_w_ptr;
                auto * output_k_ptr = output_tile_ptr;
                for (int64_t k = 0; k < wb_ic_divide; k++, input_k_ptr += 16, output_k_ptr += out_stride_1) {
                    vint64m1_t h0   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr), vl);
                    vint64m1_t h0_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + 8), vl);
                    vint64m1_t h1   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 1), vl);
                    vint64m1_t h1_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 1 + 8), vl);
                    vint64m1_t h2   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 2), vl);
                    vint64m1_t h2_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 2 + 8), vl);
                    vint64m1_t h3   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 3), vl);
                    vint64m1_t h3_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 3 + 8), vl);
                    vint64m1_t h4   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 4), vl);
                    vint64m1_t h4_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 4 + 8), vl);
                    vint64m1_t h5   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 5), vl);
                    vint64m1_t h5_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 5 + 8), vl);
                    vint64m1_t h6   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 6), vl);
                    vint64m1_t h6_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 6 + 8), vl);

                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr), 16, h0, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + 8), 16, h0_1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide), 16, h1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide + 8), 16, h1_1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 2), 16, h2, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 2 + 8), 16, h2_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 3), 16, h3, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 3 + 8), 16, h3_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 4), 16, h4, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 4 + 8), 16, h4_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 5), 16, h5, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 5 + 8), 16, h5_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 6), 16, h6, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 6 + 8), 16, h6_1,
                                           vl);
                }
            } else {
                for (int64_t mbi = 0; mbi < mb; mbi++) {
                    int64_t mzi = mz + mbi;
                    int64_t oh  = mzi / out_w;
                    int64_t ow  = mzi % out_w;
                    int64_t ih  = oh * stride_h;
                    int64_t iw  = ow * stride_w;
                    // => [kc, mb, nb]
                    auto *  output_tile_ptr =
                        reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0 + mbi * nb * sizeof(int8_t);
                    auto * input_w_ptr = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;
                    for (int64_t kh = 0; kh < kernel_h;
                         kh++, input_w_ptr += in_stride_0, output_tile_ptr += wb_ic_divide * out_stride_1) {
                        // => [wb_ic_divide, 1, nb]
                        auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                        auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                        for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                            for (int64_t nbi = 0; nbi < nb; nbi++) {
                                if ((wb_ic_i * nb + nbi) >= wb_ic) {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = padding_value;
                                } else {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = input_w_data[wb_ic_i * nb + nbi];
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
    }
#endif
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k6x8_s2x2_d1x1_m32n16_intrinsic(void *        input_ptr,
                                                                               void *        output_ptr,
                                                                               const int64_t in_stride_0,
                                                                               const int64_t in_stride_1,
                                                                               const int64_t out_stride_0,
                                                                               const int64_t out_stride_1,
                                                                               const int64_t out_w,  //out_shape[1]
                                                                               int64_t       output_start,
                                                                               int64_t       output_count,
                                                                               int8_t        padding_value) {
    const int64_t mb           = 32;
    const int64_t nb           = 16;
    int64_t       mci          = 0;
    int64_t       kernel_h     = 6;
    const int64_t wb_ic        = 8 * in_stride_1 / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + 15) / 16;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 1024) {
        size_t  avl = out_w;
        size_t  vl  = __riscv_vsetvl_e64m1(16);
        int64_t i   = 0;
        for (int64_t mz = output_start; mz < output_start + output_count; mz += mb, mci++) {
            int64_t stride_h = 2;
            int64_t stride_w = 2;
            int64_t mz_next  = mz + mb - 1;
            int64_t oh_ori   = mz / out_w;
            int64_t oh_next  = mz_next / out_w;

            if (oh_next <= oh_ori) {
                int64_t ow_ori          = mz % out_w;
                int64_t iw              = ow_ori * stride_w;
                auto *  output_tile_ptr = reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0;
                int64_t ih              = oh_ori * stride_h;
                auto *  input_w_ptr     = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;

                auto * input_k_ptr  = input_w_ptr;
                auto * output_k_ptr = output_tile_ptr;
                for (int64_t k = 0; k < wb_ic_divide; k++, input_k_ptr += 16, output_k_ptr += out_stride_1) {
                    auto * in_16row_ptr  = input_k_ptr;
                    auto * out_16row_ptr = output_k_ptr;
                    for (int64_t k = 0; k < 2; k++, in_16row_ptr += 128, out_16row_ptr += 256) {
                        vint64m1_t h0   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr), vl);
                        vint64m1_t h0_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + 8), vl);
                        vint64m1_t h1   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 1), vl);
                        vint64m1_t h1_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 1 + 8), vl);
                        vint64m1_t h2   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 2), vl);
                        vint64m1_t h2_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 2 + 8), vl);
                        vint64m1_t h3   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 3), vl);
                        vint64m1_t h3_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 3 + 8), vl);
                        vint64m1_t h4   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 4), vl);
                        vint64m1_t h4_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 4 + 8), vl);
                        vint64m1_t h5   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 5), vl);
                        vint64m1_t h5_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 5 + 8), vl);

                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr), 16, h0, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + 8), 16, h0_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide), 16, h1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide + 8), 16, h1_1,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 2), 16, h2,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 2 + 8), 16,
                                               h2_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 3), 16, h3,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 3 + 8), 16,
                                               h3_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 4), 16, h4,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 4 + 8), 16,
                                               h4_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 5), 16, h5,
                                               vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * wb_ic_divide * 5 + 8), 16,
                                               h5_1, vl);
                    }
                }
            } else {
                for (int64_t mbi = 0; mbi < mb; mbi++) {
                    int64_t mzi = mz + mbi;
                    int64_t oh  = mzi / out_w;
                    int64_t ow  = mzi % out_w;
                    int64_t ih  = oh * stride_h;
                    int64_t iw  = ow * stride_w;
                    // => [kc, mb, nb]
                    auto *  output_tile_ptr =
                        reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0 + mbi * nb * sizeof(int8_t);
                    auto * input_w_ptr = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;
                    for (int64_t kh = 0; kh < kernel_h;
                         kh++, input_w_ptr += in_stride_0, output_tile_ptr += wb_ic_divide * out_stride_1) {
                        // => [wb_ic_divide, 1, nb]
                        auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                        auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                        for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                            for (int64_t nbi = 0; nbi < nb; nbi++) {
                                if ((wb_ic_i * nb + nbi) >= wb_ic) {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = padding_value;
                                } else {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = input_w_data[wb_ic_i * nb + nbi];
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
    }
#endif
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k6x8_s2x2_d1x1_m16n16_intrinsic(void *        input_ptr,
                                                                               void *        output_ptr,
                                                                               const int64_t in_stride_0,
                                                                               const int64_t in_stride_1,
                                                                               const int64_t out_stride_0,
                                                                               const int64_t out_stride_1,
                                                                               const int64_t out_w,  //out_shape[1]
                                                                               int64_t       output_start,
                                                                               int64_t       output_count,
                                                                               int8_t        padding_value) {
    const int64_t mb           = 16;
    const int64_t nb           = 16;
    int64_t       mci          = 0;
    int64_t       kernel_h     = 6;
    const int64_t wb_ic        = 8 * in_stride_1 / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + 15) / 16;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 1024) {
        size_t  avl = out_w;
        size_t  vl  = __riscv_vsetvl_e64m1(16);
        int64_t i   = 0;
        for (int64_t mz = output_start; mz < output_start + output_count; mz += mb, mci++) {
            int64_t stride_h = 2;
            int64_t stride_w = 2;
            int64_t mz_next  = mz + mb - 1;
            int64_t oh_ori   = mz / out_w;
            int64_t oh_next  = mz_next / out_w;

            if (oh_next <= oh_ori) {
                int64_t ow_ori          = mz % out_w;
                int64_t iw              = ow_ori * stride_w;
                auto *  output_tile_ptr = reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0;
                int64_t ih              = oh_ori * stride_h;
                auto *  input_w_ptr     = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;

                auto * input_k_ptr  = input_w_ptr;
                auto * output_k_ptr = output_tile_ptr;
                for (int64_t k = 0; k < wb_ic_divide; k++, input_k_ptr += 16, output_k_ptr += out_stride_1) {
                    vint64m1_t h0   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr), vl);
                    vint64m1_t h0_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + 8), vl);
                    vint64m1_t h1   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 1), vl);
                    vint64m1_t h1_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 1 + 8), vl);
                    vint64m1_t h2   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 2), vl);
                    vint64m1_t h2_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 2 + 8), vl);
                    vint64m1_t h3   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 3), vl);
                    vint64m1_t h3_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 3 + 8), vl);
                    vint64m1_t h4   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 4), vl);
                    vint64m1_t h4_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 4 + 8), vl);
                    vint64m1_t h5   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 5), vl);
                    vint64m1_t h5_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 5 + 8), vl);

                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr), 16, h0, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + 8), 16, h0_1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide), 16, h1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide + 8), 16, h1_1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 2), 16, h2, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 2 + 8), 16, h2_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 3), 16, h3, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 3 + 8), 16, h3_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 4), 16, h4, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 4 + 8), 16, h4_1,
                                           vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 5), 16, h5, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * wb_ic_divide * 5 + 8), 16, h5_1,
                                           vl);
                }
            } else {
                for (int64_t mbi = 0; mbi < mb; mbi++) {
                    int64_t mzi = mz + mbi;
                    int64_t oh  = mzi / out_w;
                    int64_t ow  = mzi % out_w;
                    int64_t ih  = oh * stride_h;
                    int64_t iw  = ow * stride_w;
                    // => [kc, mb, nb]
                    auto *  output_tile_ptr =
                        reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0 + mbi * nb * sizeof(int8_t);
                    auto * input_w_ptr = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;
                    for (int64_t kh = 0; kh < kernel_h;
                         kh++, input_w_ptr += in_stride_0, output_tile_ptr += wb_ic_divide * out_stride_1) {
                        // => [wb_ic_divide, 1, nb]
                        auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                        auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                        for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                            for (int64_t nbi = 0; nbi < nb; nbi++) {
                                if ((wb_ic_i * nb + nbi) >= wb_ic) {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = padding_value;
                                } else {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = input_w_data[wb_ic_i * nb + nbi];
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
    }
#endif
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m32n16_intrinsic(void *        input_ptr,
                                                                               void *        output_ptr,
                                                                               const int64_t in_stride_0,
                                                                               const int64_t in_stride_1,
                                                                               const int64_t out_stride_0,
                                                                               const int64_t out_stride_1,
                                                                               const int64_t out_w,  //out_shape[1]
                                                                               int64_t       output_start,
                                                                               int64_t       output_count,
                                                                               int8_t        padding_value) {
    const int64_t mb           = 32;
    const int64_t nb           = 16;
    int64_t       stride_h     = 2;
    int64_t       stride_w     = 2;
    int64_t       mci          = 0;
    int64_t       kernel_h     = 3;
    const int64_t wb_ic        = 4 * in_stride_1 / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + 15) / 16;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 1024) {
        size_t  avl = out_w;
        size_t  vl  = __riscv_vsetvl_e64m1(16);
        int64_t i   = 0;
        for (int64_t mz = output_start; mz < output_start + output_count; mz += mb, mci++) {
            int64_t mz_next = mz + mb - 1;
            int64_t oh_ori  = mz / out_w;
            int64_t oh_next = mz_next / out_w;

            if (oh_next <= oh_ori) {
                int64_t ow_ori          = mz % out_w;
                int64_t iw              = ow_ori * stride_w;
                auto *  output_tile_ptr = reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0;
                int64_t ih              = oh_ori * stride_h;
                auto *  input_w_ptr     = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;

                auto * input_k_ptr  = input_w_ptr;
                auto * output_k_ptr = output_tile_ptr;
                for (int64_t k = 0; k < wb_ic_divide; k++, input_k_ptr += 16, output_k_ptr += out_stride_1) {
                    auto * in_16row_ptr  = input_k_ptr;
                    auto * out_16row_ptr = output_k_ptr;
                    for (int64_t k = 0; k < 2; k++, in_16row_ptr += 128, out_16row_ptr += 256) {
                        vint64m1_t h0   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr), vl);
                        vint64m1_t h0_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + 8), vl);
                        vint64m1_t h1   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 1), vl);
                        vint64m1_t h1_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 1 + 8), vl);
                        vint64m1_t h2   = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 2), vl);
                        vint64m1_t h2_1 = __riscv_vle64_v_i64m1((int64_t *) (in_16row_ptr + in_stride_0 * 2 + 8), vl);

                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr), 16, h0, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + 8), 16, h0_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1), 16, h1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 + 8), 16, h1_1, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * 2), 16, h2, vl);
                        __riscv_vsse64_v_i64m1((int64_t *) (out_16row_ptr + out_stride_1 * 2 + 8), 16, h2_1, vl);
                    }
                }
            } else {
                for (int64_t mbi = 0; mbi < mb; mbi++) {
                    int64_t mzi = mz + mbi;
                    int64_t oh  = mzi / out_w;
                    int64_t ow  = mzi % out_w;
                    int64_t ih  = oh * stride_h;
                    int64_t iw  = ow * stride_w;
                    // => [kc, mb, nb]
                    auto *  output_tile_ptr =
                        reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0 + mbi * nb * sizeof(int8_t);
                    auto * input_w_ptr = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;
                    for (int64_t kh = 0; kh < kernel_h;
                         kh++, input_w_ptr += in_stride_0, output_tile_ptr += wb_ic_divide * out_stride_1) {
                        // => [wb_ic_divide, 1, nb]
                        auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                        auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                        for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                            for (int64_t nbi = 0; nbi < nb; nbi++) {
                                if ((wb_ic_i * nb + nbi) >= wb_ic) {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = padding_value;
                                } else {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = input_w_data[wb_ic_i * nb + nbi];
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
    }
#endif
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m16n16_intrinsic(void *        input_ptr,
                                                                               void *        output_ptr,
                                                                               const int64_t in_stride_0,
                                                                               const int64_t in_stride_1,
                                                                               const int64_t out_stride_0,
                                                                               const int64_t out_stride_1,
                                                                               const int64_t out_w,  //out_shape[1]
                                                                               int64_t       output_start,
                                                                               int64_t       output_count,
                                                                               int8_t        padding_value) {
    const int64_t mb           = 16;
    const int64_t nb           = 16;
    int64_t       stride_h     = 2;
    int64_t       stride_w     = 2;
    int64_t       mci          = 0;
    int64_t       kernel_h     = 3;
    const int64_t wb_ic        = 4 * in_stride_1 / sizeof(int8_t);
    const int64_t wb_ic_divide = (wb_ic + 15) / 16;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic)
    size_t vlen = __riscv_vsetvlmax_e8m1() * 8;
    if (vlen == 1024) {
        size_t  avl = out_w;
        size_t  vl  = __riscv_vsetvl_e64m1(16);
        int64_t i   = 0;
        for (int64_t mz = output_start; mz < output_start + output_count; mz += mb, mci++) {
            int64_t mz_next = mz + mb - 1;
            int64_t oh_ori  = mz / out_w;
            int64_t oh_next = mz_next / out_w;

            if (oh_next <= oh_ori) {
                int64_t ow_ori          = mz % out_w;
                int64_t iw              = ow_ori * stride_w;
                auto *  output_tile_ptr = reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0;
                int64_t ih              = oh_ori * stride_h;
                auto *  input_w_ptr     = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;

                auto * input_k_ptr  = input_w_ptr;
                auto * output_k_ptr = output_tile_ptr;
                for (int64_t k = 0; k < wb_ic_divide; k++, input_k_ptr += 16, output_k_ptr += out_stride_1) {
                    vint64m1_t h0   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr), vl);
                    vint64m1_t h0_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + 8), vl);
                    vint64m1_t h1   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 1), vl);
                    vint64m1_t h1_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 1 + 8), vl);
                    vint64m1_t h2   = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 2), vl);
                    vint64m1_t h2_1 = __riscv_vle64_v_i64m1((int64_t *) (input_k_ptr + in_stride_0 * 2 + 8), vl);

                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr), 16, h0, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + 8), 16, h0_1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1), 16, h1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 + 8), 16, h1_1, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * 2), 16, h2, vl);
                    __riscv_vsse64_v_i64m1((int64_t *) (output_k_ptr + out_stride_1 * 2 + 8), 16, h2_1, vl);
                }
            } else {
                for (int64_t mbi = 0; mbi < mb; mbi++) {
                    int64_t mzi = mz + mbi;
                    int64_t oh  = mzi / out_w;
                    int64_t ow  = mzi % out_w;
                    int64_t ih  = oh * stride_h;
                    int64_t iw  = ow * stride_w;
                    // => [kc, mb, nb]
                    auto *  output_tile_ptr =
                        reinterpret_cast<int8_t *>(output_ptr) + mci * out_stride_0 + mbi * nb * sizeof(int8_t);
                    auto * input_w_ptr = reinterpret_cast<int8_t *>(input_ptr) + ih * in_stride_0 + iw * in_stride_1;
                    for (int64_t kh = 0; kh < kernel_h;
                         kh++, input_w_ptr += in_stride_0, output_tile_ptr += wb_ic_divide * out_stride_1) {
                        // => [wb_ic_divide, 1, nb]
                        auto * input_w_data     = reinterpret_cast<int8_t *>(input_w_ptr);
                        auto * output_tile_data = reinterpret_cast<int8_t *>(output_tile_ptr);
                        for (int64_t wb_ic_i = 0; wb_ic_i < wb_ic_divide; wb_ic_i++) {
                            for (int64_t nbi = 0; nbi < nb; nbi++) {
                                if ((wb_ic_i * nb + nbi) >= wb_ic) {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = padding_value;
                                } else {
                                    output_tile_data[wb_ic_i * out_stride_1 + nbi] = input_w_data[wb_ic_i * nb + nbi];
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
    }
#endif
}

}  // namespace mlir::speir::spekernel::ime2
