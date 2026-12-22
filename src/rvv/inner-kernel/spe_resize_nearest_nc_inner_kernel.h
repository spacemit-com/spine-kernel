// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_resize_nearest_nc_s8_2d_sh2_sw2(const int8_t * in,
                                                             int8_t *       out0,
                                                             int8_t *       out1,
                                                             int8_t *       out2,
                                                             int8_t *       out3,
                                                             int64_t        cblock,
                                                             int64_t &      vl) {
    vl                = __riscv_vsetvl_e8m4(cblock);
    vint8m4_t vec_src = __riscv_vle8_v_i8m4(in, vl);
    __riscv_vse8_v_i8m4(out0, vec_src, vl);
    __riscv_vse8_v_i8m4(out1, vec_src, vl);
    __riscv_vse8_v_i8m4(out2, vec_src, vl);
    __riscv_vse8_v_i8m4(out3, vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_f32_2d_sh2_sw2(const float * in,
                                                              float *       out0,
                                                              float *       out1,
                                                              float *       out2,
                                                              float *       out3,
                                                              int64_t       cblock,
                                                              int64_t &     vl) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_src = __riscv_vle32_v_f32m4(in, vl);
    __riscv_vse32_v_f32m4(out0, vec_src, vl);
    __riscv_vse32_v_f32m4(out1, vec_src, vl);
    __riscv_vse32_v_f32m4(out2, vec_src, vl);
    __riscv_vse32_v_f32m4(out3, vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_s8_2d_sh4_sw4(const int8_t * in,
                                                             int8_t *       out,
                                                             int64_t        output_w,
                                                             int64_t        output_stride,
                                                             int64_t        cblock,
                                                             int64_t &      vl) {
    vl                = __riscv_vsetvl_e8m4(cblock);
    vint8m4_t vec_src = __riscv_vle8_v_i8m4(in, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (0 * output_w + 0), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (0 * output_w + 1), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (0 * output_w + 2), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (0 * output_w + 3), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (1 * output_w + 0), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (1 * output_w + 1), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (1 * output_w + 2), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (1 * output_w + 3), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (2 * output_w + 0), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (2 * output_w + 1), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (2 * output_w + 2), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (2 * output_w + 3), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (3 * output_w + 0), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (3 * output_w + 1), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (3 * output_w + 2), vec_src, vl);
    __riscv_vse8_v_i8m4(out + output_stride * (3 * output_w + 3), vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_f32_2d_sh4_sw4(const float * in,
                                                              int8_t *      out,
                                                              int64_t       output_w,
                                                              int64_t       output_stride,
                                                              int64_t       cblock,
                                                              int64_t &     vl) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_src = __riscv_vle32_v_f32m4(in, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (0 * output_w + 0)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (0 * output_w + 1)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (0 * output_w + 2)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (0 * output_w + 3)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (1 * output_w + 0)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (1 * output_w + 1)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (1 * output_w + 2)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (1 * output_w + 3)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (2 * output_w + 0)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (2 * output_w + 1)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (2 * output_w + 2)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (2 * output_w + 3)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (3 * output_w + 0)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (3 * output_w + 1)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (3 * output_w + 2)), vec_src, vl);
    __riscv_vse32_v_f32m4((float *) (out + output_stride * (3 * output_w + 3)), vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_f16_2d_sh4_sw4(const void * in,
                                                              int8_t *     out,
                                                              int64_t      output_w,
                                                              int64_t      output_stride,
                                                              int64_t      cblock,
                                                              int64_t &    vl) {
    vl = __riscv_vsetvl_e16m4(cblock);
    __asm__ volatile(
        "mv                     s1, %[dst0]                     \n\t"
        "mv                     s2, %[dst1]                     \n\t"
        "mv                     s3, %[dst2]                     \n\t"
        "mv                     s4, %[dst3]                     \n\t"
        "vsetvli                t0, %[len], e16, m4, tu, mu     \n\t"
        "vle16.v                v0, (%[in])                     \n\t"
        "vse16.v                v0, (s1)                        \n\t"
        "vse16.v                v0, (s2)                        \n\t"
        "vse16.v                v0, (s3)                        \n\t"
        "vse16.v                v0, (s4)                        \n\t"
        "add                    s1, s1, %[dst_off]              \n\t"
        "add                    s2, s2, %[dst_off]              \n\t"
        "add                    s3, s3, %[dst_off]              \n\t"
        "add                    s4, s4, %[dst_off]              \n\t"
        "vle16.v                v0, (%[in])                     \n\t"
        "vse16.v                v0, (s1)                        \n\t"
        "vse16.v                v0, (s2)                        \n\t"
        "vse16.v                v0, (s3)                        \n\t"
        "vse16.v                v0, (s4)                        \n\t"
        "add                    s1, s1, %[dst_off]              \n\t"
        "add                    s2, s2, %[dst_off]              \n\t"
        "add                    s3, s3, %[dst_off]              \n\t"
        "add                    s4, s4, %[dst_off]              \n\t"
        "vle16.v                v0, (%[in])                     \n\t"
        "vse16.v                v0, (s1)                        \n\t"
        "vse16.v                v0, (s2)                        \n\t"
        "vse16.v                v0, (s3)                        \n\t"
        "vse16.v                v0, (s4)                        \n\t"
        "add                    s1, s1, %[dst_off]              \n\t"
        "add                    s2, s2, %[dst_off]              \n\t"
        "add                    s3, s3, %[dst_off]              \n\t"
        "add                    s4, s4, %[dst_off]              \n\t"
        "vle16.v                v0, (%[in])                     \n\t"
        "vse16.v                v0, (s1)                        \n\t"
        "vse16.v                v0, (s2)                        \n\t"
        "vse16.v                v0, (s3)                        \n\t"
        "vse16.v                v0, (s4)                        \n\t"

        :
        : [in] "r"(in), [dst0] "r"(out + output_stride * (0 * output_w + 0)),
          [dst1] "r"(out + output_stride * (0 * output_w + 1)), [dst2] "r"(out + output_stride * (0 * output_w + 2)),
          [dst3] "r"(out + output_stride * (0 * output_w + 3)), [dst_off] "r"(output_stride * output_w),
          [len] "r"(cblock)
        : "cc", "t0", "t2", "s1", "s2", "s3", "s4");
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_s8_1d_sw2(const int8_t * in,
                                                         int8_t *       out0,
                                                         int8_t *       out1,
                                                         int64_t        cblock,
                                                         int64_t &      vl) {
    vl                = __riscv_vsetvl_e8m4(cblock);
    vint8m4_t vec_src = __riscv_vle8_v_i8m4(in, vl);
    __riscv_vse8_v_i8m4(out0, vec_src, vl);
    __riscv_vse8_v_i8m4(out1, vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_f32_1d_sw2(const float * in,
                                                          float *       out0,
                                                          float *       out1,
                                                          int64_t       cblock,
                                                          int64_t &     vl) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_src = __riscv_vle32_v_f32m4(in, vl);
    __riscv_vse32_v_f32m4(out0, vec_src, vl);
    __riscv_vse32_v_f32m4(out1, vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_s8_1d_sw4(const int8_t * in,
                                                         int8_t *       out0,
                                                         int8_t *       out1,
                                                         int8_t *       out2,
                                                         int8_t *       out3,
                                                         int64_t        cblock,
                                                         int64_t &      vl) {
    vl                = __riscv_vsetvl_e8m4(cblock);
    vint8m4_t vec_src = __riscv_vle8_v_i8m4(in, vl);
    __riscv_vse8_v_i8m4(out0, vec_src, vl);
    __riscv_vse8_v_i8m4(out1, vec_src, vl);
    __riscv_vse8_v_i8m4(out2, vec_src, vl);
    __riscv_vse8_v_i8m4(out3, vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_f32_1d_sw4(const float * in,
                                                          float *       out0,
                                                          float *       out1,
                                                          float *       out2,
                                                          float *       out3,
                                                          int64_t       cblock,
                                                          int64_t &     vl) {
    vl                   = __riscv_vsetvl_e32m4(cblock);
    vfloat32m4_t vec_src = __riscv_vle32_v_f32m4(in, vl);
    __riscv_vse32_v_f32m4(out0, vec_src, vl);
    __riscv_vse32_v_f32m4(out1, vec_src, vl);
    __riscv_vse32_v_f32m4(out2, vec_src, vl);
    __riscv_vse32_v_f32m4(out3, vec_src, vl);
}

SPINE_FORCE_INLINE void _spe_resize_nearest_nc_f16_1d_sw4(const void * in,
                                                          void *       out0,
                                                          void *       out1,
                                                          void *       out2,
                                                          void *       out3,
                                                          int64_t      cblock,
                                                          int64_t      output_w,
                                                          int64_t      output_stride,
                                                          int64_t &    vl) {
    vl = __riscv_vsetvl_e16m4(cblock);
    __asm__ volatile(
        "vsetvli                t0, %[len], e16, m4, tu, mu     \n\t"
        "vle16.v                v0, (%[in])                     \n\t"
        "vse16.v                v0, (%[dst0])                   \n\t"
        "vse16.v                v0, (%[dst1])                   \n\t"
        "vse16.v                v0, (%[dst2])                   \n\t"
        "vse16.v                v0, (%[dst3])                   \n\t"

        :
        : [in] "r"(in), [dst0] "r"(out0), [dst1] "r"(out1), [dst2] "r"(out2), [dst3] "r"(out3),
          [dst_off] "r"(output_stride * output_w), [len] "r"(cblock)
        : "cc", "t0", "t2", "s1", "s2", "s3", "s4");
}

}  // namespace mlir::speir::spekernel::rvv
