// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void _spe_avgpool_nc_f32f32k9_clip(const void * i0,
                                                      const void * i1,
                                                      const void * i2,
                                                      const void * i3,
                                                      const void * i4,
                                                      const void * i5,
                                                      const void * i6,
                                                      const void * i7,
                                                      const void * i8,
                                                      void *       buffer,
                                                      void *       out,
                                                      int64_t      channels,
                                                      int64_t      kernel_elements_idx,
                                                      int64_t      flag,
                                                      float        scale,
                                                      float        min,
                                                      float        max) {
    __asm__ volatile(
        //
        "addi             t1, %[c], 0                 \n\t"
        "blez             t1, first_end%=             \n\t"
        "mv               t2, %[eStart]               \n\t"
        "mv               t3, %[o]                    \n\t"
        "mv               t4, %[buffer]               \n\t"
        "mv               s1, %[buffer]               \n\t"
        "first_c_loop%=:                              \n\t"
        "vsetvli          t0, t1, e32, m1, tu, mu     \n\t"
        "slli             t0, t0, 2                   \n\t"
        "vle32.v          v0, (%[i0])                 \n\t"
        "add              %[i0], %[i0], t0            \n\t"
        "vle32.v          v1, (%[i1])                 \n\t"
        "add              %[i1], %[i1], t0            \n\t"
        "vle32.v          v2, (%[i2])                 \n\t"
        "add              %[i2], %[i2], t0            \n\t"
        "vle32.v          v3, (%[i3])                 \n\t"
        "add              %[i3], %[i3], t0            \n\t"
        "vle32.v          v4, (%[i4])                 \n\t"
        "add              %[i4], %[i4], t0            \n\t"
        "vle32.v          v5, (%[i5])                 \n\t"
        "add              %[i5], %[i5], t0            \n\t"
        "vle32.v          v6, (%[i6])                 \n\t"
        "add              %[i6], %[i6], t0            \n\t"
        "vle32.v          v7, (%[i7])                 \n\t"
        "add              %[i7], %[i7], t0            \n\t"
        "vle32.v          v8, (%[i8])                 \n\t"
        "add              %[i8], %[i8], t0            \n\t"

        "vfadd.vv         v10, v0, v1                 \n\t"
        "vfadd.vv         v12, v2, v3                 \n\t"
        "vfadd.vv         v14, v4, v5                 \n\t"
        "vfadd.vv         v16, v6, v7                 \n\t"

        "vfadd.vv         v0, v12, v10                \n\t"
        "vfadd.vv         v4, v16, v14                \n\t"
        "vfadd.vv         v0, v0,  v8                 \n\t"
        "vfadd.vv         v0, v0,  v4                 \n\t"

        "blez             t2, save_result%=           \n\t"
        "vle32.v          v8, (s1)                    \n\t"
        "add              s1, s1, t0                  \n\t"
        "vfadd.vv         v0, v0, v8                  \n\t"

        "save_result%=:                               \n\t"
        "mv               t5, %[flag]                 \n\t"
        "blez             t5, save2buffer%=           \n\t"

        "vfmul.vf         v8,v0, %[elements]          \n\t"

        "vfmax.vf         v0, v8, %[min]              \n\t"
        "vfmin.vf         v0, v0, %[max]              \n\t"
        "vse32.v          v0, (t3)                    \n\t"
        "add              t3, t3, t0                  \n\t"

        "save2buffer%=:                               \n\t"
        "vse32.v          v0, (t4)                    \n\t"
        "add              t4, t4, t0                  \n\t"

        "srli             t0, t0, 2                   \n\t"
        "sub              t1, t1, t0                  \n\t"
        "bnez             t1, first_c_loop%=          \n\t"
        "first_end%=:                                 \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8)
        : [c] "r"(channels), [min] "f"(min), [max] "f"(max), [eStart] "r"(kernel_elements_idx), [elements] "f"(scale),
          [flag] "r"(flag), [o] "r"(out), [buffer] "r"(buffer)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "s1");
}

SPINE_FORCE_INLINE void _spe_avgpool_nc_f16f16k9_clip(const void * i0,
                                                      const void * i1,
                                                      const void * i2,
                                                      const void * i3,
                                                      const void * i4,
                                                      const void * i5,
                                                      const void * i6,
                                                      const void * i7,
                                                      const void * i8,
                                                      void *       buffer,
                                                      void *       out,
                                                      int64_t      channels,
                                                      int64_t      kernel_elements_idx,
                                                      int64_t      flag,
                                                      _spe_fp16_   scale,
                                                      _spe_fp16_   min,
                                                      _spe_fp16_   max) {
    __asm__ volatile(
        //
        "addi             t1, %[c], 0                 \n\t"
        "blez             t1, first_end%=             \n\t"
        "mv               t2, %[eStart]               \n\t"
        "mv               t3, %[o]                    \n\t"
        "mv               t4, %[buffer]               \n\t"
        "mv               s1, %[buffer]               \n\t"
        "first_c_loop%=:                              \n\t"
        "vsetvli          t0, t1, e16, m1, tu, mu     \n\t"
        "slli             t0, t0, 1                   \n\t"
        "vle16.v          v0, (%[i0])                 \n\t"
        "add              %[i0], %[i0], t0            \n\t"
        "vle16.v          v1, (%[i1])                 \n\t"
        "add              %[i1], %[i1], t0            \n\t"
        "vle16.v          v2, (%[i2])                 \n\t"
        "add              %[i2], %[i2], t0            \n\t"
        "vle16.v          v3, (%[i3])                 \n\t"
        "add              %[i3], %[i3], t0            \n\t"
        "vle16.v          v4, (%[i4])                 \n\t"
        "add              %[i4], %[i4], t0            \n\t"
        "vle16.v          v5, (%[i5])                 \n\t"
        "add              %[i5], %[i5], t0            \n\t"
        "vle16.v          v6, (%[i6])                 \n\t"
        "add              %[i6], %[i6], t0            \n\t"
        "vle16.v          v7, (%[i7])                 \n\t"
        "add              %[i7], %[i7], t0            \n\t"
        "vle16.v          v8, (%[i8])                 \n\t"
        "add              %[i8], %[i8], t0            \n\t"

        "vfadd.vv         v10, v0, v1                 \n\t"
        "vfadd.vv         v12, v2, v3                 \n\t"
        "vfadd.vv         v14, v4, v5                 \n\t"
        "vfadd.vv         v16, v6, v7                 \n\t"

        "vfadd.vv         v0, v12, v10                \n\t"
        "vfadd.vv         v4, v16, v14                \n\t"
        "vfadd.vv         v0, v0,  v8                 \n\t"
        "vfadd.vv         v0, v0,  v4                 \n\t"

        "blez             t2, save_result%=           \n\t"
        "vle16.v          v8, (s1)                    \n\t"
        "add              s1, s1, t0                  \n\t"
        "vfadd.vv         v0, v0, v8                  \n\t"

        "save_result%=:                               \n\t"
        "mv               t5, %[flag]                 \n\t"
        "blez             t5, save2buffer%=           \n\t"

        "vfmul.vf         v8,v0, %[elements]          \n\t"

        "vfmax.vf         v0, v8, %[min]              \n\t"
        "vfmin.vf         v0, v0, %[max]              \n\t"
        "vse16.v          v0, (t3)                    \n\t"
        "add              t3, t3, t0                  \n\t"

        "save2buffer%=:                               \n\t"
        "vse16.v          v0, (t4)                    \n\t"
        "add              t4, t4, t0                  \n\t"

        "srli             t0, t0, 1                   \n\t"
        "sub              t1, t1, t0                  \n\t"
        "bnez             t1, first_c_loop%=          \n\t"
        "first_end%=:                                 \n\t"
        : [i0] "+r"(i0), [i1] "+r"(i1), [i2] "+r"(i2), [i3] "+r"(i3), [i4] "+r"(i4), [i5] "+r"(i5), [i6] "+r"(i6),
          [i7] "+r"(i7), [i8] "+r"(i8)
        : [c] "r"(channels), [min] "f"(min), [max] "f"(max), [eStart] "r"(kernel_elements_idx), [elements] "f"(scale),
          [flag] "r"(flag), [o] "r"(out), [buffer] "r"(buffer)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "s1");
}

}  // namespace mlir::speir::spekernel::rvv
