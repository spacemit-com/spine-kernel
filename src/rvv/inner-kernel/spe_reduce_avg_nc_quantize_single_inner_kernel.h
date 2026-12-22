// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

SPINE_FORCE_INLINE void _spe_reduce_avg_nc_quantize_single_u8u8_clip(const void * in,
                                                                     const void * out,
                                                                     int64_t &    cvl,
                                                                     int64_t      channels,
                                                                     int64_t      ksize,
                                                                     int64_t      in_stride,
                                                                     int32_t      zero_point_sum,
                                                                     int32_t      zero_point,
                                                                     float        min,
                                                                     float        max,
                                                                     float        scale) {
    __asm__ volatile(
        //
        "vsetvli          %[CV1], %[CHANNELS], e32, m4, tu, mu  \n\t"
        "vxor.vv          v28, v28, v28                         \n\t"
        "srli             t2, %[KSIZE], 3                       \n\t"
        "blez             t2, TAIL%=                            \n\t"

        "MAINLOOP%=:                                            \n\t"
        "vsetvli          t0, %[CV1], e8, m1, tu, mu            \n\t"
        "vle8.v           v0, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v1, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v2, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v3, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v4, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v5, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v6, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v7, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"

        "addi             t2, t2, -1                            \n\t"
        "vwaddu.vv        v8, v0, v1                            \n\t"
        "vwaddu.vv        v10, v2, v3                           \n\t"
        "vwaddu.vv        v12, v4, v5                           \n\t"
        "vwaddu.vv        v14, v6, v7                           \n\t"
        "vsetvli          t0, %[CV1], e16, m2, tu, mu           \n\t"
        "vwaddu.vv        v16, v8, v10                          \n\t"
        "vwaddu.vv        v20, v12, v14                         \n\t"

        "vsetvli          t0, %[CV1], e32, m4, tu, mu           \n\t"
        "vadd.vv          v24, v16, v20                         \n\t"
        "vadd.vv          v28, v24, v28                         \n\t"
        "bnez             t2, MAINLOOP%=                        \n\t"

        "TAIL%=:                                                \n\t"
        "andi             t2, %[KSIZE], 7                       \n\t"
        "blez             t2, SAVING%=                          \n\t"

        "TAILLOOP%=:                                            \n\t"
        "vsetvli          t0, %[CV1], e8, m1, tu, mu            \n\t"
        "vle8.v           v0, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "addi             t2, t2, -1                            \n\t"
        "vsetvli          t0, %[CV1], e32, m4, tu, mu           \n\t"
        "vzext.vf4        v24, v0                               \n\t"
        "vadd.vv          v28, v24, v28                         \n\t"
        "bnez             t2, TAILLOOP%=                        \n\t"

        "SAVING%=:                                              \n\t"
        "vadd.vx          v28, v28, %[ZP_SUM]                   \n\t"
        "vfcvt.f.x.v      v28, v28                              \n\t"
        "vfmul.vf         v28, v28, %[SCALE]                    \n\t"
        "vfadd.vf         v28, v28, %[ZP]                       \n\t"
        "vfmax.vf         v28, v28, %[MIN]                      \n\t"
        "vfmin.vf         v28, v28, %[MAX]                      \n\t"
        "vfcvt.xu.f.v     v28, v28                              \n\t"
        "vsetvli          t0, %[CV1], e16, m2, tu, mu           \n\t"
        "vnclipu.wx       v28, v28, zero                        \n\t"
        "vsetvli          t0, %[CV1], e8, m1, tu, mu            \n\t"
        "vnclipu.wx       v28, v28, zero                        \n\t"
        "vse8.v           v28, (%[OUTPUT])                      \n\t"

        : [INPUT] "+r"(in), [CV1] "+r"(cvl)
        : [OUTPUT] "r"(out), [CHANNELS] "r"(channels), [IS] "r"(in_stride), [KSIZE] "r"(ksize),
          [ZP_SUM] "r"(zero_point_sum), [ZP] "f"((float) zero_point), [MIN] "f"((float) min), [MAX] "f"((float) max),
          [SCALE] "f"(scale)
        : "cc", "t0", "t2");
}

SPINE_FORCE_INLINE void _spe_reduce_avg_nc_quantize_single_s8s8_clip(const void * in,
                                                                     const void * out,
                                                                     int64_t &    cvl,
                                                                     int64_t      channels,
                                                                     int64_t      ksize,
                                                                     int64_t      in_stride,
                                                                     int32_t      zero_point_sum,
                                                                     int32_t      zero_point,
                                                                     float        min,
                                                                     float        max,
                                                                     float        scale) {
    __asm__ volatile(
        //
        //
        "vsetvli          %[CV1], %[CHANNELS], e32, m4, tu, mu  \n\t"
        "vxor.vv          v28, v28, v28                         \n\t"
        "srli             t2, %[KSIZE], 3                       \n\t"
        "blez             t2, TAIL%=                            \n\t"

        "MAINLOOP%=:                                            \n\t"
        "vsetvli          t0, %[CV1], e8, m1, tu, mu            \n\t"
        "vle8.v           v0, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v1, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v2, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v3, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v4, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v5, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v6, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "vle8.v           v7, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"

        "addi             t2, t2, -1                            \n\t"
        "vwadd.vv         v8, v0, v1                            \n\t"
        "vwadd.vv         v10, v2, v3                           \n\t"
        "vwadd.vv         v12, v4, v5                           \n\t"
        "vwadd.vv         v14, v6, v7                           \n\t"
        "vsetvli          t0, %[CV1], e16, m2, tu, mu           \n\t"
        "vwadd.vv         v16, v8, v10                          \n\t"
        "vwadd.vv         v20, v12, v14                         \n\t"

        "vsetvli          t0, %[CV1], e32, m4, tu, mu           \n\t"
        "vadd.vv          v24, v16, v20                         \n\t"
        "vadd.vv          v28, v24, v28                         \n\t"
        "bnez             t2, MAINLOOP%=                        \n\t"

        "TAIL%=:                                                \n\t"
        "andi             t2, %[KSIZE], 7                       \n\t"
        "blez             t2, SAVING%=                          \n\t"

        "TAILLOOP%=:                                            \n\t"
        "vsetvli          t0, %[CV1], e8, m1, tu, mu            \n\t"
        "vle8.v           v0, (%[INPUT])                        \n\t"
        "add              %[INPUT], %[INPUT], %[IS]             \n\t"
        "addi             t2, t2, -1                            \n\t"
        "vsetvli          t0, %[CV1], e32, m4, tu, mu           \n\t"
        "vsext.vf4        v24, v0                               \n\t"
        "vadd.vv          v28, v24, v28                         \n\t"
        "bnez             t2, TAILLOOP%=                        \n\t"

        "SAVING%=:                                              \n\t"
        "vadd.vx          v28, v28, %[ZP_SUM]                   \n\t"
        "vfcvt.f.x.v      v28, v28                              \n\t"
        "vfmul.vf         v28, v28, %[SCALE]                    \n\t"
        "vfadd.vf         v28, v28, %[ZP]                       \n\t"
        "vfmax.vf         v28, v28, %[MIN]                      \n\t"
        "vfmin.vf         v28, v28, %[MAX]                      \n\t"
        "vfcvt.x.f.v      v28, v28                              \n\t"
        "vsetvli          t0, %[CV1], e16, m2, tu, mu           \n\t"
        "vnclip.wx        v28, v28, zero                        \n\t"
        "vsetvli          t0, %[CV1], e8, m1, tu, mu            \n\t"
        "vnclip.wx        v28, v28, zero                        \n\t"
        "vse8.v           v28, (%[OUTPUT])                      \n\t"

        : [INPUT] "+r"(in), [CV1] "+r"(cvl)
        : [OUTPUT] "r"(out), [CHANNELS] "r"(channels), [IS] "r"(in_stride), [KSIZE] "r"(ksize),
          [ZP_SUM] "r"(zero_point_sum), [ZP] "f"((float) zero_point), [MIN] "f"((float) min), [MAX] "f"((float) max),
          [SCALE] "f"(scale)
        : "cc", "t0", "t2");
}

}  // namespace mlir::speir::spekernel::rvv
