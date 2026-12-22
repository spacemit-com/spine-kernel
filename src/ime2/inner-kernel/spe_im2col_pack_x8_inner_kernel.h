// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k7x8_s2x2_d1x1_m16n16(const void *  in,
                                                                     void *        out,
                                                                     const int64_t height,
                                                                     const int64_t width,
                                                                     const int64_t in_stride) {
    asm volatile(
        "addi             s2, %[DST], 512     \n\t"
        "li               s5, 512             \n\t"
        "li               s6, 0               \n\t"

        "mv               s1, %[SRC]          \n\t"
        "mv               s3, %[SRC]          \n\t"
        "mv               s7, %[DST]          \n\t"
        "mv               t6, %[osz1]         \n\t"

        "OUT_SIZE_H%=:                        \n\t"
        "li               t2, 7               \n\t"
        "mv               s4, s1              \n\t"

        "KSIZE_H%=:                           \n\t"
        "slli             t0, %[osz0], 1      \n\t"

        "PACK_ONE_LINE%=:                     \n\t"
        "vsetvli          t1, t0, e8, m1, tu, mu \n\t"

        "addi             t3, s1, 8           \n\t"
        "vle8.v           v0, (s1)            \n\t"
        "addi             t4, s1, 16          \n\t"
        "vle8.v           v1, (t3)            \n\t"
        "addi             t5, s1, 24          \n\t"
        "vle8.v           v2, (t4)            \n\t"
        "add              s1, s1, t1          \n\t"
        "vle8.v           v3, (t5)            \n\t"

        "sub              t0, t0, t1          \n\t"
        "smt.vpack.vv     v4, v0, v1, 1       \n\t"
        "andi             t4, s6, 0x1         \n\t"  // for odd and even
        "smt.vpack.vv     v6, v2, v3, 1       \n\t"
        "mul              t4, t4, s5          \n\t"
        "smt.vpack.vv     v8, v4, v6, 2       \n\t"
        "smt.vpack.vv     v10, v5, v7, 2      \n\t"
        "addi             t4, t4, 128         \n\t"
        "smt.vpack.vv     v12, v8, v9, 3      \n\t"
        "smt.vpack.vv     v14, v10, v11, 3    \n\t"
        "addi             s6, s6, 1           \n\t"

        "vse8.v           v12, (s7)           \n\t"
        "addi             s7, s7, 128         \n\t"
        "vse8.v           v13, (s2)           \n\t"
        "addi             s2, s2, 128         \n\t"
        "vse8.v           v14, (s7)           \n\t"
        "add              s7, s7, t4          \n\t"
        "vse8.v           v15, (s2)           \n\t"
        "add              s2, s2, t4          \n\t"

        "bgtz             t0, PACK_ONE_LINE%= \n\t"

        "add              s1, s3, %[is0]      \n\t"
        "mv               s3, s1              \n\t"
        "addi             t2, t2, -1          \n\t"
        "bgtz             t2, KSIZE_H%=       \n\t"

        "sh1add           s1, %[is0], s4      \n\t"
        "sh1add           s3, %[is0], s4      \n\t"

        "addi             t6, t6, -1          \n\t"
        "bgtz             t6, OUT_SIZE_H%=    \n\t"

        "OUT%=:                               \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [osz0] "r"(width), [osz1] "r"(height), [is0] "r"(in_stride)
        : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7");
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_khx8_s2x2_d1x1_m32n16(const void *  in,
                                                                     void *        out,
                                                                     const int64_t height,
                                                                     const int64_t width,
                                                                     const int64_t in_stride,
                                                                     const int64_t out_stride_0,
                                                                     const int64_t kernel_h) {
    asm volatile(

        "mv               t5, %[SRC]              \n\t"
        "mv               t6, %[SRC]              \n\t"
        "addi             a6, %[SRC], 0           \n\t"
        "mv               s6, %[out_w]            \n\t"

        "addi             s1, %[SRC], 0           \n\t"
        "addi             s2, %[SRC], 8           \n\t"
        "addi             s3, %[SRC], 128         \n\t"
        "addi             s4, %[SRC], 136         \n\t"
        "mv               a1, %[DST]              \n\t"
        "addi             a2, %[DST], 128         \n\t"
        "addi             a3, %[DST], 128*2       \n\t"
        "addi             a4, %[DST], 128*3       \n\t"

        "addi             t2, %[out_w], -32       \n\t"
        "mv               t3, %[kh]               \n\t"  // kernel_h = 6
        "mv               t4, %[out_h]            \n\t"
        "slli             a5, %[is0], 1           \n\t"  // 2 Row
        "li               s5, 0                   \n\t"  // CNT of ODD_EVEN
        "slli             s7, %[kh], 10           \n\t"  // kh * 128 * 8
        "sub              s7, %[os0], s7          \n\t"

        "OUT_SIZE_H%=:                            \n\t"
        "PACK_1LINE32ROW_LPST%=:                  \n\t"
        "KSIZE_H%=:                               \n\t"
        "vsetvli          t1, x0, e8, m1, tu, mu  \n\t"

        "vle8.v           v0, (s1)                \n\t"
        "addi             s1, s1, 16              \n\t"
        "vle8.v           v2, (s3)                \n\t"
        "addi             s3, s3, 16              \n\t"
        "vle8.v           v1, (s2)                \n\t"
        "addi             s2, s2, 16              \n\t"
        "vle8.v           v3, (s4)                \n\t"
        "addi             s4, s4, 16              \n\t"

        "vle8.v           v16, (s1)               \n\t"
        "addi             s1, s1, 256             \n\t"
        "vle8.v           v18, (s3)               \n\t"
        "addi             s3, s3, 256             \n\t"
        "vle8.v           v17, (s2)               \n\t"
        "addi             s2, s2, 256             \n\t"
        "vle8.v           v19, (s4)               \n\t"
        "addi             s4, s4, 256             \n\t"

        "smt.vpack.vv     v4, v0, v1, 1           \n\t"
        "smt.vpack.vv     v6, v2, v3, 1           \n\t"
        "smt.vpack.vv     v20, v16, v17, 1        \n\t"
        "smt.vpack.vv     v22, v18, v19, 1        \n\t"

        "vse8.v           v4, (a1)                \n\t"
        "addi             a1, a1, 128*4           \n\t"
        "vse8.v           v5, (a2)                \n\t"
        "addi             a2, a2, 128*4           \n\t"
        "vse8.v           v6, (a3)                \n\t"
        "addi             a3, a3, 128*4           \n\t"
        "vse8.v           v7, (a4)                \n\t"
        "addi             a4, a4, 128*4           \n\t"

        "vse8.v           v20, (a1)               \n\t"
        "addi             a1, a1, 128*4           \n\t"
        "vse8.v           v21, (a2)               \n\t"
        "addi             a2, a2, 128*4           \n\t"
        "vse8.v           v22, (a3)               \n\t"
        "addi             a3, a3, 128*4           \n\t"
        "vse8.v           v23, (a4)               \n\t"
        "addi             a4, a4, 128*4           \n\t"

        // t5 src +=[is0]; to next row
        "add              t5, t5, %[is0]          \n\t"
        "mv               s1, t5                  \n\t"
        "addi             s2, t5, 8               \n\t"
        "addi             s3, t5, 128             \n\t"
        "addi             s4, t5, 136             \n\t"

        "addi             t3, t3, -1              \n\t"
        "bgtz             t3, KSIZE_H%=           \n\t"

        "addi             a6, a6, 256             \n\t"
        "mv               t5, a6                  \n\t"
        "mv               s1, a6                  \n\t"
        "addi             s2, a6, 8               \n\t"
        "addi             s3, a6, 128             \n\t"
        "addi             s4, a6, 136             \n\t"

        "add              a1, a1, s7              \n\t"
        "add              a2, a2, s7              \n\t"
        "add              a3, a3, s7              \n\t"
        "add              a4, a4, s7              \n\t"

        "mv               t3, %[kh]               \n\t"
        "addi             t2, t2, -32             \n\t"
        "bgez             t2, PACK_1LINE32ROW_LPST%= \n\t"
        "PACK_1LINE32ROW_LPND%=:                  \n\t"

        // The width is an odd multiple of 16, and the tile
        // size M is 32. Due to this, the next stride row
        // will be involved in the current final pack.
        // To address this situation, the pointers s1 and s2
        // remain in the current Row(M16), while the pointers
        // s3 and s4 will move to the next stride row for next M16.

        "andi             s3, %[out_w], 0x1F      \n\t"
        "andi             s5, s5, 0x1             \n\t"
        "beqz             s3, _Br_ODDEVEN_ND%=    \n\t"
        "beqz             s5, _Br_EVENROW%=       \n\t"  // first Row is 0(EVEN)
        "_Br_ODDROW%=:                            \n\t"
        // Compensate for the 128-byte address offset that was removed earlier.
        "addi             t6, t6, -128            \n\t"
        // Compensate for the 16 loop iterations that were removed previously.
        "addi             s6, s6, 16              \n\t"
        "j                _Br_ODDEVEN_ND%=        \n\t"
        "_Br_EVENROW%=:                           \n\t"
        "add              s3, t6, a5              \n\t"
        "addi             s4, s3, 8               \n\t"
        // The 128-byte address offset removal has already been implemented.
        "addi             t6, t6, 128             \n\t"
        // The reduction of 16 loop iteration has already been completed.
        "addi             s6, s6, -16             \n\t"
        "_KSIZE_H_ODDEVEN%=:                      \n\t"
        "vsetvli          t1, x0, e8, m1, tu, mu  \n\t"

        "vle8.v           v0, (s1)                \n\t"
        "addi             s1, s1, 16              \n\t"
        "vle8.v           v2, (s3)                \n\t"
        "addi             s3, s3, 16              \n\t"
        "vle8.v           v1, (s2)                \n\t"
        "addi             s2, s2, 16              \n\t"
        "vle8.v           v3, (s4)                \n\t"
        "addi             s4, s4, 16              \n\t"

        "vle8.v           v16, (s1)               \n\t"
        "addi             s1, s1, 256             \n\t"
        "vle8.v           v18, (s3)               \n\t"
        "addi             s3, s3, 256             \n\t"
        "vle8.v           v17, (s2)               \n\t"
        "addi             s2, s2, 256             \n\t"
        "vle8.v           v19, (s4)               \n\t"
        "addi             s4, s4, 256             \n\t"

        "smt.vpack.vv     v4, v0, v1, 1           \n\t"
        "smt.vpack.vv     v6, v2, v3, 1           \n\t"
        "smt.vpack.vv     v20, v16, v17, 1        \n\t"
        "smt.vpack.vv     v22, v18, v19, 1        \n\t"

        "vse8.v           v4, (a1)                \n\t"
        "addi             a1, a1, 128*4           \n\t"
        "vse8.v           v5, (a2)                \n\t"
        "addi             a2, a2, 128*4           \n\t"
        "vse8.v           v6, (a3)                \n\t"
        "addi             a3, a3, 128*4           \n\t"
        "vse8.v           v7, (a4)                \n\t"
        "addi             a4, a4, 128*4           \n\t"

        "vse8.v           v20, (a1)               \n\t"
        "addi             a1, a1, 128*4           \n\t"
        "vse8.v           v21, (a2)               \n\t"
        "addi             a2, a2, 128*4           \n\t"
        "vse8.v           v22, (a3)               \n\t"
        "addi             a3, a3, 128*4           \n\t"
        "vse8.v           v23, (a4)               \n\t"
        "addi             a4, a4, 128*4           \n\t"

        // t5 src +=[is0]; to next row
        "add              t5, t5, %[is0]          \n\t"
        "addi             s3, s3, -272            \n\t"
        "mv               s1, t5                  \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "addi             s2, t5, 8               \n\t"
        "addi             s4, s3, 8               \n\t"

        "addi             t3, t3, -1              \n\t"
        "bgtz             t3, _KSIZE_H_ODDEVEN%=  \n\t"
        "mv               t3, %[kh]               \n\t"

        "add              a1, a1, s7              \n\t"
        "add              a2, a2, s7              \n\t"
        "add              a3, a3, s7              \n\t"
        "add              a4, a4, s7              \n\t"

        "_Br_ODDEVEN_ND%=:                        \n\t"
        // INC CNT of ODD_EVEN
        "addi             s5, s5, 1               \n\t"

        "add              t6, t6, a5              \n\t"
        "addi             t5, t6, 0               \n\t"
        "addi             a6, t6, 0               \n\t"
        "mv               s1, t6                  \n\t"
        "addi             s2, t6, 8               \n\t"
        "addi             s3, t6, 128             \n\t"
        "addi             s4, t6, 136             \n\t"
        "addi             t2, %[out_w], -32       \n\t"
        "mv               t3, %[kh]               \n\t"

        "addi             t4, t4, -1              \n\t"
        "bgtz             t4, OUT_SIZE_H%=        \n\t"

        "OUT%=:                                   \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [out_w] "r"(width), [is0] "r"(in_stride), [out_h] "r"(height), [kh] "r"(kernel_h),
        [os0] "r"(out_stride_0)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "a1", "a2", "a3", "a4",
          "a5", "a6");
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_khx8_s2x2_d1x1_m16n16(const void *  in,
                                                                     void *        out,
                                                                     const int64_t height,
                                                                     const int64_t width,
                                                                     const int64_t in_stride,
                                                                     const int64_t out_stride_0,
                                                                     const int64_t kernel_h) {
    asm volatile(

        "mv               t5, %[SRC]              \n\t"
        "mv               t6, %[SRC]              \n\t"
        "addi             a6, %[SRC], 0           \n\t"
        "mv               s6, %[out_w]            \n\t"

        "addi             s1, %[SRC], 0           \n\t"
        "addi             s2, %[SRC], 8           \n\t"
        "mv               a1, %[DST]              \n\t"
        "addi             a2, %[DST], 128         \n\t"
        "addi             a3, %[DST], 128*2       \n\t"
        "addi             a4, %[DST], 128*3       \n\t"

        "addi             t2, %[out_w], -16       \n\t"
        "mv               t3, %[kh]               \n\t"  // kernel_h = 6
        "mv               t4, %[out_h]            \n\t"
        "slli             a5, %[is0], 1           \n\t"  // 2 Row
        "slli             s3, %[kh], 9            \n\t"  // kh * 128 * 4
        "sub              s3, %[os0], s3          \n\t"

        "OUT_SIZE_H%=:                            \n\t"
        "PACK_1LINE16ROW_LPST%=:                  \n\t"
        "KSIZE_H%=:                               \n\t"
        "vsetvli          t1, x0, e8, m1, tu, mu  \n\t"

        "vle8.v           v0, (s1)                \n\t"
        "addi             s1, s1, 16              \n\t"
        "vle8.v           v1, (s2)                \n\t"
        "addi             s2, s2, 16              \n\t"

        "vle8.v           v16, (s1)               \n\t"
        "addi             s1, s1, 256             \n\t"
        "vle8.v           v17, (s2)               \n\t"
        "addi             s2, s2, 256             \n\t"

        "smt.vpack.vv     v4, v0, v1, 1           \n\t"
        "smt.vpack.vv     v20, v16, v17, 1        \n\t"

        "vse8.v           v4, (a1)                \n\t"
        "addi             a1, a1, 128*4           \n\t"
        "vse8.v           v5, (a2)                \n\t"
        "addi             a2, a2, 128*4           \n\t"

        "vse8.v           v20, (a3)               \n\t"
        "addi             a3, a3, 128*4           \n\t"
        "vse8.v           v21, (a4)               \n\t"
        "addi             a4, a4, 128*4           \n\t"

        // t5 src +=[is0]; to next row
        "add              t5, t5, %[is0]          \n\t"
        "mv               s1, t5                  \n\t"
        "addi             s2, t5, 8               \n\t"

        "addi             t3, t3, -1              \n\t"
        "bgtz             t3, KSIZE_H%=           \n\t"

        "addi             a6, a6, 128             \n\t"
        "mv               t5, a6                  \n\t"
        "mv               s1, a6                  \n\t"
        "addi             s2, a6, 8               \n\t"

        "add              a1, a1, s3              \n\t"
        "add              a2, a2, s3              \n\t"
        "add              a3, a3, s3              \n\t"
        "add              a4, a4, s3              \n\t"

        "mv               t3, %[kh]               \n\t"
        "addi             t2, t2, -16             \n\t"
        "bgez             t2, PACK_1LINE16ROW_LPST%= \n\t"
        "PACK_1LINE16ROW_LPND%=:                  \n\t"

        // The width is an odd multiple of 16, and the tile
        // size M is 16. Due to this, the next stride row
        // would not be needed as before.

        "add              t6, t6, a5              \n\t"
        "addi             t5, t6, 0               \n\t"
        "addi             a6, t6, 0               \n\t"
        "mv               s1, t6                  \n\t"
        "addi             s2, t6, 8               \n\t"
        "addi             t2, %[out_w], -16       \n\t"
        "mv               t3, %[kh]               \n\t"

        "addi             t4, t4, -1              \n\t"
        "bgtz             t4, OUT_SIZE_H%=        \n\t"
        "OUT%=:                                   \n\t"

        :
        : [SRC] "r"(in), [DST] "r"(out), [out_w] "r"(width), [is0] "r"(in_stride), [out_h] "r"(height), [kh] "r"(kernel_h),
        [os0] "r"(out_stride_0)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s6", "a1", "a2", "a3", "a4", "a5", "a6");
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m32n16(const void *  in,
                                                                     void *        out,
                                                                     const int64_t height,
                                                                     const int64_t width,
                                                                     const int64_t in_stride,
                                                                     const int64_t out_stride) {
    asm volatile(

        "mv               t5, %[SRC]              \n\t"
        "mv               t6, %[SRC]              \n\t"
        "addi             a6, %[SRC], 0           \n\t"
        "mv               s6, %[out_w]            \n\t"

        "addi             s1, %[SRC], 0           \n\t"
        "addi             s2, %[SRC], 8           \n\t"
        "addi             s3, %[SRC], 128         \n\t"
        "addi             s4, %[SRC], 136         \n\t"
        "mv               a1, %[DST]              \n\t"
        "addi             a2, %[DST], 128         \n\t"
        "addi             a3, %[DST], 128*2       \n\t"
        "addi             a4, %[os0], -128*9      \n\t"

        "addi             t2, %[out_w], -32       \n\t"
        //"li               t3, 3                 \n\t"  // kernel_h = 3
        "mv               t4, %[out_h]            \n\t"
        "slli             a5, %[is0], 1           \n\t"  // 2 Row
        "li               s5, 0                   \n\t"  // CNT of ODD_EVEN

        // 3(kernel_h) times of KSIZE_H LOOP was expanded
        "OUT_SIZE_H%=:                            \n\t"
        "PACK_1LINE32ROW_LPST%=:                  \n\t"
        "KSIZE_H%=:                               \n\t"
        "vsetvli          t1, x0, e8, m1, tu, mu  \n\t"

        "vle8.v           v0, (s1)                \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v1, (s2)                \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v2, (s3)                \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "vle8.v           v3, (s4)                \n\t"
        "add              s4, s4, %[is0]          \n\t"

        "vle8.v           v8, (s1)                \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v9, (s2)                \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v10, (s3)               \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "vle8.v           v11, (s4)               \n\t"
        "add              s4, s4, %[is0]          \n\t"

        "vle8.v           v16, (s1)               \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v17, (s2)               \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v18, (s3)               \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "vle8.v           v19, (s4)               \n\t"
        "add              s4, s4, %[is0]          \n\t"

        "smt.vpack.vv     v4, v0, v1, 1           \n\t"
        "smt.vpack.vv     v6, v2, v3, 1           \n\t"

        "vse8.v           v4, (a1)                \n\t"
        "addi             a1, a1, 128*3           \n\t"
        "smt.vpack.vv     v12, v8, v9, 1          \n\t"
        "vse8.v           v5, (a2)                \n\t"
        "addi             a2, a2, 128*3           \n\t"
        "vse8.v           v6, (a3)                \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "smt.vpack.vv     v14, v10, v11, 1        \n\t"
        "vse8.v           v7, (a1)                \n\t"
        "addi             a1, a1, 128*3           \n\t"

        "vse8.v           v12, (a2)               \n\t"
        "addi             a2, a2, 128*3           \n\t"
        "smt.vpack.vv     v20, v16, v17, 1        \n\t"
        "vse8.v           v13, (a3)               \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "vse8.v           v14, (a1)               \n\t"
        "addi             a1, a1, 128*3           \n\t"
        "smt.vpack.vv     v22, v18, v19, 1        \n\t"
        "vse8.v           v15, (a2)               \n\t"
        "addi             a2, a2, 128*3           \n\t"

        "vse8.v           v20, (a3)               \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "vse8.v           v21, (a1)               \n\t"
        "add              a1, a1, a4              \n\t"
        "vse8.v           v22, (a2)               \n\t"
        "add              a2, a2, a4              \n\t"
        "vse8.v           v23, (a3)               \n\t"
        "add              a3, a3, a4              \n\t"

        // 3(kernel_h) times of KSIZE_H LOOP was expanded
        //"addi             t3, t3, -3              \n\t"
        //"bgtz             t3, KSIZE_H%=           \n\t"

        "addi             a6, a6, 256             \n\t"
        "mv               t5, a6                  \n\t"
        "mv               s1, a6                  \n\t"
        "addi             s2, a6, 8               \n\t"
        "addi             s3, a6, 128             \n\t"
        "addi             s4, a6, 136             \n\t"

        "addi             t2, t2, -32             \n\t"
        "bgez             t2, PACK_1LINE32ROW_LPST%= \n\t"
        "PACK_1LINE32ROW_LPND%=:                  \n\t"

        // The width is an odd multiple of 16, and the tile
        // size M is 32. Due to this, the next stride row
        // will be involved in the current final pack.
        // To address this situation, the pointers s1 and s2
        // remain in the current Row(M16), while the pointers
        // s3 and s4 will move to the next stride row for next M16.

        "andi             s3, %[out_w], 0x1F      \n\t"
        "andi             s5, s5, 0x1             \n\t"
        "beqz             s3, _Br_ODDEVEN_ND%=    \n\t"
        "beqz             s5, _Br_EVENROW%=       \n\t"  // first Row is 0(EVEN)
        "_Br_ODDROW%=:                            \n\t"
        // Compensate for the 128-byte address offset that was removed earlier.
        "addi             t6, t6, -128            \n\t"
        // Compensate for the 16 loop iterations that were removed previously.
        "addi             s6, s6, 16              \n\t"
        "j                _Br_ODDEVEN_ND%=        \n\t"
        "_Br_EVENROW%=:                           \n\t"
        "add              s3, t6, a5              \n\t"
        "addi             s4, s3, 8               \n\t"
        // The 128-byte address offset removal has already been implemented.
        "addi             t6, t6, 128             \n\t"
        // The reduction of 16 loop iteration has already been completed.
        "addi             s6, s6, -16             \n\t"
        "_KSIZE_H_ODDEVEN%=:                      \n\t"
        "vsetvli          t1, x0, e8, m1, tu, mu  \n\t"

        "vle8.v           v0, (s1)                \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v1, (s2)                \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v2, (s3)                \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "vle8.v           v3, (s4)                \n\t"
        "add              s4, s4, %[is0]          \n\t"

        "vle8.v           v8, (s1)                \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v9, (s2)                \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v10, (s3)               \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "vle8.v           v11, (s4)               \n\t"
        "add              s4, s4, %[is0]          \n\t"

        "vle8.v           v16, (s1)               \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v17, (s2)               \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v18, (s3)               \n\t"
        "add              s3, s3, %[is0]          \n\t"
        "vle8.v           v19, (s4)               \n\t"
        "add              s4, s4, %[is0]          \n\t"

        "smt.vpack.vv     v4, v0, v1, 1           \n\t"
        "smt.vpack.vv     v6, v2, v3, 1           \n\t"

        "vse8.v           v4, (a1)                \n\t"
        "addi             a1, a1, 128*3           \n\t"
        "smt.vpack.vv     v12, v8, v9, 1          \n\t"
        "vse8.v           v5, (a2)                \n\t"
        "addi             a2, a2, 128*3           \n\t"
        "vse8.v           v6, (a3)                \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "smt.vpack.vv     v14, v10, v11, 1        \n\t"
        "vse8.v           v7, (a1)                \n\t"
        "addi             a1, a1, 128*3           \n\t"

        "vse8.v           v12, (a2)               \n\t"
        "addi             a2, a2, 128*3           \n\t"
        "smt.vpack.vv     v20, v16, v17, 1        \n\t"
        "vse8.v           v13, (a3)               \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "vse8.v           v14, (a1)               \n\t"
        "addi             a1, a1, 128*3           \n\t"
        "smt.vpack.vv     v22, v18, v19, 1        \n\t"
        "vse8.v           v15, (a2)               \n\t"
        "addi             a2, a2, 128*3           \n\t"

        "vse8.v           v20, (a3)               \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "vse8.v           v21, (a1)               \n\t"
        "add              a1, a1, a4              \n\t"
        "vse8.v           v22, (a2)               \n\t"
        "add              a2, a2, a4              \n\t"
        "vse8.v           v23, (a3)               \n\t"
        "add              a3, a3, a4              \n\t"

        //// 2(kernel_h) times of KSIZE_H LOOP was expanded
        //"addi             t3, t3, -3              \n\t"
        //"bgtz             t3, _KSIZE_H_ODDEVEN%=  \n\t"
        //"li               t3, 3                   \n\t"

        "_Br_ODDEVEN_ND%=:                        \n\t"
        // INC CNT of ODD_EVEN
        "addi             s5, s5, 1               \n\t"

        "add              t6, t6, a5              \n\t"
        "addi             t5, t6, 0               \n\t"
        "addi             a6, t6, 0               \n\t"
        "mv               s1, t6                  \n\t"
        "addi             s2, t6, 8               \n\t"
        "addi             s3, t6, 128             \n\t"
        "addi             s4, t6, 136             \n\t"
        "addi             t2, %[out_w], -32       \n\t"

        "addi             t4, t4, -1              \n\t"
        "bgtz             t4, OUT_SIZE_H%=        \n\t"

        "OUT%=:                                   \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [out_w] "r"(width), [is0] "r"(in_stride), [out_h] "r"(height),
          [os0] "r"(out_stride)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "a1", "a2", "a3", "a4",
          "a5", "a6");
}

SPINE_FORCE_INLINE void _spe_im2col_pack_2d_x8_k3x4_s2x2_d1x1_m16n16(const void *  in,
                                                                     void *        out,
                                                                     const int64_t height,
                                                                     const int64_t width,
                                                                     const int64_t in_stride,
                                                                     const int64_t out_stride) {
    asm volatile(

        "mv               t5, %[SRC]              \n\t"
        "mv               t6, %[SRC]              \n\t"
        "addi             a6, %[SRC], 0           \n\t"
        "mv               s6, %[out_w]            \n\t"

        "addi             s1, %[SRC], 0           \n\t"
        "addi             s2, %[SRC], 8           \n\t"
        "mv               a1, %[DST]              \n\t"
        "addi             a2, %[DST], 128         \n\t"
        "addi             a3, %[DST], 128*2       \n\t"

        "addi             t2, %[out_w], -16       \n\t"
        //"li             t3, 3                   \n\t"  // kernel_h = 3
        "mv               t4, %[out_h]            \n\t"
        "slli             a5, %[is0], 1           \n\t"  // 2 Row
        "addi             s3, %[os0], -128*3      \n\t"

        // 3(kernel_h) times of KSIZE_H LOOP was expanded
        "OUT_SIZE_H%=:                            \n\t"
        "PACK_1LINE16ROW_LPST%=:                  \n\t"
        "KSIZE_H%=:                               \n\t"
        "vsetvli          t1, x0, e8, m1, tu, mu  \n\t"

        "vle8.v           v0, (s1)                \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v1, (s2)                \n\t"
        "add              s2, s2, %[is0]          \n\t"
        "vle8.v           v2, (s1)                \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v3, (s2)                \n\t"
        "add              s2, s2, %[is0]          \n\t"

        "vle8.v           v16, (s1)               \n\t"
        "add              s1, s1, %[is0]          \n\t"
        "vle8.v           v17, (s2)               \n\t"
        "add              s2, s2, %[is0]          \n\t"

        "smt.vpack.vv     v4, v0, v1, 1           \n\t"
        "smt.vpack.vv     v6, v2, v3, 1           \n\t"
        "smt.vpack.vv     v20, v16, v17, 1        \n\t"

        "vse8.v           v4, (a1)                \n\t"
        "addi             a1, a1, 128*3           \n\t"
        "vse8.v           v5, (a2)                \n\t"
        "addi             a2, a2, 128*3           \n\t"
        "vse8.v           v6, (a3)                \n\t"
        "addi             a3, a3, 128*3           \n\t"
        "vse8.v           v7, (a1)                \n\t"
        "add              a1, a1, s3              \n\t"

        "vse8.v           v20, (a2)               \n\t"
        "add              a2, a2, s3              \n\t"
        "vse8.v           v21, (a3)               \n\t"
        "add              a3, a3, s3              \n\t"

        // 3 times of H LOOP was expanded
        //"addi           t3, t3, -3              \n\t"
        //"bgtz           t3, KSIZE_H%=           \n\t"

        "addi             a6, a6, 128             \n\t"
        "mv               t5, a6                  \n\t"
        "mv               s1, a6                  \n\t"
        "addi             s2, a6, 8               \n\t"

        "addi             t2, t2, -16             \n\t"
        "bgez             t2, PACK_1LINE16ROW_LPST%= \n\t"
        "PACK_1LINE16ROW_LPND%=:                  \n\t"

        // The width is an odd multiple of 16, and the tile
        // size M is 16. Due to this, the next stride row
        // would not be needed as before.

        "add              t6, t6, a5              \n\t"
        "addi             t5, t6, 0               \n\t"
        "addi             a6, t6, 0               \n\t"
        "mv               s1, t6                  \n\t"
        "addi             s2, t6, 8               \n\t"
        "addi             t2, %[out_w], -16       \n\t"

        "addi             t4, t4, -1              \n\t"
        "bgtz             t4, OUT_SIZE_H%=        \n\t"
        "OUT%=:                                   \n\t"

        :
        : [SRC] "r"(in), [DST] "r"(out), [out_w] "r"(width), [is0] "r"(in_stride), [out_h] "r"(height),
          [os0] "r"(out_stride)
        : "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s6", "a1", "a2", "a3", "a5", "a6");
}

}  // namespace mlir::speir::spekernel::ime2
