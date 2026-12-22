// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"
#include "spe_unpack_asm.h"

namespace mlir::speir::spekernel::ime2 {

SPINE_FORCE_INLINE void _spe_unpack_x8_m32n16(const void *  in,
                                              const int64_t in_stride0,
                                              const int64_t in_stride1,
                                              void *        out,
                                              const int64_t out_size0,
                                              const int64_t out_size1,
                                              const int64_t out_stride) {
    asm volatile(

        "addi                   a1, %[SRC], 0                 \n\t"
        "addi                   a2, %[SRC], 512               \n\t"
        "addi                   s9, %[SRC], 0                 \n\t"  // used
        "addi                   s10, %[SRC], 0                \n\t"  // used
        "addi                   s11, %[SRC], 0                \n\t"  // used

        // a5 = ost0 *4; a6 = ost0 *32
        "slli                   a5, %[ost0], 2                \n\t"
        "slli                   a6, %[ost0], 5                \n\t"
        "addi                   s1, %[DST], 0                 \n\t"
        "add                    s2, %[DST], %[ost0]           \n\t"
        "sh1add                 s3, %[ost0], s1               \n\t"
        "sh1add                 s4, %[ost0], s2               \n\t"
        "addi                   s5, %[DST], 0                 \n\t"  // used
        "add                    s6, %[DST], 0                 \n\t"  // used

        "srli                   t2, %[osz0], 5                \n\t"  // div 32
        "srli                   t3, %[osz1], 7                \n\t"  // div 128
        "li                     t4, 4                         \n\t"
        "srli                   t5, %[osz0], 5                \n\t"
        "beqz                   t5, _M32_Tail_ST%=            \n\t"  // j when M<32

        ".align 4                                             \n\t"
        "_M32_LPST%=:                                         \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu        \n\t"
        // j when N<128
        "beqz                   t3, _N128_Tail_ST%=           \n\t"
        "_N128_LPST%=:                                        \n\t"
        "_M8in32_LPST%=:                                      \n\t"

        UNPACK_X8_M32N16_LD_DATA

        UNPACK_X8_M32N16_VST_M8

        "addi                   t4, t4, -1                    \n\t"
        "add                    a1, s9, 128                   \n\t"
        "add                    a2, s9, 128+512               \n\t"
        "add                    s9, s9, 128                   \n\t"
        "bgtz                   t4, _M8in32_LPST%=            \n\t"
        "_M8in32_LPND%=:                                      \n\t"

        // update src N128
        "sh3add                 a1, %[ist1], s10              \n\t"
        "sh3add                 s9, %[ist1], s10              \n\t"
        "sh3add                 s10, %[ist1], s10             \n\t"
        "addi                   a2, a1, 512                   \n\t"
        // update dst N128
        "add                    s1, s5, 128                   \n\t"
        "addi                   s5, s5, 128                   \n\t"
        "add                    s2, s1, %[ost0]               \n\t"
        "sh1add                 s3, %[ost0], s1               \n\t"
        "sh1add                 s4, %[ost0], s2               \n\t"
        //
        "addi                   t3, t3, -1                    \n\t"
        // update LP counter _M8in32
        "li                     t4, 4                         \n\t"
        "bgtz                   t3, _N128_LPST%=              \n\t"
        "_N128_LPND%=:                                        \n\t"

        "_N128_Tail_ST%=:                                     \n\t"
        "andi                   t3, %[osz1], 127              \n\t"
        "beqz                   t3, _N128_Tail_ND%=           \n\t"
        "_M8in32_Tail_LPST%=:                                 \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu        \n\t"

        UNPACK_X8_M32N16_LD_DATA

        "vsetvli                t0, t3, e8, m1, tu, mu        \n\t"

        UNPACK_X8_M32N16_VST_M8

        "addi                   t4, t4, -1                    \n\t"
        "add                    a1, s9, 128                   \n\t"
        "add                    a2, s9, 128+512               \n\t"
        "add                    s9, s9, 128                   \n\t"
        "bgtz                   t4, _M8in32_Tail_LPST%=       \n\t"
        "_M8in32_Tail_LPND%=:                                 \n\t"
        "_N128_Tail_ND%=:                                     \n\t"

        // update src M32
        "add                    a1, s11, %[ist0]              \n\t"
        "add                    s9, s11, %[ist0]              \n\t"
        "add                    s10, s11, %[ist0]             \n\t"
        "add                    s11, s11, %[ist0]             \n\t"
        "addi                   a2, a1, 512                   \n\t"
        // update dst M32
        "add                    s1, s6, a6                    \n\t"
        "add                    s5, s6, a6                    \n\t"
        "add                    s6, s6, a6                    \n\t"
        "add                    s2, s1, %[ost0]               \n\t"
        "sh1add                 s3, %[ost0], s1               \n\t"
        "sh1add                 s4, %[ost0], s2               \n\t"
        // update LP counter _M8in32
        "li                     t4, 4                         \n\t"
        // update LP counter _N128
        "srli                   t3, %[osz1], 7                \n\t"
        // t2 = osz0 / 32 = M / 32
        "addi                   t2, t2, -1                    \n\t"
        "bgtz                   t2, _M32_LPST%=               \n\t"
        "_M32_LPND%=:                                         \n\t"

        // Branch of M less than 32
        "_M32_Tail_ST%=:                                      \n\t"

        // t5 = osz0 % 32 = M % 32
        "andi                   t5, %[osz0], 31               \n\t"
        // quit if there is no M32 Tail
        "beqz                   t5, _QUIT%=                   \n\t"
        // t3 = osz1 / 128 = N / 128
        "beqz                   t3, _M32T_N128_Tail_ST%=      \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu        \n\t"
        "_M32T_N128_LPST%=:                                   \n\t"
        "_M32T_M8in32_LPST%=:                                 \n\t"

        UNPACK_X8_M32N16_LD_DATA

        "vse8.v                 v24, (s1)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s1, s1, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"
        "vse8.v                 v25, (s2)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s2, s2, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"
        "vse8.v                 v26, (s3)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s3, s3, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"
        "vse8.v                 v27, (s4)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s4, s4, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"

        "vse8.v                 v28, (s1)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s1, s1, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"
        "vse8.v                 v29, (s2)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s2, s2, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"
        "vse8.v                 v30, (s3)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s3, s3, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"
        "vse8.v                 v31, (s4)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s4, s4, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_LPND%=       \n\t"

        "addi                   t4, t4, -1                    \n\t"
        "add                    a1, s9, 128                   \n\t"
        "add                    a2, s9, 128+512               \n\t"
        "add                    s9, s9, 128                   \n\t"
        "bgtz                   t4, _M32T_M8in32_LPST%=       \n\t"
        "_M32T_M8in32_LPND%=:                                 \n\t"

        // update src N128
        "sh3add                 a1, %[ist1], s10              \n\t"
        "sh3add                 s9, %[ist1], s10              \n\t"
        "sh3add                 s10, %[ist1], s10             \n\t"
        "addi                   a2, a1, 512                   \n\t"
        // update dst N128
        "add                    s1, s5, 128                   \n\t"
        "addi                   s5, s5, 128                   \n\t"
        "add                    s2, s1, %[ost0]               \n\t"
        "sh1add                 s3, %[ost0], s1               \n\t"
        "sh1add                 s4, %[ost0], s2               \n\t"
        //
        "addi                   t3, t3, -1                    \n\t"
        // update LP counter _M8in32
        "li                     t4, 4                         \n\t"
        "andi                   t5, %[osz0], 31               \n\t"
        "bgtz                   t3, _M32T_N128_LPST%=         \n\t"
        "_M32T_N128_LPND%=:                                   \n\t"

        "_M32T_N128_Tail_ST%=:                                \n\t"
        // quit if there is no N128 Tail
        "andi                   t3, %[osz1], 127              \n\t"
        "beqz                   t3, _QUIT%=                   \n\t"
        "_M32T_M8in32_Tail_LPST%=:                            \n\t"
        "vsetvli                t0, x0, e8, m1, tu, mu        \n\t"

        UNPACK_X8_M32N16_LD_DATA

        "vsetvli                t0, t3, e8, m1, tu, mu        \n\t"
        "vse8.v                 v24, (s1)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s1, s1, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"
        "vse8.v                 v25, (s2)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s2, s2, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"
        "vse8.v                 v26, (s3)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s3, s3, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"
        "vse8.v                 v27, (s4)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s4, s4, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"

        "vse8.v                 v28, (s1)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s1, s1, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"
        "vse8.v                 v29, (s2)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s2, s2, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"
        "vse8.v                 v30, (s3)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s3, s3, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"
        "vse8.v                 v31, (s4)                     \n\t"
        "addi                   t5, t5, -1                    \n\t"
        "add                    s4, s4, a5                    \n\t"
        "blez                   t5, _M32T_M8in32_Tail_LPND%=  \n\t"

        "addi                   t4, t4, -1                    \n\t"
        "add                    a1, s9, 128                   \n\t"
        "add                    a2, s9, 128+512               \n\t"
        "add                    s9, s9, 128                   \n\t"
        "bgtz                   t4, _M32T_M8in32_Tail_LPST%=  \n\t"
        "_M32T_M8in32_Tail_LPND%=:                            \n\t"
        "_M32T_N128_Tail_ND%=:                                \n\t"

        "_QUIT%=:                                             \n\t"
        :
        : [SRC] "r"(in), [DST] "r"(out), [osz0] "r"(out_size0), [osz1] "r"(out_size1), [ost0] "r"(out_stride),
          [ist0] "r"(in_stride0), [ist1] "r"(in_stride1)
        : "cc", "memory", "t0", "t2", "t3", "t4", "t5", "s1", "s2", "s3", "s4", "s5", "s6", "s9", "s10", "s11", "a1",
          "a2", "a5", "a6");
}

SPINE_FORCE_INLINE void _spe_unpack_x8_m8n8(const void *  in,
                                            int64_t       in_size_1,
                                            const int64_t in_stride_0,
                                            void *        out,
                                            int64_t       out_size_0,
                                            int64_t       out_size_1,
                                            const int64_t out_stride_0) {

    asm volatile(

        "LOOP_M%=:                                            \n\t"
        "addi                   a1, %[SRC], 0                 \n\t"
        "addi                   s1, %[DST], 0                 \n\t"
        "add                    s2, %[DST], %[ost0]           \n\t"
        "add                    s3, s2, %[ost0]               \n\t"
        "add                    s4, s3, %[ost0]               \n\t"
        "add                    s5, s4, %[ost0]               \n\t"
        "add                    s6, s5, %[ost0]               \n\t"
        "add                    s7, s6, %[ost0]               \n\t"
        "add                    s8, s7, %[ost0]               \n\t"
        "addi                   t1, %[osz1], 0                \n\t"
        "slli                   t3, %[isz1], 6                \n\t"

        "LOOP_N%=:                                            \n\t"
        "addi                   t2, %[osz0], 0                \n\t"
        "vsetvli                t0, t3, e8, m8, tu, mu        \n\t"
        "vle8.v                 v0, (a1)                      \n\t"
        "add                    a1, a1, t0                    \n\t"
        "sub                    t3, t3, t0                    \n\t"
        "vsetvli                t0, zero, e64, m1, tu, mu     \n\t"

        "smt.vpack.vv           v8, v0, v1, 0                 \n\t"
        "smt.vpack.vv           v10, v2, v3, 0                \n\t"
        "smt.vpack.vv           v12, v4, v5, 0                \n\t"
        "smt.vpack.vv           v14, v6, v7, 0                \n\t"

        "smt.vpack.vv           v16, v8, v9, 0                \n\t"
        "smt.vpack.vv           v18, v10, v11, 0              \n\t"
        "smt.vpack.vv           v20, v12, v13, 0              \n\t"
        "smt.vpack.vv           v22, v14, v15, 0              \n\t"

        "smt.vpack.vv           v24, v16, v18, 2              \n\t"
        "smt.vpack.vv           v26, v17, v19, 2              \n\t"
        "smt.vpack.vv           v28, v20, v22, 2              \n\t"
        "smt.vpack.vv           v30, v21, v23, 2              \n\t"

        "smt.vpack.vv           v16, v24, v28, 3              \n\t"
        "smt.vpack.vv           v18, v25, v29, 3              \n\t"
        "smt.vpack.vv           v20, v26, v30, 3              \n\t"
        "smt.vpack.vv           v22, v27, v31, 3              \n\t"

        "vsetvli                t0, t1, e8, m1, tu, mu        \n\t"

        "vse8.v                 v16, (s1)                     \n\t"
        "addi                   s1, s1, 128                   \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v17, (s2)                     \n\t"
        "addi                   s2, s2, 128                   \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v18, (s3)                     \n\t"
        "add                    s3, s3, t0                    \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v19, (s4)                     \n\t"
        "add                    s4, s4, t0                    \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v20, (s5)                     \n\t"
        "add                    s5, s5, t0                    \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v21, (s6)                     \n\t"
        "add                    s6, s6, t0                    \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v22, (s7)                     \n\t"
        "add                    s7, s7, t0                    \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "beqz                   t2, END_STORE%=               \n\t"

        "vse8.v                 v23, (s8)                     \n\t"
        "add                    s8, s8, t0                    \n\t"

        "END_STORE%=:                                         \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "bnez                   t1, LOOP_N%=                  \n\t"
        "addi                   %[osz0], %[osz0], -8          \n\t"
        "add                    %[SRC], %[SRC], %[ist0]       \n\t"
        "sh3add                 %[DST], %[ost0], %[DST]       \n\t"
        "bgtz                   %[osz0], LOOP_M%=             \n\t"

        : [SRC] "+r"(in), [DST] "+r"(out)
        : [osz0] "r"(out_size_0), [osz1] "r"(out_size_1), [ost0] "r"(out_stride_0), [ist0] "r"(in_stride_0),
          [isz1] "r"(in_size_1)
        : "cc", "memory", "t1", "t2", "t3", "a1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
}

}  // namespace mlir::speir::spekernel::ime2
