// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef PACK_SLIDE_ASM_IME2
#define PACK_SLIDE_ASM_IME2

#define PACK_SLIDE_M16N16_VLD_M7_0                          \
    "vle8.v               v1, (a1)                    \n\t" \
    "add                  a1, a1, s1                  \n\t" \
    "vle8.v               v2, (a0)                    \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v3, (a1)                    \n\t" \
    "add                  a1, a1, s1                  \n\t" \
    "vle8.v               v4, (a0)                    \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v5, (a1)                    \n\t" \
    "add                  a1, a1, s1                  \n\t" \
    "vle8.v               v6, (a0)                    \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v7, (a1)                    \n\t" \
    "add                  a1, a1, s1                  \n\t"

#define PACK_SLIDE_M16N16_VLD_M8_1                          \
    "vle8.v               v8, (a0)                    \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v9, (a1)                    \n\t" \
    "add                  a1, a1, s1                  \n\t" \
    "vle8.v               v10, (a0)                   \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v11, (a1)                   \n\t" \
    "add                  a1, a1, s1                  \n\t" \
    "vle8.v               v12, (a0)                   \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v13, (a1)                   \n\t" \
    "add                  a1, a1, s1                  \n\t" \
    "vle8.v               v14, (a0)                   \n\t" \
    "add                  a0, a0, s1                  \n\t" \
    "vle8.v               v15, (a1)                   \n\t" \
    "add                  a1, a1, s1                  \n\t"

#define PACK_SLIDE_M16N16_VPACK_N128_0                      \
    "smt.vpack.vv         v16, v0, v1, 1              \n\t" \
    "smt.vpack.vv         v18, v2, v3, 1              \n\t" \
    "smt.vpack.vv         v20, v4, v5, 1              \n\t" \
    "smt.vpack.vv         v22, v6, v7, 1              \n\t" \
    "smt.vpack.vv         v0, v16, v18, 2             \n\t" \
    "smt.vpack.vv         v2, v17, v19, 2             \n\t" \
    "smt.vpack.vv         v4, v20, v22, 2             \n\t" \
    "smt.vpack.vv         v6, v21, v23, 2             \n\t" \
    "smt.vpack.vv         v16, v0, v4, 3              \n\t" \
    "smt.vpack.vv         v18, v1, v5, 3              \n\t" \
    "smt.vpack.vv         v20, v2, v6, 3              \n\t" \
    "smt.vpack.vv         v22, v3, v7, 3              \n\t"

#define PACK_SLIDE_M16N16_VPACK_N128_1                      \
    "smt.vpack.vv         v24, v8, v9, 1              \n\t" \
    "smt.vpack.vv         v26, v10, v11, 1            \n\t" \
    "smt.vpack.vv         v28, v12, v13, 1            \n\t" \
    "smt.vpack.vv         v30, v14, v15, 1            \n\t" \
    "smt.vpack.vv         v8, v24, v26, 2             \n\t" \
    "smt.vpack.vv         v10, v25, v27, 2            \n\t" \
    "smt.vpack.vv         v12, v28, v30, 2            \n\t" \
    "smt.vpack.vv         v14, v29, v31, 2            \n\t" \
    "smt.vpack.vv         v24, v8, v12, 3             \n\t" \
    "smt.vpack.vv         v26, v9, v13, 3             \n\t" \
    "smt.vpack.vv         v28, v10, v14, 3            \n\t" \
    "smt.vpack.vv         v30, v11, v15, 3            \n\t"

#define PACK_SLIDE_M16N64_ST_0                              \
                                                            \
    "vse64.v              v16, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v24, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v17, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v25, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v18, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v26, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v19, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v27, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t"

#define PACK_SLIDE_M16N64_ST_1                              \
                                                            \
    "vse64.v              v20, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v28, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v21, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v29, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v22, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v30, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v23, (a2)                   \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v31, (a3)                   \n\t" \
    "addi                 a3, a3, 256                 \n\t"

#define PACK_SLIDE_M16N64_ST_PAD_0                          \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t"

#define PACK_SLIDE_M16N64_ST_PAD_1                          \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t" \
                                                            \
    "vse64.v              v0, (a2)                    \n\t" \
    "addi                 a2, a2, 256                 \n\t" \
    "vse64.v              v0, (a3)                    \n\t" \
    "addi                 a3, a3, 256                 \n\t"
#endif
