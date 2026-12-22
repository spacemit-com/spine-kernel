// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef PACK_ASM_IME2
#define PACK_ASM_IME2

#define PACK_X8_M32N16_VLD_M8_0               \
    "vle8.v         v0, (s2)            \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v1, (s3)            \n\t" \
    "add            s3, s3, s1          \n\t" \
    "vle8.v         v2, (s2)            \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v3, (s3)            \n\t" \
    "add            s3, s3, s1          \n\t" \
    "vle8.v         v4, (s2)            \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v5, (s3)            \n\t" \
    "add            s3, s3, s1          \n\t" \
    "vle8.v         v6, (s2)            \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v7, (s3)            \n\t" \
    "add            s3, s3, s1          \n\t"

#define PACK_X8_M32N16_VLD_M8_1               \
    "vle8.v         v8, (s2)            \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v9, (s3)            \n\t" \
    "add            s3, s3, s1          \n\t" \
    "vle8.v         v10, (s2)           \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v11, (s3)           \n\t" \
    "add            s3, s3, s1          \n\t" \
    "vle8.v         v12, (s2)           \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v13, (s3)           \n\t" \
    "add            s3, s3, s1          \n\t" \
    "vle8.v         v14, (s2)           \n\t" \
    "add            s2, s2, s1          \n\t" \
    "vle8.v         v15, (s3)           \n\t" \
    "add            s3, s3, s1          \n\t"

#define PACK_X8_M32N16_N128_0                 \
    "smt.vpack.vv   v16, v0, v1, 1      \n\t" \
    "smt.vpack.vv   v18, v2, v3, 1      \n\t" \
    "smt.vpack.vv   v20, v4, v5, 1      \n\t" \
    "smt.vpack.vv   v22, v6, v7, 1      \n\t" \
    "smt.vpack.vv   v0, v16, v18, 2     \n\t" \
    "smt.vpack.vv   v2, v17, v19, 2     \n\t" \
    "smt.vpack.vv   v4, v20, v22, 2     \n\t" \
    "smt.vpack.vv   v6, v21, v23, 2     \n\t" \
    "smt.vpack.vv   v16, v0, v4, 3      \n\t" \
    "smt.vpack.vv   v18, v1, v5, 3      \n\t" \
    "smt.vpack.vv   v20, v2, v6, 3      \n\t" \
    "smt.vpack.vv   v22, v3, v7, 3      \n\t"

#define PACK_X8_M32N16_N128_1                 \
    "smt.vpack.vv   v24, v8, v9, 1      \n\t" \
    "smt.vpack.vv   v26, v10, v11, 1    \n\t" \
    "smt.vpack.vv   v28, v12, v13, 1    \n\t" \
    "smt.vpack.vv   v30, v14, v15, 1    \n\t" \
    "smt.vpack.vv   v8, v24, v26, 2     \n\t" \
    "smt.vpack.vv   v10, v25, v27, 2    \n\t" \
    "smt.vpack.vv   v12, v28, v30, 2    \n\t" \
    "smt.vpack.vv   v14, v29, v31, 2    \n\t" \
    "smt.vpack.vv   v24, v8, v12, 3     \n\t" \
    "smt.vpack.vv   v26, v9, v13, 3     \n\t" \
    "smt.vpack.vv   v28, v10, v14, 3    \n\t" \
    "smt.vpack.vv   v30, v11, v15, 3    \n\t"

#define PACK_X8_M32N16_VST_M16N64_0           \
    "vse8.v         v16, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v24, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t" \
    "vse8.v         v17, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v25, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t" \
    "vse8.v         v18, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v26, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t" \
    "vse8.v         v19, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v27, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t"

#define PACK_X8_M32N16_VST_M16N64_1           \
    "vse8.v         v20, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v28, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t" \
    "vse8.v         v21, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v29, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t" \
    "vse8.v         v22, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v30, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t" \
    "vse8.v         v23, (s4)           \n\t" \
    "addi           s4, s4, 512         \n\t" \
    "vse8.v         v31, (s5)           \n\t" \
    "addi           s5, s5, 512         \n\t"

#define PACK_X16_M16N8                                          \
    "smt.vpack.vv           v16, v0, v1, 1                \n\t" \
    "smt.vpack.vv           v18, v2, v3, 1                \n\t" \
    "smt.vpack.vv           v20, v4, v5, 1                \n\t" \
    "smt.vpack.vv           v22, v6, v7, 1                \n\t" \
                                                                \
    "smt.vpack.vv           v0, v16, v18, 2               \n\t" \
    "smt.vpack.vv           v2, v17, v19, 2               \n\t" \
    "smt.vpack.vv           v4, v20, v22, 2               \n\t" \
    "smt.vpack.vv           v6, v21, v23, 2               \n\t" \
                                                                \
    "smt.vpack.vv           v16, v0, v4, 3                \n\t" \
    "smt.vpack.vv           v18, v1, v5, 3                \n\t" \
    "smt.vpack.vv           v20, v2, v6, 3                \n\t" \
    "smt.vpack.vv           v22, v3, v7, 3                \n\t" \
                                                                \
    "smt.vpack.vv           v24, v8, v9, 1                \n\t" \
    "smt.vpack.vv           v26, v10, v11, 1              \n\t" \
    "smt.vpack.vv           v28, v12, v13, 1              \n\t" \
    "smt.vpack.vv           v30, v14, v15, 1              \n\t" \
                                                                \
    "smt.vpack.vv           v8, v24, v26, 2               \n\t" \
    "smt.vpack.vv           v10, v25, v27, 2              \n\t" \
    "smt.vpack.vv           v12, v28, v30, 2              \n\t" \
    "smt.vpack.vv           v14, v29, v31, 2              \n\t" \
                                                                \
    "smt.vpack.vv           v24, v8, v12, 3               \n\t" \
    "smt.vpack.vv           v26, v9, v13, 3               \n\t" \
    "smt.vpack.vv           v28, v10, v14, 3              \n\t" \
    "smt.vpack.vv           v30, v11, v15, 3              \n\t"
#endif
