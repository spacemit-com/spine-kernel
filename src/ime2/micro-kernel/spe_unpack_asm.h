// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef UNPACK_ASM_IME2
#define UNPACK_ASM_IME2

#define UNPACK_X8_M32N16_LD_DATA                                \
                                                                \
    "vle8.v                 v0, (a1)                      \n\t" \
    "add                    a1, a1, 1024                  \n\t" \
    "vle8.v                 v1, (a2)                      \n\t" \
    "add                    a2, a2, 1024                  \n\t" \
    "vle8.v                 v2, (a1)                      \n\t" \
    "add                    a1, a1, 1024                  \n\t" \
    "vle8.v                 v3, (a2)                      \n\t" \
    "add                    a2, a2, 1024                  \n\t" \
    "vle8.v                 v4, (a1)                      \n\t" \
    "add                    a1, a1, 1024                  \n\t" \
    "vle8.v                 v5, (a2)                      \n\t" \
    "add                    a2, a2, 1024                  \n\t" \
    "vle8.v                 v6, (a1)                      \n\t" \
    "vle8.v                 v7, (a2)                      \n\t" \
                                                                \
    "smt.vpack.vv           v8, v0, v1, 1                 \n\t" \
    "smt.vpack.vv           v10, v2, v3, 1                \n\t" \
    "smt.vpack.vv           v12, v4, v5, 1                \n\t" \
    "smt.vpack.vv           v14, v6, v7, 1                \n\t" \
                                                                \
    "smt.vpack.vv           v16, v8, v10, 2               \n\t" \
    "smt.vpack.vv           v18, v9, v11, 2               \n\t" \
    "smt.vpack.vv           v20, v12, v14, 2              \n\t" \
    "smt.vpack.vv           v22, v13, v15, 2              \n\t" \
                                                                \
    "smt.vpack.vv           v24, v16, v20, 3              \n\t" \
    "smt.vpack.vv           v26, v17, v21, 3              \n\t" \
    "smt.vpack.vv           v28, v18, v22, 3              \n\t" \
    "smt.vpack.vv           v30, v19, v23, 3              \n\t"

#define UNPACK_X8_M32N16_VST_M8                                 \
                                                                \
    "vse8.v                 v24, (s1)                     \n\t" \
    "add                    s1, s1, a5                    \n\t" \
    "vse8.v                 v25, (s2)                     \n\t" \
    "add                    s2, s2, a5                    \n\t" \
    "vse8.v                 v26, (s3)                     \n\t" \
    "add                    s3, s3, a5                    \n\t" \
    "vse8.v                 v27, (s4)                     \n\t" \
    "add                    s4, s4, a5                    \n\t" \
    "vse8.v                 v28, (s1)                     \n\t" \
    "add                    s1, s1, a5                    \n\t" \
    "vse8.v                 v29, (s2)                     \n\t" \
    "add                    s2, s2, a5                    \n\t" \
    "vse8.v                 v30, (s3)                     \n\t" \
    "add                    s3, s3, a5                    \n\t" \
    "vse8.v                 v31, (s4)                     \n\t" \
    "add                    s4, s4, a5                    \n\t"
#endif
