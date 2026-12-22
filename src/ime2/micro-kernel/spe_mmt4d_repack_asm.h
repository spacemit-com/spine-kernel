// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef MMT4D_REPACK_ASM_IME2
#define MMT4D_REPACK_ASM_IME2
// clang-format off


/**
- Operator function: Compute mmt4d_repack
- Supported arch info: rvv1.0, vlen=1024bit
- Data layout: mb=16, nb=32, kb=8
- A: [kc][mb][kb]
- B: [kc][nb][kb]
- C: [2][4][8][8]
- Supported epilogues:
- (1) EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP
- (2) EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD
- Vector register allocation:
- A: v0, v1, v2, v3
- B: v4, v5, v6, v7, v8, v9, v10, v11
- C: v16 to v31, total 16 registers
*/

#define _B0         "s1"
#define _TMP_C      "s1"
#define _B1         "s2"
#define _BACKUP_C   "s2"
#define _B2         "s3"
#define _B3         "s4"
#define _A0         "s5"
#define _A1         "s6"
#define _TMP_VL     "t0"
#define _TMP_MB     "t1"
#define _TMP_NB     "t1"
#define _MB         "%[mr]"
#define _NB         "%[nr]"
#define _A          "%[a]"
#define _B          "%[b]"
#define _C          "%[c]"
#define _OS0        "%[os0]" // out_stride_0
#define _OS1        "%[os1]" // out_stride_1
#define _OUT        "%[out]"
#define _KC         "%[kc]"
#define _MIN        "%[min_f]"
#define _MAX        "%[max_f]"
#define _BIAS       "%[bias]"

/**
 * A offset_bytes:256=2 * 8 * 8 * 2
 * B offset_bytes:512=2 * 8 * 8 * 2
 */
#define MMT4D_REPACK_F16_M16N32K8_PREPROCESS_IMPL(A, A0, A1, B, B0, B1, B2, B3, TMP_VL)         \
    "addi               " B0 ", " B ", 0                        \n\t"                           \
    "addi               " B1 ", " B ", 128                      \n\t"                           \
    "addi               " B2 ", " B ", 2*128                    \n\t"                           \
    "addi               " B3 ", " B ", 3*128                    \n\t"                           \
    "addi               " A0 ", " A ", 0                        \n\t"                           \
    "addi               " A1 ", " A ", 128                      \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e16, m8, tu, mu      \n\t"                           \
    "vmv.v.x            v16, zero                               \n\t"                           \
    "vmv.v.x            v24, zero                               \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "vle16.v            v0, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", 256                     \n\t"                           \
    "vle16.v            v4, (" B0 ")                            \n\t"                           \
    "add                " B0 ", " B0 ", 512                     \n\t"                           \
    "vle16.v            v6, (" B1 ")                            \n\t"                           \
    "add                " B1 ", " B1 ", 512                     \n\t"                           \
    "vle16.v            v8, (" B2 ")                            \n\t"                           \
    "add                " B2 ", " B2 ", 512                     \n\t"                           \
    "vle16.v            v10, (" B3 ")                           \n\t"                           \
    "add                " B3 ", " B3 ", 512                     \n\t"                           \
    "vle16.v            v2, (" A1 ")                            \n\t"                           \
    "add                " A1 ", " A1 ", 256                     \n\t"

#define MMT4D_REPACK_F16_M16N32K8_PREPROCESS MMT4D_REPACK_F16_M16N32K8_PREPROCESS_IMPL(_A, _A0, _A1, _B, _B0, _B1, _B2, _B3, _TMP_VL)

#define MMT4D_REPACK_F16_M16N32K8_COMPUTE_IMPL(KC, A0, A1, B0, B1, B2, B3, TMP_VL)              \
    "addi               " KC ", " KC ", -1                      \n\t"                           \
    "blez               " KC ", CMP_TAIL%=                      \n\t"                           \
    "CMP_LOOP%=:                                                \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "smt.vfwmadot       v16, v0, v4                             \n\t"                           \
    "vle16.v            v1, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", 256                     \n\t"                           \
    "smt.vfwmadot       v18, v0, v6                             \n\t"                           \
    "vle16.v            v5, (" B0 ")                            \n\t"                           \
    "add                " B0 ", " B0 ", 512                     \n\t"                           \
    "smt.vfwmadot       v20, v0, v8                             \n\t"                           \
    "vle16.v            v7, (" B1 ")                            \n\t"                           \
    "add                " B1 ", " B1 ", 512                     \n\t"                           \
    "smt.vfwmadot       v22, v0, v10                            \n\t"                           \
    "vle16.v            v9, (" B2 ")                            \n\t"                           \
    "add                " B2 ", " B2 ", 512                     \n\t"                           \
    "smt.vfwmadot       v24, v2, v4                             \n\t"                           \
    "vle16.v            v11, (" B3 ")                           \n\t"                           \
    "add                " B3 ", " B3 ", 512                     \n\t"                           \
    "smt.vfwmadot       v26, v2, v6                             \n\t"                           \
    "vle16.v            v3, (" A1 ")                            \n\t"                           \
    "add                " A1 ", " A1 ", 256                     \n\t"                           \
    "smt.vfwmadot       v28, v2, v8                             \n\t"                           \
    "smt.vfwmadot       v30, v2, v10                            \n\t"                           \
    "smt.vfwmadot       v16, v1, v5                             \n\t"                           \
    "vle16.v            v0, (" A0 ")                            \n\t"                           \
    "add                " A0 ", " A0 ", 256                     \n\t"                           \
    "smt.vfwmadot       v18, v1, v7                             \n\t"                           \
    "vle16.v            v4, (" B0 ")                            \n\t"                           \
    "add                " B0 ", " B0 ", 512                     \n\t"                           \
    "smt.vfwmadot       v20, v1, v9                             \n\t"                           \
    "vle16.v            v6, (" B1 ")                            \n\t"                           \
    "add                " B1 ", " B1 ", 512                     \n\t"                           \
    "smt.vfwmadot       v22, v1, v11                            \n\t"                           \
    "vle16.v            v8, (" B2 ")                            \n\t"                           \
    "add                " B2 ", " B2 ", 512                     \n\t"                           \
    "smt.vfwmadot       v24, v3, v5                             \n\t"                           \
    "vle16.v            v10, (" B3 ")                           \n\t"                           \
    "add                " B3 ", " B3 ", 512                     \n\t"                           \
    "smt.vfwmadot       v26, v3, v7                             \n\t"                           \
    "vle16.v            v2, (" A1 ")                            \n\t"                           \
    "add                " A1 ", " A1 ", 256                     \n\t"                           \
    "smt.vfwmadot       v28, v3, v9                             \n\t"                           \
    "smt.vfwmadot       v30, v3, v11                            \n\t"                           \
    "addi               " KC ", " KC ", -2                      \n\t"                           \
    "bgtz               " KC ", CMP_LOOP%=                      \n\t"                           \
    "bltz               " KC ", CMP_END%=                       \n\t"                           \
    "CMP_TAIL%=:                                                \n\t"                           \
    "smt.vfwmadot       v16, v0, v4                             \n\t"                           \
    "smt.vfwmadot       v18, v0, v6                             \n\t"                           \
    "smt.vfwmadot       v20, v0, v8                             \n\t"                           \
    "smt.vfwmadot       v22, v0, v10                            \n\t"                           \
    "smt.vfwmadot       v24, v2, v4                             \n\t"                           \
    "smt.vfwmadot       v26, v2, v6                             \n\t"                           \
    "smt.vfwmadot       v28, v2, v8                             \n\t"                           \
    "smt.vfwmadot       v30, v2, v10                            \n\t"                           \
    "CMP_END%=:                                                 \n\t"

#define MMT4D_REPACK_F16_M16N32K8_COMPUTE MMT4D_REPACK_F16_M16N32K8_COMPUTE_IMPL(_KC,_A0, _A1, _B0, _B1, _B2, _B3, _TMP_VL)

#define MMT4D_REPACK_F16_M16N32K8_MINMAX_CLIP_IMPL(MIN, MAX, TMP_VL)                            \
    "vsetvli            " TMP_VL  ", zero, e32, m2, tu, mu      \n\t"                           \
    "vfmin.vf           v16, v16, " MAX "                       \n\t"                           \
    "vfmin.vf           v18, v18, " MAX "                       \n\t"                           \
    "vfmin.vf           v20, v20, " MAX "                       \n\t"                           \
    "vfmin.vf           v22, v22, " MAX "                       \n\t"                           \
    "vfmin.vf           v24, v24, " MAX "                       \n\t"                           \
    "vfmin.vf           v26, v26, " MAX "                       \n\t"                           \
    "vfmin.vf           v28, v28, " MAX "                       \n\t"                           \
    "vfmin.vf           v30, v30, " MAX "                       \n\t"                           \
    "vfmax.vf           v16, v16, " MIN "                       \n\t"                           \
    "vfmax.vf           v18, v18, " MIN "                       \n\t"                           \
    "vfmax.vf           v20, v20, " MIN "                       \n\t"                           \
    "vfmax.vf           v22, v22, " MIN "                       \n\t"                           \
    "vfmax.vf           v24, v24, " MIN "                       \n\t"                           \
    "vfmax.vf           v26, v26, " MIN "                       \n\t"                           \
    "vfmax.vf           v28, v28, " MIN "                       \n\t"                           \
    "vfmax.vf           v30, v30, " MIN "                       \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "vfncvt.f.f.w       v16, v16                                \n\t"                           \
    "vfncvt.f.f.w       v18, v18                                \n\t"                           \
    "vfncvt.f.f.w       v20, v20                                \n\t"                           \
    "vfncvt.f.f.w       v22, v22                                \n\t"                           \
    "vfncvt.f.f.w       v24, v24                                \n\t"                           \
    "vfncvt.f.f.w       v26, v26                                \n\t"                           \
    "vfncvt.f.f.w       v28, v28                                \n\t"                           \
    "vfncvt.f.f.w       v30, v30                                \n\t"

#define  MMT4D_REPACK_F16_M16N32K8_BIAS_INPLACE(BIAS, TMP_VL)                                   \
    "blez               " BIAS ", BIAS_END%=                    \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e32, m1, tu, mu      \n\t"                           \
    "vle32.v            v0, (" BIAS ")                          \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e32, m1, tu, mu      \n\t"                           \
    "smt.vpack.vv       v4,  v0,  v0, 2                         \n\t"                           \
    "smt.vpack.vv       v0,  v4,  v4, 3                         \n\t"                           \
    "smt.vpack.vv       v2,  v5,  v5, 3                         \n\t"                           \
    "vfadd.vv           v16, v16, v0                            \n\t"                           \
    "vfadd.vv           v17, v17, v0                            \n\t"                           \
    "vfadd.vv           v24, v24, v0                            \n\t"                           \
    "vfadd.vv           v25, v25, v0                            \n\t"                           \
    "vfadd.vv           v18, v18, v1                            \n\t"                           \
    "vfadd.vv           v19, v19, v1                            \n\t"                           \
    "vfadd.vv           v26, v26, v1                            \n\t"                           \
    "vfadd.vv           v27, v27, v1                            \n\t"                           \
    "vfadd.vv           v20, v20, v2                            \n\t"                           \
    "vfadd.vv           v21, v21, v2                            \n\t"                           \
    "vfadd.vv           v28, v28, v2                            \n\t"                           \
    "vfadd.vv           v29, v29, v2                            \n\t"                           \
    "vfadd.vv           v22, v22, v3                            \n\t"                           \
    "vfadd.vv           v23, v23, v3                            \n\t"                           \
    "vfadd.vv           v30, v30, v3                            \n\t"                           \
    "vfadd.vv           v31, v31, v3                            \n\t"                           \
    "BIAS_END%=:                                                \n\t"                           \

#define MMT4D_REPACK_F16_M16N32K8_ADD_BIAS_MINMAXCLIP                                           \
    MMT4D_REPACK_F16_M16N32K8_BIAS_INPLACE(_BIAS, _TMP_VL)                                      \
    MMT4D_REPACK_F16_M16N32K8_MINMAX_CLIP_IMPL(_MIN, _MAX, _TMP_VL)

#define MMT4D_REPACK_F16_M16N32K8_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_IMPL(BIAS, MB, NB,            \
    C, OS0, OS1, MIN, MAX, TMP_VL, TMP_MB, TMP_NB, TMP_C, BACKUP_C)                             \
    MMT4D_REPACK_F16_M16N32K8_BIAS_INPLACE(BIAS, TMP_VL)                                        \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "mv                 " TMP_NB ", " NB "                      \n\t"                           \
    "mv                 " TMP_C ", " C"                         \n\t"                           \
    "mv                 " BACKUP_C ", " C"                      \n\t"                           \
    "add                " C", " C"," OS0"                       \n\t"                           \
    "vle16.v            v8, (" TMP_C ")                         \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1"            \n\t"                           \
    "blez               " TMP_NB ", ADD_MC0%=                   \n\t"                           \
    "vle16.v            v9, (" TMP_C ")                         \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1"            \n\t"                           \
    "blez               " TMP_NB ", ADD_MC0%=                   \n\t"                           \
    "vle16.v            v10, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1"            \n\t"                           \
    "blez               " TMP_NB ", ADD_MC0%=                   \n\t"                           \
    "vle16.v            v11, (" TMP_C ")                        \n\t"                           \
    "ADD_MC0%=:                                                 \n\t"                           \
    "vfwcvt.f.f.v       v0, v8                                  \n\t"                           \
    "vfwcvt.f.f.v       v2, v9                                  \n\t"                           \
    "vfwcvt.f.f.v       v4, v10                                 \n\t"                           \
    "vfwcvt.f.f.v       v6, v11                                 \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e32, m2, tu, mu      \n\t"                           \
    "vfadd.vv           v16,v16, v0                             \n\t"                           \
    "vfadd.vv           v18,v18, v2                             \n\t"                           \
    "vfadd.vv           v20,v20, v4                             \n\t"                           \
    "vfadd.vv           v22,v22, v6                             \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "mv                 " TMP_MB ", " MB "                      \n\t"                           \
    "addi               " TMP_MB ", " TMP_MB ", -8              \n\t"                           \
    "blez               " TMP_MB ", ADDC_END%=                  \n\t"                           \
    "mv                 " TMP_NB ", " NB "                      \n\t"                           \
    "mv                 " TMP_C ", " C"                         \n\t"                           \
    "add                " C", " C"," OS0"                       \n\t"                           \
    "vle16.v            v8, (" TMP_C ")                         \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1"            \n\t"                           \
    "blez               " TMP_NB ", ADD_MC1%=                   \n\t"                           \
    "vle16.v            v9, (" TMP_C ")                         \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1"            \n\t"                           \
    "blez               " TMP_NB ", ADD_MC1%=                   \n\t"                           \
    "vle16.v            v10, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1"            \n\t"                           \
    "blez               " TMP_NB ", ADD_MC1%=                   \n\t"                           \
    "vle16.v            v11,(" TMP_C ")                         \n\t"                           \
    "ADD_MC1%=:                                                 \n\t"                           \
    "vfwcvt.f.f.v       v0, v8                                  \n\t"                           \
    "vfwcvt.f.f.v       v2, v9                                  \n\t"                           \
    "vfwcvt.f.f.v       v4, v10                                 \n\t"                           \
    "vfwcvt.f.f.v       v6, v11                                 \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e32, m2, tu, mu      \n\t"                           \
    "vfadd.vv           v24,v24, v0                             \n\t"                           \
    "vfadd.vv           v26,v26, v2                             \n\t"                           \
    "vfadd.vv           v28,v28, v4                             \n\t"                           \
    "vfadd.vv           v30,v30, v6                             \n\t"                           \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "ADDC_END%=:                                                \n\t"                           \
    "mv                 " C ", " BACKUP_C "                     \n\t"                           \
    MMT4D_REPACK_F16_M16N32K8_MINMAX_CLIP_IMPL(MIN, MAX, TMP_VL)

#define MMT4D_REPACK_F16_M16N32K8_ADD_BIAS_MINMAXCLIP_INPLACE_ADD \
    MMT4D_REPACK_F16_M16N32K8_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_IMPL(_BIAS, _MB, _NB, _OUT, _OS0, _OS1, _MIN, _MAX, _TMP_VL, _TMP_MB, _TMP_NB, _TMP_C, _BACKUP_C)


#define  MMT4D_REPACK_F16_M16N32K8_STORE_IMPL(MB, NB, OS0, OS1, C, TMP_VL, TMP_MB, TMP_NB, TMP_C)   \
    "vsetvli            " TMP_VL  ", zero, e16, m1, tu, mu      \n\t"                           \
    "STORE_MC0%=:                                               \n\t"                           \
    "mv                 " TMP_NB ", " NB "                      \n\t"                           \
    "mv                 " TMP_C ", " C "                        \n\t"                           \
    "add                " C ", " C "," OS0 "                    \n\t"                           \
    "vse16.v            v16, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_MC1%=                 \n\t"                           \
    "vse16.v            v18, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_MC1%=                 \n\t"                           \
    "vse16.v            v20, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_MC1%=                 \n\t"                           \
    "vse16.v            v22, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_MC1%=                 \n\t"                           \
    "STORE_MC1%=:                                               \n\t"                           \
    "mv                 " TMP_MB ", " MB "                      \n\t"                           \
    "addi               " TMP_MB ", " TMP_MB ", -8              \n\t"                           \
    "blez               " TMP_MB ", STORE_END%=                 \n\t"                           \
    "mv                 " TMP_NB ", " NB "                      \n\t"                           \
    "mv                 " TMP_C ", " C "                        \n\t"                           \
    "add                " C ", " C "," OS0 "                    \n\t"                           \
    "vse16.v            v24, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_END%=                 \n\t"                           \
    "vse16.v            v26, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_END%=                 \n\t"                           \
    "vse16.v            v28, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_END%=                 \n\t"                           \
    "vse16.v            v30, (" TMP_C ")                        \n\t"                           \
    "addi               " TMP_NB ", " TMP_NB ", -8              \n\t"                           \
    "add                " TMP_C ", " TMP_C ", " OS1 "           \n\t"                           \
    "blez               " TMP_NB ", STORE_END%=                 \n\t"                           \
    "STORE_END%=:                                               \n\t"

#define MMT4D_REPACK_F16_M16N32K8_STORE                                                         \
        MMT4D_REPACK_F16_M16N32K8_STORE_IMPL(_MB, _NB, _OS0, _OS1, _OUT, _TMP_VL, _TMP_MB, _TMP_NB, _TMP_C)

// clang-format on
#endif
