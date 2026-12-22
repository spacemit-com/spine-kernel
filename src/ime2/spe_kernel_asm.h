// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_asm_operands.h"

// clang-format off

// Accumulate into VD in tuple order. The caller sets vtype and MCPM.BF16.
// SPE_ASM_MM(i8, i8, i32, (v16, v2, v8), (v18, v2, v9))
// SPE_ASM_MM(u8, i8, i32, (v16, v2, v8, 1))      -> smt.vmadot1us
// SPE_ASM_MM(i4, i4, i32, (v16, v2, v8, v0, 1))  -> smt.vmadot.sp
// SPE_ASM_MM(i8, i8, f16, (v16, v2, v8, v0, 3))  -> smt.vmadot.hp
// SPE_ASM_MM(f16, f16, f32, (v16, v2, v8, 2))    -> smt.vfwmadot2
#define SPE_ASM_MM(LHS_TYPE, RHS_TYPE, ACC_TYPE, ...)                                  \
    "" SPE_ASM_DETAIL_FOR_EACH(SPE_ASM_DETAIL_MM_OP(LHS_TYPE, RHS_TYPE, ACC_TYPE),     \
                               __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_OP(LHS, RHS, ACC) SPE_ASM_DETAIL_MM_##ACC(LHS, RHS)
#define SPE_ASM_DETAIL_MM_i32(LHS, RHS) SPE_ASM_DETAIL_MM_INT_##LHS##_##RHS
#define SPE_ASM_DETAIL_MM_f32(LHS, RHS) SPE_ASM_DETAIL_MM_FP_##LHS##_##RHS
#define SPE_ASM_DETAIL_MM_f16(LHS, RHS) SPE_ASM_DETAIL_MM_INT_##LHS##_##RHS(".hp")
#define SPE_ASM_DETAIL_MM_bf16 SPE_ASM_DETAIL_MM_f16

// Integer and scaled dots share the same signedness suffix and element width.
#define SPE_ASM_DETAIL_MM_INT_i8_i8(...) SPE_ASM_DETAIL_MM_INT("",   i8, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_u8_u8(...) SPE_ASM_DETAIL_MM_INT("u",  i8, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_u8_i8(...) SPE_ASM_DETAIL_MM_INT("us", i8, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_i8_u8(...) SPE_ASM_DETAIL_MM_INT("su", i8, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_i4_i4(...) SPE_ASM_DETAIL_MM_INT("",   i4, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_u4_u4(...) SPE_ASM_DETAIL_MM_INT("u",  i4, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_u4_i4(...) SPE_ASM_DETAIL_MM_INT("us", i4, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_INT_i4_u4(...) SPE_ASM_DETAIL_MM_INT("su", i4, __VA_ARGS__)

// For f16/bf16, the single ".hp" argument selects AUX before FOR_EACH expands.
// Integer tuples select dense (3), sliding (4, i8 only) or sparse (5) dots.
#define SPE_ASM_DETAIL_MM_FORM(A, B, C, D, E, FORM, ...) SPE_ASM_DETAIL_MM_##FORM
#define SPE_ASM_DETAIL_MM_INT(SIGN, WIDTH, ...)                                        \
    SPE_ASM_DETAIL_MM_FORM(__VA_ARGS__, SP, SLIDE_##WIDTH, DENSE, INVALID, AUX, _)     \
        (SIGN, WIDTH, __VA_ARGS__)
#define SPE_ASM_DETAIL_MM_DENSE(SIGN, WIDTH, VD, LHS, RHS)                             \
    "smt.vmadot" SIGN " " #VD ", " #LHS ", " #RHS ", " #WIDTH               "\n\t"
#define SPE_ASM_DETAIL_MM_SLIDE_i8(SIGN, WIDTH, VD, LHS, RHS, OFFSET)                  \
    SPE_ASM_DETAIL_MM_DENSE(SPE_ASM_DETAIL_MM_OFFSET_##OFFSET SIGN, WIDTH, VD, LHS, RHS)
#define SPE_ASM_DETAIL_MM_OFFSET_0 ""
#define SPE_ASM_DETAIL_MM_OFFSET_1 "1"
#define SPE_ASM_DETAIL_MM_OFFSET_2 "2"
#define SPE_ASM_DETAIL_MM_OFFSET_3 "3"

// Sparse and scaled dots use v0 or v1. Mask indices are 0..3 for i8 and 0..1 for i4.
// Scale indices are 0..7. FOR_EACH supplies the tuple after the .hp prefix.
#define SPE_ASM_DETAIL_MM_SP(SIGN, WIDTH, ...)                                         \
    SPE_ASM_DETAIL_MM_AUX(SIGN, WIDTH, ".sp")(__VA_ARGS__)
#define SPE_ASM_DETAIL_MM_AUX(SIGN, WIDTH, MODE)                                       \
    "smt.vmadot" SIGN MODE " " SPE_ASM_DETAIL_MM_AUX_##WIDTH
#define SPE_ASM_DETAIL_MM_AUX_i8(...)                                                  \
    SPE_ASM_DETAIL_MM_AUX_ARGS(__VA_ARGS__) ", i8"                          "\n\t"
#define SPE_ASM_DETAIL_MM_AUX_i4(...)                                                  \
    SPE_ASM_DETAIL_MM_AUX_ARGS(__VA_ARGS__) ", i4"                          "\n\t"
#define SPE_ASM_DETAIL_MM_AUX_ARGS(VD, LHS, RHS, AUX, INDEX)                           \
    #VD ", " #LHS ", " #RHS ", " #AUX ", " #INDEX

#define SPE_ASM_DETAIL_MM_FP_f16_f16(...)                                              \
    SPE_ASM_DETAIL_MM_FORM(__VA_ARGS__, INVALID, FP_SLIDE, FP_DENSE, unused)(__VA_ARGS__)
#define SPE_ASM_DETAIL_MM_FP_bf16_bf16 SPE_ASM_DETAIL_MM_FP_f16_f16
#define SPE_ASM_DETAIL_MM_FP_DENSE(...) SPE_ASM_DETAIL_MM_FP_SLIDE(__VA_ARGS__, 0)
#define SPE_ASM_DETAIL_MM_FP_SLIDE(VD, LHS, RHS, OFFSET)                               \
    "smt.vfwmadot" SPE_ASM_DETAIL_MM_OFFSET_##OFFSET " "                               \
    #VD ", " #LHS ", " #RHS                                                 "\n\t"

// Leading attributes select one instruction for all (VD, VS1, VS2, IMM2) tuples.
// SPE_ASM_PACK((v16, v0, v1, 1), (v18, v2, v3, 1)) interleaves into even VD pairs.
// SPE_ASM_PACK(SAT, (v16, v24, v26, 2), (v17, v25, v27, 2)) narrows with saturation.
#define SPE_ASM_PACK(...) SPE_ASM_DETAIL_PACK_HEAD(__VA_ARGS__, , )(__VA_ARGS__)

// A tuple or an empty ZIP/PRODUCT gives tag 0 for an omitted attribute.
#define SPE_ASM_DETAIL_PACK_HEAD(A, B, ...)                                            \
    SPE_ASM_DETAIL_PACK_MODE(SPE_ASM_DETAIL_PACK_TAG(A), SPE_ASM_DETAIL_PACK_TAG(B))
#define SPE_ASM_DETAIL_PACK_TAG(X) SPE_ASM_DETAIL_EACH_SELECT(SPE_ASM_DETAIL_PACK_PROBE X (), X)
#define SPE_ASM_DETAIL_PACK_PROBE(...) , 0,
#define SPE_ASM_DETAIL_PACK_MODE(A, B) SPE_ASM_DETAIL_PACK_MODE_I(A, B)
#define SPE_ASM_DETAIL_PACK_MODE_I(A, B) SPE_ASM_DETAIL_PACK_##A##_##B

#define SPE_ASM_DETAIL_PACK_0_0(...)               SPE_ASM_DETAIL_PACK_EMIT("smt.vpack",    __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_DEINTERLEAVE_0(A, ...) SPE_ASM_DETAIL_PACK_EMIT("smt.vupack",   __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_NARROW_0(A, ...)       SPE_ASM_DETAIL_PACK_EMIT("smt.vnpack",   __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_NARROW4_0(A, ...)      SPE_ASM_DETAIL_PACK_EMIT("smt.vnpack4",  __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_SAT_0(A, ...)          SPE_ASM_DETAIL_PACK_EMIT("smt.vnspack",  __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_NARROW_SAT(A, B, ...)  SPE_ASM_DETAIL_PACK_SAT_0(B, __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_NARROW4_SAT(A, B, ...) SPE_ASM_DETAIL_PACK_EMIT("smt.vnspack4", __VA_ARGS__)
#define SPE_ASM_DETAIL_PACK_SAT_NARROW  SPE_ASM_DETAIL_PACK_NARROW_SAT
#define SPE_ASM_DETAIL_PACK_SAT_NARROW4 SPE_ASM_DETAIL_PACK_NARROW4_SAT

#define SPE_ASM_DETAIL_PACK_EMIT(OP, ...)                                              \
    "" SPE_ASM_DETAIL_EACH_RUN(OP, SPE_ASM_DETAIL_PACK_ITEM, SPE_ASM_DETAIL_EACH_END,  \
                               __VA_ARGS__)
// Skip END, format tuples and leave misplaced attributes visible to the compiler.
#define SPE_ASM_DETAIL_PACK_ITEM(OP, X)                                                \
    SPE_ASM_DETAIL_EACH_SELECT(X (), SPE_ASM_DETAIL_LIST_UNPACK)(                      \
        SPE_ASM_DETAIL_LIST_IF_PAREN(OP SPE_ASM_DETAIL_PACK_ARGS, , X, unused) X)
#define SPE_ASM_DETAIL_PACK_ARGS(VD, VS1, VS2, IMM2)                                   \
    ".vv " #VD ", " #VS1 ", " #VS2 ", " #IMM2                               "\n\t"

// clang-format on
