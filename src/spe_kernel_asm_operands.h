// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// clang-format off

// EXPR is a string literal containing an absolute assembler expression.
// Named operands in the expression must use the "i" constraint.
#define SPE_ASM_DETAIL_CHECK_RANGE(EXPR, MIN_VALUE, MAX_VALUE, MSG)                    \
    ".if ((" EXPR ") < " MIN_VALUE ") || ((" EXPR ") > " MAX_VALUE ")"      "\n\t"     \
    "  .error \"" MSG "\""                                                  "\n\t"     \
    ".endif"                                                                "\n\t"

// Check each encoded immediate, including the pointer increment after an unrolled loop.
// SPE_ASM_CHECK_SIMM12("%[unroll] * %[step]", "pointer increment exceeds simm12")
#define SPE_ASM_CHECK_SIMM12(EXPR, MSG)    SPE_ASM_DETAIL_CHECK_RANGE(EXPR, "-2048", "2047", MSG)
#define SPE_ASM_CHECK_RVV_SIMM5(EXPR, MSG) SPE_ASM_DETAIL_CHECK_RANGE(EXPR, "-16",   "15",   MSG)
#define SPE_ASM_CHECK_RVV_UIMM5(EXPR, MSG) SPE_ASM_DETAIL_CHECK_RANGE(EXPR, "0",     "31",   MSG)

// Vector register lists (v0..v31).
#define SPE_ASM_DETAIL_VPR_ARGS(...) __VA_ARGS__
#define SPE_ASM_DETAIL_VPR_SECOND(A, B, ...) B

// The four step selectors return YIELD. For an explicit list, ARGS passes the registers through.
#define SPE_ASM_DETAIL_VPR_MODE_I(...) SPE_ASM_DETAIL_VPR_SECOND(__VA_ARGS__, SPE_ASM_DETAIL_VPR_ARGS, unused)
#define SPE_ASM_DETAIL_VPR_SELECT_MODE(FIRST, SECOND, THIRD, ...) \
    SPE_ASM_DETAIL_VPR_MODE_I(SPE_ASM_DETAIL_VPR_STRIDE_##THIRD((, SPE_ASM_DETAIL_VPR_YIELD,), (), (), (), (), (), (), ()))

// Accept a list of v0..v31, or an inclusive range with FIRST <= LAST and step 1, 2, 4 or 8.
// SPE_ASM_VPR(v7, v2, v7) -> v7, v2, v7.  SPE_ASM_VPR(v1, v10, 4) -> v1, v5, v9.
#define SPE_ASM_VPR(...) SPE_ASM_DETAIL_VPR_SELECT_MODE(__VA_ARGS__, v0, v0, v0)(__VA_ARGS__)

// FOLD_vN applies OP once for each register from v1 through vN. v0 returns the initial slots.
#define SPE_ASM_DETAIL_VPR_FOLD_v0(OP, ...) __VA_ARGS__
#define SPE_ASM_DETAIL_VPR_FOLD_v1(OP, ...) OP(v1, SPE_ASM_DETAIL_VPR_FOLD_v0(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v2(OP, ...) OP(v2, SPE_ASM_DETAIL_VPR_FOLD_v1(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v3(OP, ...) OP(v3, SPE_ASM_DETAIL_VPR_FOLD_v2(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v4(OP, ...) OP(v4, SPE_ASM_DETAIL_VPR_FOLD_v3(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v5(OP, ...) OP(v5, SPE_ASM_DETAIL_VPR_FOLD_v4(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v6(OP, ...) OP(v6, SPE_ASM_DETAIL_VPR_FOLD_v5(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v7(OP, ...) OP(v7, SPE_ASM_DETAIL_VPR_FOLD_v6(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v8(OP, ...) OP(v8, SPE_ASM_DETAIL_VPR_FOLD_v7(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v9(OP, ...) OP(v9, SPE_ASM_DETAIL_VPR_FOLD_v8(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v10(OP, ...) OP(v10, SPE_ASM_DETAIL_VPR_FOLD_v9(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v11(OP, ...) OP(v11, SPE_ASM_DETAIL_VPR_FOLD_v10(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v12(OP, ...) OP(v12, SPE_ASM_DETAIL_VPR_FOLD_v11(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v13(OP, ...) OP(v13, SPE_ASM_DETAIL_VPR_FOLD_v12(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v14(OP, ...) OP(v14, SPE_ASM_DETAIL_VPR_FOLD_v13(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v15(OP, ...) OP(v15, SPE_ASM_DETAIL_VPR_FOLD_v14(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v16(OP, ...) OP(v16, SPE_ASM_DETAIL_VPR_FOLD_v15(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v17(OP, ...) OP(v17, SPE_ASM_DETAIL_VPR_FOLD_v16(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v18(OP, ...) OP(v18, SPE_ASM_DETAIL_VPR_FOLD_v17(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v19(OP, ...) OP(v19, SPE_ASM_DETAIL_VPR_FOLD_v18(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v20(OP, ...) OP(v20, SPE_ASM_DETAIL_VPR_FOLD_v19(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v21(OP, ...) OP(v21, SPE_ASM_DETAIL_VPR_FOLD_v20(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v22(OP, ...) OP(v22, SPE_ASM_DETAIL_VPR_FOLD_v21(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v23(OP, ...) OP(v23, SPE_ASM_DETAIL_VPR_FOLD_v22(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v24(OP, ...) OP(v24, SPE_ASM_DETAIL_VPR_FOLD_v23(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v25(OP, ...) OP(v25, SPE_ASM_DETAIL_VPR_FOLD_v24(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v26(OP, ...) OP(v26, SPE_ASM_DETAIL_VPR_FOLD_v25(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v27(OP, ...) OP(v27, SPE_ASM_DETAIL_VPR_FOLD_v26(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v28(OP, ...) OP(v28, SPE_ASM_DETAIL_VPR_FOLD_v27(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v29(OP, ...) OP(v29, SPE_ASM_DETAIL_VPR_FOLD_v28(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v30(OP, ...) OP(v30, SPE_ASM_DETAIL_VPR_FOLD_v29(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_VPR_FOLD_v31(OP, ...) OP(v31, SPE_ASM_DETAIL_VPR_FOLD_v30(OP, __VA_ARGS__))

// Build v0..LAST, then drop one leading slot per register before FIRST.
#define SPE_ASM_DETAIL_VPR_APPEND_SLOT(R, SLOTS) SLOTS, (, R)
#define SPE_ASM_DETAIL_VPR_TAIL(FIRST, ...) __VA_ARGS__
#define SPE_ASM_DETAIL_VPR_SKIP_SLOT(R, SLOTS) SPE_ASM_DETAIL_VPR_TAIL(SLOTS)
#define SPE_ASM_DETAIL_VPR_RANGE(FIRST, LAST) \
    SPE_ASM_DETAIL_VPR_FOLD_##FIRST(SPE_ASM_DETAIL_VPR_SKIP_SLOT, \
        SPE_ASM_DETAIL_VPR_FOLD_##LAST(SPE_ASM_DETAIL_VPR_APPEND_SLOT, (, v0)))

// A group starts at FIRST, so even an unaligned range uses the requested stride.
#define SPE_ASM_DETAIL_VPR_STRIDE_1(A, B, C, D, E, F, G, H) \
    SPE_ASM_DETAIL_VPR_ARGS A SPE_ASM_DETAIL_VPR_ARGS B SPE_ASM_DETAIL_VPR_ARGS C SPE_ASM_DETAIL_VPR_ARGS D \
    SPE_ASM_DETAIL_VPR_ARGS E SPE_ASM_DETAIL_VPR_ARGS F SPE_ASM_DETAIL_VPR_ARGS G SPE_ASM_DETAIL_VPR_ARGS H
#define SPE_ASM_DETAIL_VPR_STRIDE_2(A, B, C, D, E, F, G, H) \
    SPE_ASM_DETAIL_VPR_ARGS A SPE_ASM_DETAIL_VPR_ARGS C SPE_ASM_DETAIL_VPR_ARGS E SPE_ASM_DETAIL_VPR_ARGS G
#define SPE_ASM_DETAIL_VPR_STRIDE_4(A, B, C, D, E, F, G, H) SPE_ASM_DETAIL_VPR_ARGS A SPE_ASM_DETAIL_VPR_ARGS E
#define SPE_ASM_DETAIL_VPR_STRIDE_8(A, B, C, D, E, F, G, H) SPE_ASM_DETAIL_VPR_ARGS A
#define SPE_ASM_DETAIL_VPR_EMPTY8 (), (), (), (), (), (), (), ()
// Pad short ranges with empty slots so the same stride selector can sample four groups of eight.
// YIELD emits FIRST directly. Leave its slot empty to preserve the stride for later registers.
#define SPE_ASM_DETAIL_VPR_SELECT(OP, ...) SPE_ASM_DETAIL_VPR_SELECT_I(OP, __VA_ARGS__)
#define SPE_ASM_DETAIL_VPR_SELECT_I(OP, \
    A0, A1, A2, A3, A4, A5, A6, A7, B0, B1, B2, B3, B4, B5, B6, B7, \
    C0, C1, C2, C3, C4, C5, C6, C7, D0, D1, D2, D3, D4, D5, D6, D7, ...) \
    OP((), A1, A2, A3, A4, A5, A6, A7) OP(B0, B1, B2, B3, B4, B5, B6, B7) \
    OP(C0, C1, C2, C3, C4, C5, C6, C7) OP(D0, D1, D2, D3, D4, D5, D6, D7)
#define SPE_ASM_DETAIL_VPR_YIELD(FIRST, LAST, STEP) \
    FIRST SPE_ASM_DETAIL_VPR_SELECT(SPE_ASM_DETAIL_VPR_STRIDE_##STEP, SPE_ASM_DETAIL_VPR_RANGE(FIRST, LAST), \
        SPE_ASM_DETAIL_VPR_EMPTY8, SPE_ASM_DETAIL_VPR_EMPTY8, SPE_ASM_DETAIL_VPR_EMPTY8, SPE_ASM_DETAIL_VPR_EMPTY8)

// General-purpose register lists (x0..x31).
#define SPE_ASM_DETAIL_GPR_ARGS(...) __VA_ARGS__
#define SPE_ASM_DETAIL_GPR_SECOND(A, B, ...) B

// The four step selectors return YIELD. For an explicit list, ARGS passes the registers through.
#define SPE_ASM_DETAIL_GPR_MODE_I(...) SPE_ASM_DETAIL_GPR_SECOND(__VA_ARGS__, SPE_ASM_DETAIL_GPR_ARGS, unused)
#define SPE_ASM_DETAIL_GPR_SELECT_MODE(FIRST, SECOND, THIRD, ...) \
    SPE_ASM_DETAIL_GPR_MODE_I(SPE_ASM_DETAIL_GPR_STRIDE_##THIRD((, SPE_ASM_DETAIL_GPR_YIELD,), (), (), (), (), (), (), ()))

// List mode accepts x registers and ABI names, preserving their order and repetitions.
// Range mode uses ascending x0..x31 endpoints and a step of 1, 2, 4 or 8.
// SPE_ASM_GPR(a0, sp, a0) -> a0, sp, a0.  SPE_ASM_GPR(x10, x14, 2) -> x10, x12, x14.
#define SPE_ASM_GPR(...) SPE_ASM_DETAIL_GPR_SELECT_MODE(__VA_ARGS__, x0, x0, x0)(__VA_ARGS__)

// FOLD_xN applies OP once for each register from x1 through xN. x0 returns the initial slots.
#define SPE_ASM_DETAIL_GPR_FOLD_x0(OP, ...) __VA_ARGS__
#define SPE_ASM_DETAIL_GPR_FOLD_x1(OP, ...) OP(x1, SPE_ASM_DETAIL_GPR_FOLD_x0(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x2(OP, ...) OP(x2, SPE_ASM_DETAIL_GPR_FOLD_x1(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x3(OP, ...) OP(x3, SPE_ASM_DETAIL_GPR_FOLD_x2(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x4(OP, ...) OP(x4, SPE_ASM_DETAIL_GPR_FOLD_x3(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x5(OP, ...) OP(x5, SPE_ASM_DETAIL_GPR_FOLD_x4(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x6(OP, ...) OP(x6, SPE_ASM_DETAIL_GPR_FOLD_x5(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x7(OP, ...) OP(x7, SPE_ASM_DETAIL_GPR_FOLD_x6(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x8(OP, ...) OP(x8, SPE_ASM_DETAIL_GPR_FOLD_x7(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x9(OP, ...) OP(x9, SPE_ASM_DETAIL_GPR_FOLD_x8(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x10(OP, ...) OP(x10, SPE_ASM_DETAIL_GPR_FOLD_x9(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x11(OP, ...) OP(x11, SPE_ASM_DETAIL_GPR_FOLD_x10(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x12(OP, ...) OP(x12, SPE_ASM_DETAIL_GPR_FOLD_x11(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x13(OP, ...) OP(x13, SPE_ASM_DETAIL_GPR_FOLD_x12(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x14(OP, ...) OP(x14, SPE_ASM_DETAIL_GPR_FOLD_x13(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x15(OP, ...) OP(x15, SPE_ASM_DETAIL_GPR_FOLD_x14(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x16(OP, ...) OP(x16, SPE_ASM_DETAIL_GPR_FOLD_x15(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x17(OP, ...) OP(x17, SPE_ASM_DETAIL_GPR_FOLD_x16(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x18(OP, ...) OP(x18, SPE_ASM_DETAIL_GPR_FOLD_x17(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x19(OP, ...) OP(x19, SPE_ASM_DETAIL_GPR_FOLD_x18(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x20(OP, ...) OP(x20, SPE_ASM_DETAIL_GPR_FOLD_x19(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x21(OP, ...) OP(x21, SPE_ASM_DETAIL_GPR_FOLD_x20(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x22(OP, ...) OP(x22, SPE_ASM_DETAIL_GPR_FOLD_x21(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x23(OP, ...) OP(x23, SPE_ASM_DETAIL_GPR_FOLD_x22(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x24(OP, ...) OP(x24, SPE_ASM_DETAIL_GPR_FOLD_x23(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x25(OP, ...) OP(x25, SPE_ASM_DETAIL_GPR_FOLD_x24(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x26(OP, ...) OP(x26, SPE_ASM_DETAIL_GPR_FOLD_x25(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x27(OP, ...) OP(x27, SPE_ASM_DETAIL_GPR_FOLD_x26(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x28(OP, ...) OP(x28, SPE_ASM_DETAIL_GPR_FOLD_x27(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x29(OP, ...) OP(x29, SPE_ASM_DETAIL_GPR_FOLD_x28(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x30(OP, ...) OP(x30, SPE_ASM_DETAIL_GPR_FOLD_x29(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_GPR_FOLD_x31(OP, ...) OP(x31, SPE_ASM_DETAIL_GPR_FOLD_x30(OP, __VA_ARGS__))

// Build x0..LAST, then drop one leading slot per register before FIRST.
#define SPE_ASM_DETAIL_GPR_APPEND_SLOT(R, SLOTS) SLOTS, (, R)
#define SPE_ASM_DETAIL_GPR_TAIL(FIRST, ...) __VA_ARGS__
#define SPE_ASM_DETAIL_GPR_SKIP_SLOT(R, SLOTS) SPE_ASM_DETAIL_GPR_TAIL(SLOTS)
#define SPE_ASM_DETAIL_GPR_RANGE(FIRST, LAST) \
    SPE_ASM_DETAIL_GPR_FOLD_##FIRST(SPE_ASM_DETAIL_GPR_SKIP_SLOT, \
        SPE_ASM_DETAIL_GPR_FOLD_##LAST(SPE_ASM_DETAIL_GPR_APPEND_SLOT, (, x0)))

// A group starts at FIRST, so even an unaligned range uses the requested stride.
#define SPE_ASM_DETAIL_GPR_STRIDE_1(A, B, C, D, E, F, G, H) \
    SPE_ASM_DETAIL_GPR_ARGS A SPE_ASM_DETAIL_GPR_ARGS B SPE_ASM_DETAIL_GPR_ARGS C SPE_ASM_DETAIL_GPR_ARGS D \
    SPE_ASM_DETAIL_GPR_ARGS E SPE_ASM_DETAIL_GPR_ARGS F SPE_ASM_DETAIL_GPR_ARGS G SPE_ASM_DETAIL_GPR_ARGS H
#define SPE_ASM_DETAIL_GPR_STRIDE_2(A, B, C, D, E, F, G, H) \
    SPE_ASM_DETAIL_GPR_ARGS A SPE_ASM_DETAIL_GPR_ARGS C SPE_ASM_DETAIL_GPR_ARGS E SPE_ASM_DETAIL_GPR_ARGS G
#define SPE_ASM_DETAIL_GPR_STRIDE_4(A, B, C, D, E, F, G, H) SPE_ASM_DETAIL_GPR_ARGS A SPE_ASM_DETAIL_GPR_ARGS E
#define SPE_ASM_DETAIL_GPR_STRIDE_8(A, B, C, D, E, F, G, H) SPE_ASM_DETAIL_GPR_ARGS A
#define SPE_ASM_DETAIL_GPR_EMPTY8 (), (), (), (), (), (), (), ()
// Pad short ranges with empty slots so the same stride selector can sample four groups of eight.
// YIELD emits FIRST directly. Leave its slot empty to preserve the stride for later registers.
#define SPE_ASM_DETAIL_GPR_SELECT(OP, ...) SPE_ASM_DETAIL_GPR_SELECT_I(OP, __VA_ARGS__)
#define SPE_ASM_DETAIL_GPR_SELECT_I(OP, \
    A0, A1, A2, A3, A4, A5, A6, A7, B0, B1, B2, B3, B4, B5, B6, B7, \
    C0, C1, C2, C3, C4, C5, C6, C7, D0, D1, D2, D3, D4, D5, D6, D7, ...) \
    OP((), A1, A2, A3, A4, A5, A6, A7) OP(B0, B1, B2, B3, B4, B5, B6, B7) \
    OP(C0, C1, C2, C3, C4, C5, C6, C7) OP(D0, D1, D2, D3, D4, D5, D6, D7)
#define SPE_ASM_DETAIL_GPR_YIELD(FIRST, LAST, STEP) \
    FIRST SPE_ASM_DETAIL_GPR_SELECT(SPE_ASM_DETAIL_GPR_STRIDE_##STEP, SPE_ASM_DETAIL_GPR_RANGE(FIRST, LAST), \
        SPE_ASM_DETAIL_GPR_EMPTY8, SPE_ASM_DETAIL_GPR_EMPTY8, SPE_ASM_DETAIL_GPR_EMPTY8, SPE_ASM_DETAIL_GPR_EMPTY8)

// Floating-point register lists (f0..f31).
#define SPE_ASM_DETAIL_FPR_ARGS(...) __VA_ARGS__
#define SPE_ASM_DETAIL_FPR_SECOND(A, B, ...) B

// The four step selectors return YIELD. For an explicit list, ARGS passes the registers through.
#define SPE_ASM_DETAIL_FPR_MODE_I(...) SPE_ASM_DETAIL_FPR_SECOND(__VA_ARGS__, SPE_ASM_DETAIL_FPR_ARGS, unused)
#define SPE_ASM_DETAIL_FPR_SELECT_MODE(FIRST, SECOND, THIRD, ...) \
    SPE_ASM_DETAIL_FPR_MODE_I(SPE_ASM_DETAIL_FPR_STRIDE_##THIRD((, SPE_ASM_DETAIL_FPR_YIELD,), (), (), (), (), (), (), ()))

// List mode accepts f registers and floating-point ABI names, preserving their order and repetitions.
// Range mode uses ascending f0..f31 endpoints and a step of 1, 2, 4 or 8.
// SPE_ASM_FPR(fa0, ft0, fa0) -> fa0, ft0, fa0.  SPE_ASM_FPR(f10, f14, 2) -> f10, f12, f14.
#define SPE_ASM_FPR(...) SPE_ASM_DETAIL_FPR_SELECT_MODE(__VA_ARGS__, f0, f0, f0)(__VA_ARGS__)

// FOLD_fN applies OP once for each register from f1 through fN. f0 returns the initial slots.
#define SPE_ASM_DETAIL_FPR_FOLD_f0(OP, ...) __VA_ARGS__
#define SPE_ASM_DETAIL_FPR_FOLD_f1(OP, ...) OP(f1, SPE_ASM_DETAIL_FPR_FOLD_f0(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f2(OP, ...) OP(f2, SPE_ASM_DETAIL_FPR_FOLD_f1(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f3(OP, ...) OP(f3, SPE_ASM_DETAIL_FPR_FOLD_f2(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f4(OP, ...) OP(f4, SPE_ASM_DETAIL_FPR_FOLD_f3(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f5(OP, ...) OP(f5, SPE_ASM_DETAIL_FPR_FOLD_f4(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f6(OP, ...) OP(f6, SPE_ASM_DETAIL_FPR_FOLD_f5(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f7(OP, ...) OP(f7, SPE_ASM_DETAIL_FPR_FOLD_f6(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f8(OP, ...) OP(f8, SPE_ASM_DETAIL_FPR_FOLD_f7(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f9(OP, ...) OP(f9, SPE_ASM_DETAIL_FPR_FOLD_f8(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f10(OP, ...) OP(f10, SPE_ASM_DETAIL_FPR_FOLD_f9(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f11(OP, ...) OP(f11, SPE_ASM_DETAIL_FPR_FOLD_f10(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f12(OP, ...) OP(f12, SPE_ASM_DETAIL_FPR_FOLD_f11(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f13(OP, ...) OP(f13, SPE_ASM_DETAIL_FPR_FOLD_f12(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f14(OP, ...) OP(f14, SPE_ASM_DETAIL_FPR_FOLD_f13(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f15(OP, ...) OP(f15, SPE_ASM_DETAIL_FPR_FOLD_f14(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f16(OP, ...) OP(f16, SPE_ASM_DETAIL_FPR_FOLD_f15(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f17(OP, ...) OP(f17, SPE_ASM_DETAIL_FPR_FOLD_f16(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f18(OP, ...) OP(f18, SPE_ASM_DETAIL_FPR_FOLD_f17(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f19(OP, ...) OP(f19, SPE_ASM_DETAIL_FPR_FOLD_f18(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f20(OP, ...) OP(f20, SPE_ASM_DETAIL_FPR_FOLD_f19(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f21(OP, ...) OP(f21, SPE_ASM_DETAIL_FPR_FOLD_f20(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f22(OP, ...) OP(f22, SPE_ASM_DETAIL_FPR_FOLD_f21(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f23(OP, ...) OP(f23, SPE_ASM_DETAIL_FPR_FOLD_f22(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f24(OP, ...) OP(f24, SPE_ASM_DETAIL_FPR_FOLD_f23(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f25(OP, ...) OP(f25, SPE_ASM_DETAIL_FPR_FOLD_f24(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f26(OP, ...) OP(f26, SPE_ASM_DETAIL_FPR_FOLD_f25(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f27(OP, ...) OP(f27, SPE_ASM_DETAIL_FPR_FOLD_f26(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f28(OP, ...) OP(f28, SPE_ASM_DETAIL_FPR_FOLD_f27(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f29(OP, ...) OP(f29, SPE_ASM_DETAIL_FPR_FOLD_f28(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f30(OP, ...) OP(f30, SPE_ASM_DETAIL_FPR_FOLD_f29(OP, __VA_ARGS__))
#define SPE_ASM_DETAIL_FPR_FOLD_f31(OP, ...) OP(f31, SPE_ASM_DETAIL_FPR_FOLD_f30(OP, __VA_ARGS__))

// Build f0..LAST, then drop one leading slot per register before FIRST.
#define SPE_ASM_DETAIL_FPR_APPEND_SLOT(R, SLOTS) SLOTS, (, R)
#define SPE_ASM_DETAIL_FPR_TAIL(FIRST, ...) __VA_ARGS__
#define SPE_ASM_DETAIL_FPR_SKIP_SLOT(R, SLOTS) SPE_ASM_DETAIL_FPR_TAIL(SLOTS)
#define SPE_ASM_DETAIL_FPR_RANGE(FIRST, LAST) \
    SPE_ASM_DETAIL_FPR_FOLD_##FIRST(SPE_ASM_DETAIL_FPR_SKIP_SLOT, \
        SPE_ASM_DETAIL_FPR_FOLD_##LAST(SPE_ASM_DETAIL_FPR_APPEND_SLOT, (, f0)))

// A group starts at FIRST, so even an unaligned range uses the requested stride.
#define SPE_ASM_DETAIL_FPR_STRIDE_1(A, B, C, D, E, F, G, H) \
    SPE_ASM_DETAIL_FPR_ARGS A SPE_ASM_DETAIL_FPR_ARGS B SPE_ASM_DETAIL_FPR_ARGS C SPE_ASM_DETAIL_FPR_ARGS D \
    SPE_ASM_DETAIL_FPR_ARGS E SPE_ASM_DETAIL_FPR_ARGS F SPE_ASM_DETAIL_FPR_ARGS G SPE_ASM_DETAIL_FPR_ARGS H
#define SPE_ASM_DETAIL_FPR_STRIDE_2(A, B, C, D, E, F, G, H) \
    SPE_ASM_DETAIL_FPR_ARGS A SPE_ASM_DETAIL_FPR_ARGS C SPE_ASM_DETAIL_FPR_ARGS E SPE_ASM_DETAIL_FPR_ARGS G
#define SPE_ASM_DETAIL_FPR_STRIDE_4(A, B, C, D, E, F, G, H) SPE_ASM_DETAIL_FPR_ARGS A SPE_ASM_DETAIL_FPR_ARGS E
#define SPE_ASM_DETAIL_FPR_STRIDE_8(A, B, C, D, E, F, G, H) SPE_ASM_DETAIL_FPR_ARGS A
#define SPE_ASM_DETAIL_FPR_EMPTY8 (), (), (), (), (), (), (), ()
// Pad short ranges with empty slots so the same stride selector can sample four groups of eight.
// YIELD emits FIRST directly. Leave its slot empty to preserve the stride for later registers.
#define SPE_ASM_DETAIL_FPR_SELECT(OP, ...) SPE_ASM_DETAIL_FPR_SELECT_I(OP, __VA_ARGS__)
#define SPE_ASM_DETAIL_FPR_SELECT_I(OP, \
    A0, A1, A2, A3, A4, A5, A6, A7, B0, B1, B2, B3, B4, B5, B6, B7, \
    C0, C1, C2, C3, C4, C5, C6, C7, D0, D1, D2, D3, D4, D5, D6, D7, ...) \
    OP((), A1, A2, A3, A4, A5, A6, A7) OP(B0, B1, B2, B3, B4, B5, B6, B7) \
    OP(C0, C1, C2, C3, C4, C5, C6, C7) OP(D0, D1, D2, D3, D4, D5, D6, D7)
#define SPE_ASM_DETAIL_FPR_YIELD(FIRST, LAST, STEP) \
    FIRST SPE_ASM_DETAIL_FPR_SELECT(SPE_ASM_DETAIL_FPR_STRIDE_##STEP, SPE_ASM_DETAIL_FPR_RANGE(FIRST, LAST), \
        SPE_ASM_DETAIL_FPR_EMPTY8, SPE_ASM_DETAIL_FPR_EMPTY8, SPE_ASM_DETAIL_FPR_EMPTY8, SPE_ASM_DETAIL_FPR_EMPTY8)

// Combine from the right so each binary operation receives an original list
// on the left. Keep the intermediate tuples together as one parenthesized list.
#define SPE_ASM_DETAIL_LISTS(OP, ...) \
    SPE_ASM_DETAIL_LISTS_PICK(__VA_ARGS__, 8, 7, 6, 5, 4, 3, 2, unused)(OP, __VA_ARGS__)
#define SPE_ASM_DETAIL_LISTS_PICK(A, B, C, D, E, F, G, H, N, ...) SPE_ASM_DETAIL_LISTS_##N
#define SPE_ASM_DETAIL_LISTS_2(OP, ...) OP(__VA_ARGS__)
#define SPE_ASM_DETAIL_LISTS_3(OP, A, ...) OP(A, (SPE_ASM_DETAIL_LISTS_2(OP, __VA_ARGS__)))
#define SPE_ASM_DETAIL_LISTS_4(OP, A, ...) OP(A, (SPE_ASM_DETAIL_LISTS_3(OP, __VA_ARGS__)))
#define SPE_ASM_DETAIL_LISTS_5(OP, A, ...) OP(A, (SPE_ASM_DETAIL_LISTS_4(OP, __VA_ARGS__)))
#define SPE_ASM_DETAIL_LISTS_6(OP, A, ...) OP(A, (SPE_ASM_DETAIL_LISTS_5(OP, __VA_ARGS__)))
#define SPE_ASM_DETAIL_LISTS_7(OP, A, ...) OP(A, (SPE_ASM_DETAIL_LISTS_6(OP, __VA_ARGS__)))
#define SPE_ASM_DETAIL_LISTS_8(OP, A, ...) OP(A, (SPE_ASM_DETAIL_LISTS_7(OP, __VA_ARGS__)))

#define SPE_ASM_DETAIL_LIST_EMPTY(...)
#define SPE_ASM_DETAIL_LIST_APPEND(...) , __VA_ARGS__

// Select OP for a register or tuple, and EMPTY for a padding slot.
#define SPE_ASM_DETAIL_LIST_IF_ITEM(OP, X, ...) \
    SPE_ASM_DETAIL_LIST_SELECT(SPE_ASM_DETAIL_LIST_PROBE X (OP,)(SPE_ASM_DETAIL_LIST_EMPTY), OP, unused)
#define SPE_ASM_DETAIL_LIST_SELECT(...) SPE_ASM_DETAIL_LIST_SECOND(__VA_ARGS__)
#define SPE_ASM_DETAIL_LIST_SECOND(A, B, ...) B
#define SPE_ASM_DETAIL_LIST_PROBE(...) SPE_ASM_DETAIL_LIST_APPEND

// Inspect only the first argument so a bare generator keeps its commas when flattening.
#define SPE_ASM_DETAIL_LIST_UNPACK(...) __VA_ARGS__
#define SPE_ASM_DETAIL_LIST_IF_PAREN(YES, NO, FIRST, ...) \
    SPE_ASM_DETAIL_LIST_SELECT(SPE_ASM_DETAIL_LIST_PROBE FIRST (YES), NO, unused)
#define SPE_ASM_DETAIL_LIST_FLAT(...) \
    SPE_ASM_DETAIL_LIST_IF_PAREN(SPE_ASM_DETAIL_LIST_UNPACK, , __VA_ARGS__, unused)__VA_ARGS__

// Pad the final block of eight and retain a variadic argument for C11 and C++17.
#define SPE_ASM_DETAIL_LIST_PAD(...) __VA_ARGS__, , , , , , , , , unused
// Emit one flat tuple per occupied slot. SEP inserts a comma after the first tuple.
#define SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B) \
    SPE_ASM_DETAIL_LIST_IF_ITEM(SPE_ASM_DETAIL_LIST_UNPACK, B, unused)( \
        SEP() (SPE_ASM_DETAIL_LIST_FLAT(A), SPE_ASM_DETAIL_LIST_FLAT(B)))

// Delay the next row or block until the active macro can expand again.
#define SPE_ASM_DETAIL_LIST_DEFER(F) F SPE_ASM_DETAIL_LIST_EMPTY()

// ZIP joins 2..8 equal-length lists of up to 32 registers or tuples by position.
// SPE_ASM_ZIP((a, b), (x, y), (z, w)) -> (a, x, z), (b, y, w).
// SPE_ASM_ZIP((a, b), ((x, y), (z, w))) -> (a, x, y), (b, z, w).
#define SPE_ASM_ZIP(...) SPE_ASM_DETAIL_LISTS(SPE_ASM_DETAIL_ZIP_PAIR, __VA_ARGS__)
#define SPE_ASM_DETAIL_ZIP_PAIR(LEFT, RIGHT) \
    SPE_ASM_DETAIL_SCAN_4(SPE_ASM_DETAIL_ZIP_WALK(SPE_ASM_DETAIL_LIST_EMPTY, \
        (SPE_ASM_DETAIL_LIST_PAD LEFT), SPE_ASM_DETAIL_LIST_PAD RIGHT))
#define SPE_ASM_DETAIL_ZIP_BLOCK(A, B, C, D, E, F, G, H, ...) A, B, C, D, E, F, G, H, (__VA_ARGS__)
#define SPE_ASM_DETAIL_ZIP_WALK(FIRST_SEP, L, ...) \
    SPE_ASM_DETAIL_LIST_IF_ITEM(SPE_ASM_DETAIL_ZIP_APPLY_BLOCK, __VA_ARGS__)( \
        FIRST_SEP, SPE_ASM_DETAIL_ZIP_BLOCK L, __VA_ARGS__)
#define SPE_ASM_DETAIL_ZIP_APPLY_BLOCK(...) SPE_ASM_DETAIL_ZIP_VISIT_8(SPE_ASM_DETAIL_LIST_APPEND, __VA_ARGS__)
#define SPE_ASM_DETAIL_ZIP_VISIT_8(SEP, FIRST_SEP, \
    A0, A1, A2, A3, A4, A5, A6, A7, L, B0, B1, B2, B3, B4, B5, B6, B7, ...) \
    SPE_ASM_DETAIL_LIST_ITEM(FIRST_SEP, A0, B0) SPE_ASM_DETAIL_LIST_ITEM(SEP, A1, B1) \
    SPE_ASM_DETAIL_LIST_ITEM(SEP, A2, B2) SPE_ASM_DETAIL_LIST_ITEM(SEP, A3, B3) \
    SPE_ASM_DETAIL_LIST_ITEM(SEP, A4, B4) SPE_ASM_DETAIL_LIST_ITEM(SEP, A5, B5) \
    SPE_ASM_DETAIL_LIST_ITEM(SEP, A6, B6) SPE_ASM_DETAIL_LIST_ITEM(SEP, A7, B7) \
    SPE_ASM_DETAIL_LIST_DEFER(SPE_ASM_DETAIL_ZIP_NEXT_BLOCK)()(SEP, L, __VA_ARGS__)
#define SPE_ASM_DETAIL_ZIP_NEXT_BLOCK() SPE_ASM_DETAIL_ZIP_WALK

// PRODUCT joins 2..8 lists, with the last list varying fastest. An empty list yields no tuples.
// SPE_ASM_PRODUCT((a, b), (x, y), (0)) -> (a, x, 0), (a, y, 0), (b, x, 0), (b, y, 0).
// Two inputs may also be bare generators: SPE_ASM_PRODUCT(SPE_ASM_VPR(v0, v2, 2), SPE_ASM_GPR(x0)).
// For more inputs, enclose each list in parentheses to preserve its boundaries.
#define SPE_ASM_PRODUCT(LEFT, ...) \
    SPE_ASM_DETAIL_LIST_IF_PAREN(SPE_ASM_DETAIL_LISTS, SPE_ASM_DETAIL_LISTS_2, __VA_ARGS__, unused)( \
        SPE_ASM_DETAIL_PRODUCT_PAIR, (SPE_ASM_DETAIL_LIST_FLAT(LEFT)), __VA_ARGS__)
// A bare second generator expands to a single comma-separated register list.
#define SPE_ASM_DETAIL_PRODUCT_PAIR(LEFT, ...) \
    SPE_ASM_DETAIL_SCAN_64(SPE_ASM_DETAIL_SCAN_64(SPE_ASM_DETAIL_PRODUCT_ROWS( \
        SPE_ASM_DETAIL_LIST_EMPTY, (SPE_ASM_DETAIL_LIST_FLAT(__VA_ARGS__)), SPE_ASM_DETAIL_LIST_PAD LEFT)))

// Consume one left register per row. Keep R intact so each row starts at its first register.
#define SPE_ASM_DETAIL_PRODUCT_ROWS(FIRST_SEP, R, ...) \
    SPE_ASM_DETAIL_LIST_IF_ITEM(SPE_ASM_DETAIL_PRODUCT_ROW, __VA_ARGS__)( \
        FIRST_SEP, R, __VA_ARGS__)
#define SPE_ASM_DETAIL_PRODUCT_ROW(FIRST_SEP, R, A, ...) \
    SPE_ASM_DETAIL_PRODUCT_COLUMNS(FIRST_SEP, A, SPE_ASM_DETAIL_LIST_PAD R) \
    SPE_ASM_DETAIL_LIST_DEFER(SPE_ASM_DETAIL_PRODUCT_NEXT_ROW)()( \
        SPE_ASM_DETAIL_LIST_APPEND, R, __VA_ARGS__)
#define SPE_ASM_DETAIL_PRODUCT_NEXT_ROW() SPE_ASM_DETAIL_PRODUCT_ROWS

// Hold A fixed while emitting eight columns at a time. The empty padding emits nothing.
#define SPE_ASM_DETAIL_PRODUCT_COLUMNS(FIRST_SEP, A, ...) \
    SPE_ASM_DETAIL_LIST_IF_ITEM(SPE_ASM_DETAIL_PRODUCT_VISIT_8, __VA_ARGS__)( \
        SPE_ASM_DETAIL_LIST_APPEND, FIRST_SEP, A, __VA_ARGS__)
#define SPE_ASM_DETAIL_PRODUCT_VISIT_8(SEP, FIRST_SEP, A, B0, B1, B2, B3, B4, B5, B6, B7, ...) \
    SPE_ASM_DETAIL_LIST_ITEM(FIRST_SEP, A, B0) SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B1) \
    SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B2) SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B3) \
    SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B4) SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B5) \
    SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B6) SPE_ASM_DETAIL_LIST_ITEM(SEP, A, B7) \
    SPE_ASM_DETAIL_LIST_DEFER(SPE_ASM_DETAIL_PRODUCT_NEXT_BLOCK)()(SEP, A, __VA_ARGS__)
#define SPE_ASM_DETAIL_PRODUCT_NEXT_BLOCK() SPE_ASM_DETAIL_PRODUCT_COLUMNS

// Rescan deferred calls in ZIP, PRODUCT and FOR_EACH.
#define SPE_ASM_DETAIL_SCAN_1(...) __VA_ARGS__
#define SPE_ASM_DETAIL_SCAN_4(...) \
    SPE_ASM_DETAIL_SCAN_1(SPE_ASM_DETAIL_SCAN_1( \
        SPE_ASM_DETAIL_SCAN_1(SPE_ASM_DETAIL_SCAN_1(__VA_ARGS__))))
#define SPE_ASM_DETAIL_SCAN_16(...) \
    SPE_ASM_DETAIL_SCAN_4(SPE_ASM_DETAIL_SCAN_4( \
        SPE_ASM_DETAIL_SCAN_4(SPE_ASM_DETAIL_SCAN_4(__VA_ARGS__))))
#define SPE_ASM_DETAIL_SCAN_64(...) \
    SPE_ASM_DETAIL_SCAN_16(SPE_ASM_DETAIL_SCAN_16( \
        SPE_ASM_DETAIL_SCAN_16(SPE_ASM_DETAIL_SCAN_16(__VA_ARGS__))))

// Concatenate the strings from OP for each operand tuple in order.
// Two passes of 64 blocks cover all 32 x 32 tuples from PRODUCT.
#define SPE_ASM_DETAIL_FOR_EACH(OP, ...) \
    SPE_ASM_DETAIL_EACH_RUN(OP, SPE_ASM_DETAIL_EACH_ITEM, SPE_ASM_DETAIL_EACH_END, __VA_ARGS__)
#define SPE_ASM_DETAIL_EACH_RUN(OP, ITEM, END, ...) \
    SPE_ASM_DETAIL_SCAN_64(SPE_ASM_DETAIL_SCAN_64( \
        SPE_ASM_DETAIL_EACH_BLOCK(OP, ITEM, __VA_ARGS__, END, END, END, END, END, END, END, END, unused)))

// For a tuple X, COMMA X moves OP X into the second argument. Empty slots emit nothing.
#define SPE_ASM_DETAIL_EACH_COMMA(...) ,
#define SPE_ASM_DETAIL_EACH_SELECT(...) SPE_ASM_DETAIL_EACH_SECOND(__VA_ARGS__, unused)
#define SPE_ASM_DETAIL_EACH_SECOND(A, B, ...) B
#define SPE_ASM_DETAIL_EACH_ITEM(OP, X) SPE_ASM_DETAIL_EACH_SELECT(SPE_ASM_DETAIL_EACH_COMMA X OP X, )

// Only END stops iteration. An empty ZIP or PRODUCT may precede more tuples.
#define SPE_ASM_DETAIL_EACH_END() , SPE_ASM_DETAIL_EACH_EMPTY,
#define SPE_ASM_DETAIL_EACH_EMPTY(...)
#define SPE_ASM_DETAIL_EACH_BLOCK(OP, ITEM, A, B, C, D, E, F, G, H, ...) \
    ITEM(OP, A) ITEM(OP, B) ITEM(OP, C) ITEM(OP, D) \
    ITEM(OP, E) ITEM(OP, F) ITEM(OP, G) ITEM(OP, H) \
    SPE_ASM_DETAIL_EACH_SELECT(H (), SPE_ASM_DETAIL_EACH_NEXT)(OP, ITEM, __VA_ARGS__)
#define SPE_ASM_DETAIL_EACH_NEXT(...) \
    SPE_ASM_DETAIL_EACH_DEFER SPE_ASM_DETAIL_EACH_EMPTY()()(__VA_ARGS__)
#define SPE_ASM_DETAIL_EACH_DEFER() SPE_ASM_DETAIL_EACH_BLOCK

// clang-format on
