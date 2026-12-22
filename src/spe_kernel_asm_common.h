// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_asm_operands.h"

// clang-format off

// Select one assembly string for a register name or assembler macro parameter.
// .exitm stops .irpc after the first character. The ABI name fp denotes x8.
#define SPE_ASM_DETAIL_DISPATCH_REG(REG, IF_VPR, IF_GPR, IF_FPR)                       \
    "  .irpc kind, " REG                                                    "\n\t"     \
    "    .ifc \\kind,v"                                                     "\n\t"     \
    "      " IF_VPR                                                         "\n\t"     \
    "      .exitm"                                                          "\n\t"     \
    "    .endif"                                                            "\n\t"     \
    "    .ifc \\kind,f"                                                     "\n\t"     \
    "      .ifnc " REG ",fp"                                                "\n\t"     \
    "        " IF_FPR                                                       "\n\t"     \
    "        .exitm"                                                        "\n\t"     \
    "      .endif"                                                          "\n\t"     \
    "    .endif"                                                            "\n\t"     \
    "    " IF_GPR                                                           "\n\t"     \
    "    .exitm"                                                            "\n\t"     \
    "  .endr"                                                               "\n\t"

// Emit one instruction per (dst, src) pair, choosing the mnemonic by source register class.
#define SPE_ASM_DETAIL_REG_OP2(VPR_OP, GPR_OP, FPR_OP, ...)                            \
    ".macro spe_asm_op2 dst, src"                                           "\n\t"     \
    SPE_ASM_DETAIL_DISPATCH_REG("\\src",                                               \
                                VPR_OP " \\dst, \\src",                                \
                                GPR_OP " \\dst, \\src",                                \
                                FPR_OP " \\dst, \\src")                                \
    ".endm"                                                                 "\n\t"     \
    SPE_ASM_DETAIL_FOR_EACH(SPE_ASM_DETAIL_OP2_INSN, __VA_ARGS__)                      \
    ".purgem spe_asm_op2"                                                   "\n\t"
#define SPE_ASM_DETAIL_OP2_INSN(DST, SRC) "spe_asm_op2 " #DST ", " #SRC     "\n\t"

// Move each source to its vector destination in order. The caller sets vl and vtype,
// supplies LMUL group starts, and declares clobbers.
// SPE_ASM_MV(SPE_ASM_PRODUCT(SPE_ASM_VPR(v0, v6, 2), SPE_ASM_GPR(x0)))
// SPE_ASM_MV(SPE_ASM_ZIP((v0, v2, v4), (v8, a0, fa0)))
#define SPE_ASM_MV(...)                                                                \
    SPE_ASM_DETAIL_REG_OP2("vmv.v.v", "vmv.v.x", "vfmv.v.f", __VA_ARGS__)

// Move between a GPR or FPR and element 0 of a vector register.
// SPE_ASM_MV_S((v0, a0), (fa0, v2)) emits vmv.s.x v0, a0 and vfmv.f.s fa0, v2.
// For a vector source, the destination selects the integer or floating-point move.
#define SPE_ASM_MV_S(...)                                                              \
    ".macro spe_asm_mv_from_v dst, src"                                     "\n\t"     \
    SPE_ASM_DETAIL_DISPATCH_REG("\\dst",                                               \
                                ".error \"SPE_ASM_MV_S requires a scalar register\"",  \
                                "vmv.x.s \\dst, \\src",                                \
                                "vfmv.f.s \\dst, \\src")                               \
    ".endm"                                                                 "\n\t"     \
    SPE_ASM_DETAIL_REG_OP2("spe_asm_mv_from_v", "vmv.s.x", "vfmv.s.f", __VA_ARGS__)    \
    ".purgem spe_asm_mv_from_v"                                             "\n\t"

// SPE_ASM_CVT([MASK,] [MODE,] DST_TYPE, SRC_TYPE, (VD, VS2[, EXTRA]), ...)
// EXTRA is a shift for SAT or a temporary register for multi-step truncation.
// Use the narrower SEW except for vsext/vzext, where SEW is the destination width.
// The caller sets VL, vtype, frm and vxrm, and supplies legal register groups.
// For multi-step truncation see the fractional LMUL requirements below.
// SPE_ASM_CVT(f32, i32, (v16, v16), (v17, v17))
// SPE_ASM_CVT(RTZ, i16, f32, SPE_ASM_ZIP((v4, v6), (v8, v12)))
// SPE_ASM_CVT(EXT, i16, i8, (v16, v8))  // vsext.vf2 instead of vwcvt.x.x.v
// SPE_ASM_CVT(MASK, SAT, i8, i16, (v8, v16), (v9, v18, 3))
#define SPE_ASM_CVT(...) SPE_ASM_DETAIL_CVT_HEAD(__VA_ARGS__)(__VA_ARGS__)

// Only the first two tokens can be attributes. MASK can precede or follow one mode.
#define SPE_ASM_DETAIL_CVT_HEAD(A, B, ...)                                             \
    SPE_ASM_DETAIL_CVT_PICK(SPE_ASM_DETAIL_CVT_TAG(A), SPE_ASM_DETAIL_CVT_TAG(B))
#define SPE_ASM_DETAIL_CVT_TAG(X) SPE_ASM_DETAIL_EACH_SELECT(SPE_ASM_DETAIL_CVT_TAG_##X, TYPE)
#define SPE_ASM_DETAIL_CVT_TAG_MASK , MASK
#define SPE_ASM_DETAIL_CVT_TAG_EXT  , MODE
#define SPE_ASM_DETAIL_CVT_TAG_SAT  , MODE
#define SPE_ASM_DETAIL_CVT_TAG_RTZ  , MODE
#define SPE_ASM_DETAIL_CVT_TAG_ROD  , MODE
#define SPE_ASM_DETAIL_CVT_PICK(A, B) SPE_ASM_DETAIL_CVT_PICK_I(A, B)
#define SPE_ASM_DETAIL_CVT_PICK_I(A, B) SPE_ASM_DETAIL_CVT_##A##_##B
#define SPE_ASM_DETAIL_CVT_TYPE_TYPE(...)         SPE_ASM_DETAIL_CVT_APPLY(PLAIN, ALL, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_MODE_TYPE(M, ...)      SPE_ASM_DETAIL_CVT_APPLY(M, ALL, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_MASK_TYPE(_, ...)      SPE_ASM_DETAIL_CVT_APPLY(PLAIN, MASK, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_MASK_MODE(_, M, ...)   SPE_ASM_DETAIL_CVT_APPLY(M, MASK, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_MODE_MASK(M, _, ...)   SPE_ASM_DETAIL_CVT_APPLY(M, MASK, __VA_ARGS__)

#define SPE_ASM_DETAIL_CVT_APPLY(M, P, D, S, ...)                                      \
    SPE_ASM_DETAIL_CVT_ROW(M, P, (__VA_ARGS__),                                        \
        SPE_ASM_DETAIL_CVT_PICK(SPE_ASM_DETAIL_CVT_TYPE(D), SPE_ASM_DETAIL_CVT_TYPE(S)))

// Accept upper-case type names locally without defining global register or type aliases.
#define SPE_ASM_DETAIL_CVT_TYPE(T) SPE_ASM_DETAIL_EACH_SELECT(SPE_ASM_DETAIL_CVT_TYPE_##T, T)
#define SPE_ASM_DETAIL_CVT_TYPE_I8   , i8
#define SPE_ASM_DETAIL_CVT_TYPE_I16  , i16
#define SPE_ASM_DETAIL_CVT_TYPE_I32  , i32
#define SPE_ASM_DETAIL_CVT_TYPE_I64  , i64
#define SPE_ASM_DETAIL_CVT_TYPE_U8   , u8
#define SPE_ASM_DETAIL_CVT_TYPE_U16  , u16
#define SPE_ASM_DETAIL_CVT_TYPE_U32  , u32
#define SPE_ASM_DETAIL_CVT_TYPE_U64  , u64
#define SPE_ASM_DETAIL_CVT_TYPE_F16  , f16
#define SPE_ASM_DETAIL_CVT_TYPE_F32  , f32
#define SPE_ASM_DETAIL_CVT_TYPE_F64  , f64
#define SPE_ASM_DETAIL_CVT_TYPE_BF16 , bf16

// Each row holds BASE[, MODE, ALT]. PLAIN selects BASE, a matching MODE selects ALT.
// CHAIN supplies a formatter for multi-step truncation. Other modes are rejected.
#define SPE_ASM_DETAIL_CVT_ROW(M, P, PAIRS, ...)                                       \
    SPE_ASM_DETAIL_CVT_MATCH(M, P, PAIRS, __VA_ARGS__, NONE, _, _)
#define SPE_ASM_DETAIL_CVT_MATCH(M, P, PAIRS, BASE, MODE, ALT, ...)                    \
    SPE_ASM_DETAIL_CVT_##M##_##MODE(P, BASE, ALT, SPE_ASM_DETAIL_LIST_UNPACK PAIRS)
#define SPE_ASM_DETAIL_CVT_PLAIN_NONE(P, BASE, ALT, ...)                               \
    SPE_ASM_DETAIL_CVT_EMIT(BASE SPE_ASM_DETAIL_CVT_ARGS_##P, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_PLAIN_EXT SPE_ASM_DETAIL_CVT_PLAIN_NONE
#define SPE_ASM_DETAIL_CVT_PLAIN_RTZ SPE_ASM_DETAIL_CVT_PLAIN_NONE
#define SPE_ASM_DETAIL_CVT_PLAIN_ROD SPE_ASM_DETAIL_CVT_PLAIN_NONE
#define SPE_ASM_DETAIL_CVT_PLAIN_SAT SPE_ASM_DETAIL_CVT_PLAIN_NONE
#define SPE_ASM_DETAIL_CVT_EXT_EXT(P, BASE, ALT, ...)                                  \
    SPE_ASM_DETAIL_CVT_EMIT(ALT SPE_ASM_DETAIL_CVT_ARGS_##P, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_RTZ_RTZ SPE_ASM_DETAIL_CVT_EXT_EXT
#define SPE_ASM_DETAIL_CVT_ROD_ROD SPE_ASM_DETAIL_CVT_EXT_EXT
#define SPE_ASM_DETAIL_CVT_SAT_SAT(P, BASE, ALT, ...)                                  \
    SPE_ASM_DETAIL_CVT_CLIP(ALT, SPE_ASM_DETAIL_CVT_SUFFIX_##P, __VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_PLAIN_CHAIN(P, F, ALT, ...)                                 \
    SPE_ASM_DETAIL_CVT_EMIT(F SPE_ASM_DETAIL_CVT_TEMP_##P, __VA_ARGS__)

#define SPE_ASM_DETAIL_CVT_ARGS_ALL(VD, VS2)  " " #VD ", " #VS2             "\n\t"
#define SPE_ASM_DETAIL_CVT_ARGS_MASK(VD, VS2) " " #VD ", " #VS2 ", v0.t"    "\n\t"
#define SPE_ASM_DETAIL_CVT_EMIT(OP, ...)                                               \
    "" SPE_ASM_DETAIL_EACH_RUN(OP, SPE_ASM_DETAIL_CVT_ITEM, SPE_ASM_DETAIL_EACH_END, __VA_ARGS__)
// Keep misplaced attributes visible to the compiler.
#define SPE_ASM_DETAIL_CVT_ITEM(OP, X)                                                 \
    SPE_ASM_DETAIL_EACH_SELECT(X (), SPE_ASM_DETAIL_LIST_UNPACK)(                      \
        SPE_ASM_DETAIL_LIST_IF_PAREN(OP, , X, unused) X)

// Truncate 4x or 8x from a single m1 source. Enter and leave with tu,mu and
// e8,mf4 (32->8), e16,mf4 (64->16) or e8,mf8 (64->8). Every step preserves VL.
// (VD, VS2) uses VD for intermediate values, including its tail. Supply a
// separate (VD, VS2, TMP) to preserve the tail. Masked calls require TMP.
#define SPE_ASM_DETAIL_CVT_i8_i32     SPE_ASM_DETAIL_CVT_32_8, CHAIN
#define SPE_ASM_DETAIL_CVT_u8_u32     SPE_ASM_DETAIL_CVT_32_8, CHAIN
#define SPE_ASM_DETAIL_CVT_i16_i64    SPE_ASM_DETAIL_CVT_64_16, CHAIN
#define SPE_ASM_DETAIL_CVT_u16_u64    SPE_ASM_DETAIL_CVT_64_16, CHAIN
#define SPE_ASM_DETAIL_CVT_i8_i64     SPE_ASM_DETAIL_CVT_64_8, CHAIN
#define SPE_ASM_DETAIL_CVT_u8_u64     SPE_ASM_DETAIL_CVT_64_8, CHAIN

// Normalize each tuple to (mask policy, destination, source, temporary).
#define SPE_ASM_DETAIL_CVT_TEMP_MASK(D, S, T) (MASK, D, S, T)
#define SPE_ASM_DETAIL_CVT_TEMP_ALL(...)                                               \
    SPE_ASM_DETAIL_CVT_TEMP_I(__VA_ARGS__, SPE_ASM_DETAIL_CVT_OUT,                     \
                              SPE_ASM_DETAIL_CVT_INPLACE, unused)(__VA_ARGS__)
#define SPE_ASM_DETAIL_CVT_TEMP_I(A, B, C, FN, ...) FN
#define SPE_ASM_DETAIL_CVT_INPLACE(D, S) (ALL, D, S, D)
#define SPE_ASM_DETAIL_CVT_OUT(D, S, T) (ALL, D, S, T)

#define SPE_ASM_DETAIL_CVT_STEP(P, VTYPE, D, S)                                        \
    "vsetvli zero, zero, " VTYPE ", tu, mu"                                 "\n\t"     \
    "vncvt.x.x.w" SPE_ASM_DETAIL_CVT_ARGS_##P(D, S)
#define SPE_ASM_DETAIL_CVT_32_8(P, D, S, T)                                            \
    SPE_ASM_DETAIL_CVT_STEP(P, "e16, mf2", T, S)                                       \
    SPE_ASM_DETAIL_CVT_STEP(P, "e8, mf4", D, T)
#define SPE_ASM_DETAIL_CVT_64_16(P, D, S, T)                                           \
    SPE_ASM_DETAIL_CVT_STEP(P, "e32, mf2", T, S)                                       \
    SPE_ASM_DETAIL_CVT_STEP(P, "e16, mf4", D, T)
#define SPE_ASM_DETAIL_CVT_64_8(P, D, S, T)                                            \
    SPE_ASM_DETAIL_CVT_STEP(P, "e32, mf2", T, S)                                       \
    SPE_ASM_DETAIL_CVT_STEP(P, "e16, mf4", T, T)                                       \
    SPE_ASM_DETAIL_CVT_STEP(P, "e8, mf8", D, T)

// SAT accepts (VD, VS2[, SHIFT]). Resolve the shift after inline operands such
// as %[shift] have been substituted. vN selects .wv, a digit .wi, otherwise .wx.
#define SPE_ASM_DETAIL_CVT_SUFFIX_ALL  ""
#define SPE_ASM_DETAIL_CVT_SUFFIX_MASK ", v0.t"
#define SPE_ASM_DETAIL_CVT_CLIP(OP, MASK, ...)                                         \
    ".macro spe_asm_clip vd, vs, shift=0"                                   "\n\t"     \
    "  .irpc c, \\shift"                                                    "\n\t"     \
    "    .ifc \\c,v"                                                        "\n\t"     \
    "      " OP ".wv \\vd, \\vs, \\shift" MASK                              "\n\t"     \
    "      .exitm"                                                          "\n\t"     \
    "    .endif"                                                            "\n\t"     \
    "    .irp n,0,1,2,3,4,5,6,7,8,9,reg"                                    "\n\t"     \
    "      .ifc \\n,reg"                                                    "\n\t"     \
    "        " OP ".wx \\vd, \\vs, \\shift" MASK                            "\n\t"     \
    "      .else"                                                           "\n\t"     \
    "        .ifc \\c,\\n"                                                  "\n\t"     \
    "          " OP ".wi \\vd, \\vs, \\shift" MASK                          "\n\t"     \
    "          .exitm"                                                      "\n\t"     \
    "        .endif"                                                        "\n\t"     \
    "      .endif"                                                          "\n\t"     \
    "    .endr"                                                             "\n\t"     \
    "    .exitm"                                                            "\n\t"     \
    "  .endr"                                                               "\n\t"     \
    ".endm"                                                                 "\n\t"     \
    SPE_ASM_DETAIL_CVT_EMIT(SPE_ASM_DETAIL_CVT_CLIP_ARGS, __VA_ARGS__)                 \
    ".purgem spe_asm_clip"                                                  "\n\t"
#define SPE_ASM_DETAIL_CVT_CLIP_ARGS(...) "spe_asm_clip " #__VA_ARGS__      "\n\t"

// Narrow by truncation. Signed and unsigned sources have the same low bits.
#define SPE_ASM_DETAIL_CVT_i8_i16     "vncvt.x.x.w",      SAT, "vnclip"
#define SPE_ASM_DETAIL_CVT_i16_i32    "vncvt.x.x.w",      SAT, "vnclip"
#define SPE_ASM_DETAIL_CVT_i32_i64    "vncvt.x.x.w",      SAT, "vnclip"
#define SPE_ASM_DETAIL_CVT_u8_u16     "vncvt.x.x.w",      SAT, "vnclipu"
#define SPE_ASM_DETAIL_CVT_u16_u32    "vncvt.x.x.w",      SAT, "vnclipu"
#define SPE_ASM_DETAIL_CVT_u32_u64    "vncvt.x.x.w",      SAT, "vnclipu"

// Zvfbfmin is required only at call sites that use these conversions.
#define SPE_ASM_DETAIL_CVT_bf16_f32   "vfncvtbf16.f.f.w"
#define SPE_ASM_DETAIL_CVT_f32_bf16   "vfwcvtbf16.f.f.v"

// For 4x and 8x widening the extension instruction is the default.
#define SPE_ASM_DETAIL_CVT_DEFAULT_EXT(OP) OP, EXT, OP
#define SPE_ASM_DETAIL_CVT_i32_i8     SPE_ASM_DETAIL_CVT_DEFAULT_EXT("vsext.vf4")
#define SPE_ASM_DETAIL_CVT_i64_i16    SPE_ASM_DETAIL_CVT_DEFAULT_EXT("vsext.vf4")
#define SPE_ASM_DETAIL_CVT_i64_i8     SPE_ASM_DETAIL_CVT_DEFAULT_EXT("vsext.vf8")
#define SPE_ASM_DETAIL_CVT_u32_u8     SPE_ASM_DETAIL_CVT_DEFAULT_EXT("vzext.vf4")
#define SPE_ASM_DETAIL_CVT_u64_u16    SPE_ASM_DETAIL_CVT_DEFAULT_EXT("vzext.vf4")
#define SPE_ASM_DETAIL_CVT_u64_u8     SPE_ASM_DETAIL_CVT_DEFAULT_EXT("vzext.vf8")

// Same width.
#define SPE_ASM_DETAIL_CVT_f16_i16    "vfcvt.f.x.v"
#define SPE_ASM_DETAIL_CVT_f32_i32    "vfcvt.f.x.v"
#define SPE_ASM_DETAIL_CVT_f64_i64    "vfcvt.f.x.v"
#define SPE_ASM_DETAIL_CVT_f16_u16    "vfcvt.f.xu.v"
#define SPE_ASM_DETAIL_CVT_f32_u32    "vfcvt.f.xu.v"
#define SPE_ASM_DETAIL_CVT_f64_u64    "vfcvt.f.xu.v"
#define SPE_ASM_DETAIL_CVT_i16_f16    "vfcvt.x.f.v",      RTZ, "vfcvt.rtz.x.f.v"
#define SPE_ASM_DETAIL_CVT_i32_f32    "vfcvt.x.f.v",      RTZ, "vfcvt.rtz.x.f.v"
#define SPE_ASM_DETAIL_CVT_i64_f64    "vfcvt.x.f.v",      RTZ, "vfcvt.rtz.x.f.v"
#define SPE_ASM_DETAIL_CVT_u16_f16    "vfcvt.xu.f.v",     RTZ, "vfcvt.rtz.xu.f.v"
#define SPE_ASM_DETAIL_CVT_u32_f32    "vfcvt.xu.f.v",     RTZ, "vfcvt.rtz.xu.f.v"
#define SPE_ASM_DETAIL_CVT_u64_f64    "vfcvt.xu.f.v",     RTZ, "vfcvt.rtz.xu.f.v"

// Widen the source to twice SEW.
#define SPE_ASM_DETAIL_CVT_i16_i8     "vwcvt.x.x.v",      EXT, "vsext.vf2"
#define SPE_ASM_DETAIL_CVT_i32_i16    "vwcvt.x.x.v",      EXT, "vsext.vf2"
#define SPE_ASM_DETAIL_CVT_i64_i32    "vwcvt.x.x.v",      EXT, "vsext.vf2"
#define SPE_ASM_DETAIL_CVT_u16_u8     "vwcvtu.x.x.v",     EXT, "vzext.vf2"
#define SPE_ASM_DETAIL_CVT_u32_u16    "vwcvtu.x.x.v",     EXT, "vzext.vf2"
#define SPE_ASM_DETAIL_CVT_u64_u32    "vwcvtu.x.x.v",     EXT, "vzext.vf2"
#define SPE_ASM_DETAIL_CVT_f16_i8     "vfwcvt.f.x.v"
#define SPE_ASM_DETAIL_CVT_f32_i16    "vfwcvt.f.x.v"
#define SPE_ASM_DETAIL_CVT_f64_i32    "vfwcvt.f.x.v"
#define SPE_ASM_DETAIL_CVT_f16_u8     "vfwcvt.f.xu.v"
#define SPE_ASM_DETAIL_CVT_f32_u16    "vfwcvt.f.xu.v"
#define SPE_ASM_DETAIL_CVT_f64_u32    "vfwcvt.f.xu.v"
#define SPE_ASM_DETAIL_CVT_i32_f16    "vfwcvt.x.f.v",     RTZ, "vfwcvt.rtz.x.f.v"
#define SPE_ASM_DETAIL_CVT_i64_f32    "vfwcvt.x.f.v",     RTZ, "vfwcvt.rtz.x.f.v"
#define SPE_ASM_DETAIL_CVT_u32_f16    "vfwcvt.xu.f.v",    RTZ, "vfwcvt.rtz.xu.f.v"
#define SPE_ASM_DETAIL_CVT_u64_f32    "vfwcvt.xu.f.v",    RTZ, "vfwcvt.rtz.xu.f.v"
#define SPE_ASM_DETAIL_CVT_f32_f16    "vfwcvt.f.f.v"
#define SPE_ASM_DETAIL_CVT_f64_f32    "vfwcvt.f.f.v"

// Narrow a double-width source to SEW.
#define SPE_ASM_DETAIL_CVT_i8_f16     "vfncvt.x.f.w",     RTZ, "vfncvt.rtz.x.f.w"
#define SPE_ASM_DETAIL_CVT_i16_f32    "vfncvt.x.f.w",     RTZ, "vfncvt.rtz.x.f.w"
#define SPE_ASM_DETAIL_CVT_i32_f64    "vfncvt.x.f.w",     RTZ, "vfncvt.rtz.x.f.w"
#define SPE_ASM_DETAIL_CVT_u8_f16     "vfncvt.xu.f.w",    RTZ, "vfncvt.rtz.xu.f.w"
#define SPE_ASM_DETAIL_CVT_u16_f32    "vfncvt.xu.f.w",    RTZ, "vfncvt.rtz.xu.f.w"
#define SPE_ASM_DETAIL_CVT_u32_f64    "vfncvt.xu.f.w",    RTZ, "vfncvt.rtz.xu.f.w"
#define SPE_ASM_DETAIL_CVT_f16_i32    "vfncvt.f.x.w"
#define SPE_ASM_DETAIL_CVT_f32_i64    "vfncvt.f.x.w"
#define SPE_ASM_DETAIL_CVT_f16_u32    "vfncvt.f.xu.w"
#define SPE_ASM_DETAIL_CVT_f32_u64    "vfncvt.f.xu.w"
#define SPE_ASM_DETAIL_CVT_f16_f32    "vfncvt.f.f.w",     ROD, "vfncvt.rod.f.f.w"
#define SPE_ASM_DETAIL_CVT_f32_f64    "vfncvt.f.f.w",     ROD, "vfncvt.rod.f.f.w"

// clang-format on
