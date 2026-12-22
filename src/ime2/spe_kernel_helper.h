// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_common_inner.h"
#include "spe_kernel_common_inner_v2.h"

#if defined(__clang__) && __clang_major__ == 21 && defined(__riscv_xsmtvdotii)
// Guard against duplicate macro definitions when full LTO combines files.
asm(R"(
.ifndef .Lspine_ime2_dot_compat
.set .Lspine_ime2_dot_compat, 1

// SpacemiT v1.2.4 Clang needs explicit fp16. Uppercase SMT bypasses LLVM's case-sensitive macros.
.irp op, vfwmadot, vfwmadot1, vfwmadot2
.macro smt.\op vd, vs1, vs2, fmt=fp16
    SMT.\op \vd, \vs1, \vs2, \fmt
.endm
.endr
.endif
)");
#endif

namespace mlir::speir::spekernel::ime2 {

GET_OP_DECL_IM2COL_PACK_2D;
GET_OP_DECL_PATCH_EMBEDDING_PACK_3D;
GET_OP_DECL_PATCH_EMBEDDING_PACK_3D_V2;
GET_OP_DECL_PACK;
GET_OP_DECL_PACK_DNN;
GET_OP_DECL_UNPACK;
GET_OP_DECL_PACK_SLIDE;
GET_OP_DECL_PACK_SLIDE_SHUFFLE;
GET_OP_DECL_SHUFFLE_PACK_X4;

GET_OP_DECL_DIRECT_CONV2D;
GET_OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL;

GET_OP_DECL_DIRECT_CONV1D_QUANTIZE_CHANNEL;

GET_OP_DECL_MMT4D;
GET_OP_DECL_MMT4D_QUANTIZE;
GET_OP_DECL_MMT4D_REPACK_QUANTIZE;
GET_OP_DECL_MMT4D_REPACK;

GET_OP_DECL_SPLIT;
GET_OP_DECL_CONCAT_QUANTIZE;
GET_OP_DECL_CONCAT;

GET_OP_DECL_PERMUTE;
GET_OP_DECL_PERMUTE_3D;

// V2 kernel factories.
GET_OP_DECL_MMT4D_V2;
GET_OP_DECL_MMT4D_QUANTIZE_V2;
GET_OP_DECL_MMT4D_ADD_V2;
GET_OP_DECL_MMT4D_ADD_QUANTIZE_V2;
GET_OP_DECL_PACK_V2;
GET_OP_DECL_PACK_SLIDE_V2;
GET_OP_DECL_IM2COL_PACK_2D_V2;

}  // namespace mlir::speir::spekernel::ime2
