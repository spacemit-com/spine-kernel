// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_common_inner.h"
#include "spe_kernel_common_inner_v2.h"

#include <vector>

namespace mlir::speir::spekernel::ime1 {

GET_OP_DECL_DIRECT_CONV2D_QUANTIZE_CHANNEL;

GET_OP_DECL_MMT4D_QUANTIZE;

// V2 kernel factories.
GET_OP_DECL_MMT4D_QUANTIZE_V2;
GET_OP_DECL_MMT4D_ADD_QUANTIZE_V2;

}  // namespace mlir::speir::spekernel::ime1
