// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_memcpy_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

void spe_memcpy(void * dst, const void * src, int64_t size) {
    _spe_memcpy(dst, src, size);
}

spe_memcpy_function_def get_spe_memcpy_function(const uint64_t march) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        return spe_memcpy;
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
