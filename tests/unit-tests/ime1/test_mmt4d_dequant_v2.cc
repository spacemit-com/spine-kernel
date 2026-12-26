// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "mmt4d_dequant_v2_test.h"

namespace mlir::speir::spekernel::test {
namespace {

void CheckDequant(uint64_t march) {
    VerifyMmt4dDequantV2<float, 8, 16, 8, false>(march);
    VerifyMmt4dDequantV2<_spe_fp16_, 8, 16, 8, false>(march);
    VerifyMmt4dDequantV2<float, 8, 16, 8, true>(march);
    VerifyMmt4dDequantV2<_spe_fp16_, 8, 16, 8, true>(march);
}

TEST(Ime1Mmt4dDequantV2, Scalar) {
    CheckDequant(0);
}

#if defined(__riscv_vector)
TEST(Ime1Mmt4dDequantV2, Native) {
    if (__riscv_vlenb() != 32) {
        GTEST_SKIP() << "Requires VLEN=256";
    }
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;
    CheckDequant(arch.value);
}
#endif

}  // namespace
}  // namespace mlir::speir::spekernel::test
