// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "mmt4d_dequant_v2_test.h"

namespace mlir::speir::spekernel::test {
namespace {

void CheckDequant(uint64_t march) {
    VerifyMmt4dDequantV2<float, 16, 32, 16, false>(march);
    VerifyMmt4dDequantV2<_spe_fp16_, 16, 32, 16, false>(march);
    VerifyMmt4dDequantV2<float, 32, 32, 16, true>(march);
    VerifyMmt4dDequantV2<_spe_fp16_, 32, 32, 16, true>(march);
}

TEST(Ime2Mmt4dDequantV2, Scalar) {
    CheckDequant(0);
}

#if defined(__riscv_vector)
TEST(Ime2Mmt4dDequantV2, Native) {
    if (__riscv_vlenb() != 128) {
        GTEST_SKIP() << "Requires VLEN=1024";
    }
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
    arch.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    CheckDequant(arch.value);
}
#endif

}  // namespace
}  // namespace mlir::speir::spekernel::test
