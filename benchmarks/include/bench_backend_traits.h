// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spe_kernel_common_inner.h"

struct ScalarBackend {
    static SpineCoreInfo GetCoreInfo() {
        auto core_info = SpineCoreInfo();
        core_info.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info.arch_info.fields.core_ext_info.fields.ime = 0;
        return core_info;
    }
    static constexpr const char * Name = "scalar";
};

struct RvvBackend {
    static SpineCoreInfo GetCoreInfo() {
        auto core_info = SpineCoreInfo();
        core_info.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;
        return core_info;
    }
    static constexpr const char * Name = "rvv";
};

struct Ime1Backend {
    static SpineCoreInfo GetCoreInfo() {
        auto core_info = SpineCoreInfo();
        core_info.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME1;
        return core_info;
    }
    static constexpr const char * Name = "ime1";
};

struct Ime2Backend {
    static SpineCoreInfo GetCoreInfo() {
        auto core_info = SpineCoreInfo();
        core_info.arch_info.fields.vector_info              = __riscv_vlenb();
        core_info.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
        core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
        return core_info;
    }
    static constexpr const char * Name = "ime2";
};
