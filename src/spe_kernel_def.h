// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <cstdlib>

namespace mlir::speir::spekernel {
// M4
struct spe_kernel_block_m4n16k8 {
    static constexpr size_t mb = 4;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 8;
};

// M8
struct spe_kernel_block_m8n16k8 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m8n32k8 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m8n8k8 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 8;
    static constexpr size_t kb = 8;
};

// M16
struct spe_kernel_block_m16n8k8 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 8;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m16n4k8 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 4;
    static constexpr size_t kb = 8;
};

// vlen1024
struct spe_kernel_block_m8n32k16 {
    static constexpr size_t mb = 8;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 16;
};

struct spe_kernel_block_m16n32k8 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 8;
};

struct spe_kernel_block_m16n32k16 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 16;
};

struct spe_kernel_block_m16n16k32 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 32;
};

struct spe_kernel_block_m32n32k16 {
    static constexpr size_t mb = 32;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 16;
};

struct spe_kernel_block_m32n32k32 {
    static constexpr size_t mb = 32;
    static constexpr size_t nb = 32;
    static constexpr size_t kb = 32;
};

struct spe_kernel_block_m16n16k16 {
    static constexpr size_t mb = 16;
    static constexpr size_t nb = 16;
    static constexpr size_t kb = 16;
};

}  // namespace mlir::speir::spekernel
