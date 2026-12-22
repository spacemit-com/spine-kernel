// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {
SPINE_FORCE_INLINE void * _spe_fill_n_b1(void * dst, int64_t size, const void * val_ptr) {
    size_t byte_size_all = size;
    size_t vlen          = __riscv_vsetvlmax_e8m1() * 8;
    auto * dst_ptr       = dst;
    if (vlen == 256) {
        // 1024 bytes
        __asm__ volatile(
            //
            "srli           t0, %[size], 10             \n\t"
            "lb             t6, (%[src])                \n\t"
            "blez           t0, memcpy_tail%=           \n\t"
            "vsetvli        t1, x0, e8, m8, tu, mu      \n\t"
            "memcpy_main_loop%=:                        \n\t"
            "addi           t0, t0, -1                  \n\t"

            "vmv.v.x        v0, t6                      \n\t"
            "vmv.v.x        v8, t6                      \n\t"
            "vmv.v.x        v16, t6                     \n\t"
            "vmv.v.x        v24, t6                     \n\t"
            //
            "vse8.v         v0, (%[d])                  \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v8, (%[d])                  \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v16, (%[d])                 \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v24, (%[d])                 \n\t"
            "addi           %[d], %[d], 256             \n\t"
            //
            "bnez           t0, memcpy_main_loop%=      \n\t"
            "memcpy_tail%=:                             \n\t"
            "andi           t1, %[size], 1023           \n\t"
            "blez           t1, out%=                   \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vmv.v.x        v0, t6                \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            "out%=:                                     \n\t"
            : [d] "+r"(dst_ptr)
            : [size] "r"(byte_size_all), [src] "r"(val_ptr)
            : "cc", "t0", "t1", "t6");
    } else if (vlen == 1024) {
        // 2048 bytes
        __asm__ volatile(
            //
            "srli           t0, %[size], 11             \n\t"
            "lb             t6, (%[src])                \n\t"
            "blez           t0, memcpy_tail%=           \n\t"
            "vsetvli        t1, x0, e8, m8, tu, mu      \n\t"
            "memcpy_main_loop%=:                        \n\t"
            "addi           t0, t0, -1                  \n\t"
            "vmv.v.x        v0, t6                      \n\t"
            "vmv.v.x        v8, t6                      \n\t"
            //
            "vse8.v         v0, (%[d])                  \n\t"
            "addi           %[d], %[d], 1024            \n\t"
            "vse8.v         v8, (%[d])                  \n\t"
            "addi           %[d], %[d], 1024            \n\t"
            //
            "bnez           t0, memcpy_main_loop%=      \n\t"
            "memcpy_tail%=:                             \n\t"
            "andi           t1, %[size], 2047           \n\t"
            "blez           t1, out%=                   \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vmv.v.x        v0, t6                      \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            "out%=:                                     \n\t"
            : [d] "+r"(dst_ptr)
            : [size] "r"(byte_size_all), [src] "r"(val_ptr)
            : "cc", "t0", "t1", "t6");
    } else {
        __asm__ volatile(
            //
            "add            t1, %[size], zero           \n\t"
            "lb             t6, (%[src])                \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vmv.v.x        v0, t6                \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            : [d] "+r"(dst_ptr)
            : [size] "r"(byte_size_all), [src] "r"(val_ptr)
            : "cc", "t0", "t1");
    }

    return dst_ptr;
}

SPINE_FORCE_INLINE void * _spe_fill_n_b2(void * dst, int64_t size, const void * val_ptr) {
    size_t byte_size_all = size;
    size_t vlen          = __riscv_vsetvlmax_e8m1() * 8;
    auto * dst_ptr       = dst;

    __asm__ volatile(
        //
        "lh             t6, (%[src])                \n\t"
        "vsetvli        t0, zero, e16, m8, tu, mu   \n\t"
        "vmv.v.x        v0, t6                      \n\t"
        "add            t1, %[size], zero           \n\t"
        "memcpy_tail_loop%=:                        \n\t"
        "vsetvli        t0, t1, e16, m8, tu, mu     \n\t"
        "sub            t1, t1, t0                  \n\t"
        "vse16.v        v0, (%[d])                  \n\t"
        "sh1add         %[d], t0, %[d]              \n\t"
        "bnez           t1, memcpy_tail_loop%=      \n\t"
        : [d] "+r"(dst_ptr)
        : [size] "r"(byte_size_all), [src] "r"(val_ptr)
        : "cc", "t0", "t1", "t6");
    return dst_ptr;
}

SPINE_FORCE_INLINE void * _spe_fill_n_b4(void * dst, int64_t size, const void * val_ptr) {
    size_t byte_size_all = size;
    size_t vlen          = __riscv_vsetvlmax_e8m1() * 8;
    auto * dst_ptr       = dst;

    __asm__ volatile(
        //
        "add            t1, %[size], zero           \n\t"
        "lw             t6, (%[src])                \n\t"
        "memcpy_tail_loop%=:                        \n\t"
        "vsetvli        t0, t1, e32, m8, tu, mu     \n\t"
        "sub            t1, t1, t0                  \n\t"
        "vmv.v.x        v0, t6                      \n\t"
        "vse32.v        v0, (%[d])                  \n\t"
        "slli           t0, t0, 2                   \n\t"
        "add            %[d], %[d], t0              \n\t"
        "bnez           t1, memcpy_tail_loop%=      \n\t"
        : [d] "+r"(dst_ptr)
        : [size] "r"(byte_size_all), [src] "r"(val_ptr)
        : "cc", "t0", "t1", "t6");

    return dst_ptr;
}

SPINE_FORCE_INLINE void * _spe_fill_n_b8(void * dst, int64_t size, const void * val_ptr) {
    size_t  byte_size_all = size;
    int64_t val           = ((int64_t *) val_ptr)[0];
    return (std::fill_n((int64_t *) dst, byte_size_all, val));
}

}  // namespace mlir::speir::spekernel::rvv
