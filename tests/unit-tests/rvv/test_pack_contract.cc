// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_common_inner_v2.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_helper.h"
#include "spert_arch_info.h"
#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#if defined(__riscv_vector)
#    include <riscv_vector.h>
#endif
#if defined(__linux__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

#if defined(SPINE_KERNEL_PACK_TEST_SCALAR)
namespace tested = mlir::speir::spekernel::scalar;
#else
namespace tested = mlir::speir::spekernel::rvv;
#endif
namespace {
TEST(SpePackContract, NativeRowPitchIsIndependentOfPhysicalGridSize) {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    using Out                         = PackedPtr<uint16_t, Tile2D<16, 8>>;
    constexpr int64_t            tile = Out::tile_bytes;
    const std::array<int64_t, 2> input{ 19, 11 };
    for (int64_t mc : { 1, 2, 3 }) {
        EXPECT_TRUE(is_row_contiguous_pack<Out>({ 31, 2 }, { 2 * tile, tile }, input, { mc, 2 }));
    }
    EXPECT_FALSE(is_row_contiguous_pack<Out>({ 20, 2 }, { 2 * tile, tile }, input, { 2, 2 }));
    EXPECT_FALSE(is_row_contiguous_pack<Out>({ 44, 4 }, { 2 * tile, tile }, input, { 2, 2 }));
    EXPECT_FALSE(is_row_contiguous_pack<Out>({ 31, 2 }, { 3 * tile, tile }, input, { 2, 2 }));
    EXPECT_FALSE(is_row_contiguous_pack<Out>({ 31, 2 }, { 2 * tile, tile + 2 }, input, { 2, 2 }));
}

TEST(SpePackContract, ByteTilesHonorUnalignedMemrefOffsets) {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    using Src                              = ConstPackedPtr<uint8_t, Tile2D<1, 1>>;
    using Dst                              = PackedPtr<uint8_t, Tile2D<8, 8>>;
    constexpr int64_t                 rows = 13, cols = 11, pitch = 17, mc = 3, nc = 2, offset = 6;
    std::array<uint8_t, rows * pitch> input{};
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<uint8_t>(37 * i);
    }
    alignas(8) std::array<uint8_t, offset + mc * nc * 64 + 8> output{};
    output.fill(0x51);
    auto             expected = output;
    uint8_t          pad      = 0x9b;
    SpineArchInfoDef arch{};
#if defined(__riscv_vector) && !defined(SPINE_KERNEL_PACK_TEST_SCALAR)
    arch.fields.vector_info              = __riscv_vlenb();
    arch.fields.core_ext_info.fields.rvv = 1;
#endif
    const auto selected = get_spe_pack_function_v2<Src, Dst>(arch.value);
    ASSERT_TRUE(selected);
    spe_pack_entry_v2<Src, Dst>(input.data(), 0, { pitch, 1 }, expected.data(), offset, { nc * 64, 64 }, { rows, cols },
                                { mc, nc, 8, 8 }, &pad);
    selected(input.data(), 0, { pitch, 1 }, output.data(), offset, { nc * 64, 64 }, { rows, cols }, { mc, nc, 8, 8 },
             &pad);
    EXPECT_EQ(output, expected);
}

#if !defined(SPINE_KERNEL_PACK_TEST_SCALAR)
TEST(SpePackContract, RuntimeFactorySelectsPublicRvvAtBothVectorLengths) {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    using Src2 = ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>;
    using Dst2 = PackedPtr<std::array<std::byte, 2>, Tile2D<8, 8>>;
    using Src4 = ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>;
    using Dst4 = PackedPtr<std::array<std::byte, 4>, Tile2D<8, 8>>;
    using Fn2  = decltype(&spe_pack_entry_v2<Src2, Dst2, rvv::spe_pack_v2<Src2, Dst2>>);
    using Fn4  = decltype(&spe_pack_entry_v2<Src4, Dst4, rvv::spe_pack_v2<Src4, Dst4>>);
    for (int vector_bytes : { 32, 128 }) {
        SpineArchInfoDef arch{};
        arch.fields.vector_info              = vector_bytes;
        arch.fields.core_ext_info.fields.rvv = 1;
        SCOPED_TRACE(::testing::Message() << "vector bytes=" << vector_bytes);
        const auto   fn2  = get_spe_pack_function_v2<Src2, Dst2>(arch.value);
        const auto * ptr2 = fn2.target<Fn2>();
        ASSERT_NE(ptr2, nullptr);
        EXPECT_EQ(*ptr2, (&spe_pack_entry_v2<Src2, Dst2, rvv::spe_pack_v2<Src2, Dst2>>) );
        const auto   fn4  = get_spe_pack_function_v2<Src4, Dst4>(arch.value);
        const auto * ptr4 = fn4.target<Fn4>();
        ASSERT_NE(ptr4, nullptr);
        EXPECT_EQ(*ptr4, (&spe_pack_entry_v2<Src4, Dst4, rvv::spe_pack_v2<Src4, Dst4>>) );
    }
}
#endif
// The shared byte-memref ABI must preserve pitched/grouped views and write
// every declared padded lane without touching the gaps or surrounding guard.
template <typename T> void CheckPackByteContract() {
    constexpr int64_t MB = 8, KB = 8, M = 13, K = 11, MC = 3, KC = 3, IN_OFFSET = 3, OUT_OFFSET = 5, BYTES = sizeof(T);
    constexpr int64_t ROW = 29, BLOCK_STRIDE = 71, OUTER_STRIDE = KC * BLOCK_STRIDE + 9;
    const T           pad = static_cast<T>(-3.5f), guard = static_cast<T>(-99.f);
    for (int64_t inner_stride : { 1, 2 }) {
        std::vector<T> input(IN_OFFSET + M * ROW + 19, guard);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                input[IN_OFFSET + m * ROW + k * inner_stride] = static_cast<T>((m * 3 + k * 7 - 11) * 0.125f);
            }
        }
        const auto before = input;
        for (int64_t rows : { M, int64_t(0) }) {
            std::vector<T> output(OUT_OFFSET + MC * OUTER_STRIDE + 19, guard), expected = output;
            for (int64_t mc = 0; mc < MC; ++mc) {
                for (int64_t kc = 0; kc < KC; ++kc) {
                    for (int64_t mr = 0; mr < MB; ++mr) {
                        for (int64_t kr = 0; kr < KB; ++kr) {
                            const auto m = mc * MB + mr, k = kc * KB + kr;
                            expected[OUT_OFFSET + mc * OUTER_STRIDE + kc * BLOCK_STRIDE + mr * KB + kr] =
                                m < rows && k < K ? input[IN_OFFSET + m * ROW + k * inner_stride] : pad;
                        }
                    }
                }
            }
            using Elem = std::array<std::byte, sizeof(T)>;
            using Src  = mlir::speir::ConstPackedPtr<Elem, mlir::speir::Tile2D<1, 1>>;
            using Dst  = mlir::speir::PackedPtr<Elem, mlir::speir::Tile2D<MB, KB>>;
            tested::spe_pack_v2<Src, Dst>(
                Src(reinterpret_cast<const Elem *>(input.data() + IN_OFFSET)), { ROW * BYTES, inner_stride * BYTES },
                Dst(reinterpret_cast<Elem *>(output.data() + OUT_OFFSET)),
                { OUTER_STRIDE * BYTES, BLOCK_STRIDE * BYTES }, { rows, K }, { MC, KC }, const_cast<T *>(&pad));
            EXPECT_EQ(output, expected);
            EXPECT_EQ(input, before);
        }
    }
}

TEST(SpePackContract, Float32PackByteOffsetsStridesAndPadding) {
    CheckPackByteContract<float>();
}

TEST(SpePackContract, Float16PackByteOffsetsStridesAndPadding) {
    CheckPackByteContract<_spe_fp16_>();
}

#if defined(__linux__)
// A disabled vector lane must not read beyond the logical input row. Compare
// integer representations to preserve signed zero and NaN payloads during pack.
struct GuardedPackInput {
    const int64_t page = sysconf(_SC_PAGESIZE);
    int64_t       bytes;
    uint8_t *     base;

    explicit GuardedPackInput(int64_t rows) : bytes(2 * std::max<int64_t>(rows, 1) * page) {
        if (page <= 0) {
            throw std::runtime_error("no POSIX page size");
        }
        base = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (base == MAP_FAILED) {
            throw std::runtime_error("mmap failed");
        }
    }

    ~GuardedPackInput() { munmap(base, bytes); }

    void protect(int64_t row, int prot) {
        if (mprotect(base + 2 * row * page, page, prot)) {
            throw std::runtime_error("mprotect failed");
        }
    }
};

template <class Bits> std::array<Bits, 4> BitPatterns() {
    // Finite, negative zero, quiet NaN with payload, signaling NaN with payload.
    if constexpr (sizeof(Bits) == 2) {
        return { 0x9c67U, 0x8000U, 0x7e55U, 0x7c15U };
    } else {
        return { 0x9ce78165U, 0x80000000U, 0x7fc12345U, 0x7fa23456U };
    }
}

template <class Bits> void CheckGuardedPack(int64_t m, int64_t n, int64_t element_pitch, Bits pad) {
    constexpr int64_t B = sizeof(Bits), MB = 8, KB = 8;
    const int64_t     MC = (m + MB - 1) / MB + 1, KC = (n + KB - 1) / KB + 1;
    constexpr int64_t BLOCK_PITCH = 71, IN_OFFSET = 3, OUT_OFFSET = 5;
    const int64_t     OUTER_PITCH = KC * BLOCK_PITCH + 9;
    const Bits        guard       = static_cast<Bits>(B == 2 ? 0x4321U : 0x12344321U);
    GuardedPackInput  input(m);
    void *            input_base = input.base + input.page;
    if (m && n) {
        const int64_t row_bytes = ((n - 1) * element_pitch + 1) * B;
        ASSERT_LT(row_bytes + IN_OFFSET * B, input.page);
        auto * first = input.base + input.page - row_bytes;
        input_base   = first - IN_OFFSET * B;
        for (int64_t row = 0; row < m; ++row) {
            input.protect(row, PROT_READ | PROT_WRITE);
            auto * p = reinterpret_cast<Bits *>(first + row * 2 * input.page);
            for (int64_t k = 0; k < n; ++k) {
                p[k * element_pitch] = BitPatterns<Bits>()[(row * n + k) % 4];
            }
            // Every valid row ends immediately before an unreadable page;
            // even the first disabled contiguous/strided lane must fault if read.
            input.protect(row, PROT_READ);
        }
    }
    std::vector<Bits>            output(OUT_OFFSET + MC * OUTER_PITCH + 19, guard), expected(output);
    const std::array<int64_t, 2> source_stride{ 2 * input.page, element_pitch * B };
    const std::array<int64_t, 2> output_stride{ OUTER_PITCH * B, BLOCK_PITCH * B };
    const std::array<int64_t, 2> size{ m, n };
    const std::array<int64_t, 4> capacity{ MC, KC, MB, KB };
    using Elem           = std::array<std::byte, B>;
    using Src            = mlir::speir::ConstPackedPtr<Elem, mlir::speir::Tile2D<1, 1>>;
    using Dst            = mlir::speir::PackedPtr<Elem, mlir::speir::Tile2D<MB, KB>>;
    const auto * src_ptr = reinterpret_cast<const Elem *>(static_cast<const std::byte *>(input_base) + IN_OFFSET * B);
    mlir::speir::spekernel::scalar::spe_pack_v2<Src, Dst>(Src(src_ptr), source_stride,
                                                          Dst(reinterpret_cast<Elem *>(expected.data() + OUT_OFFSET)),
                                                          output_stride, size, { MC, KC }, const_cast<Bits *>(&pad));
    tested::spe_pack_v2<Src, Dst>(Src(src_ptr), source_stride,
                                  Dst(reinterpret_cast<Elem *>(output.data() + OUT_OFFSET)), output_stride, size,
                                  { MC, KC }, const_cast<Bits *>(&pad));
    EXPECT_EQ(output, expected) << "m=" << m << " n=" << n << " byte width=" << B << " K pitch=" << element_pitch;
}

template <class Bits> void CheckAllMaskedTails() {
    for (Bits pad : BitPatterns<Bits>()) {
        SCOPED_TRACE(::testing::Message() << "pad bits=" << std::hex << +pad);
        for (int64_t pitch : { 1, 3 }) {
            for (int64_t tail = 1; tail < 8; ++tail) {
                SCOPED_TRACE(::testing::Message() << "tail=" << tail << " source pitch=" << pitch);
                CheckGuardedPack<Bits>(9, 8 + tail, pitch, pad);
            }
            // The source points into PROT_NONE for an empty logical domain.
            // A declared physical tile must be filled without loading that source.
            CheckGuardedPack<Bits>(0, 11, pitch, pad);
            CheckGuardedPack<Bits>(9, 0, pitch, pad);
        }
    }
}

TEST(SpePackContract, Float16MaskedTailPreservesBitsWithoutOverread) {
    CheckAllMaskedTails<uint16_t>();
}

TEST(SpePackContract, Float32MaskedTailPreservesBitsWithoutOverread) {
    CheckAllMaskedTails<uint32_t>();
}
#endif

}  // namespace
