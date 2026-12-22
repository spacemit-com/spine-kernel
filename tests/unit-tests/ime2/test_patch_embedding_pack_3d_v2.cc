// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "test_utils.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

namespace mlir::speir::spekernel::test {
namespace {

constexpr int64_t kInputH     = 224;
constexpr int64_t kInputW     = 224;
constexpr int64_t kChannels   = 4;
constexpr int64_t kPatchH     = 16;
constexpr int64_t kPatchW     = 16;
constexpr int64_t kMb         = 16;
constexpr int64_t kKb         = 8;
constexpr int64_t kKc         = 128;
constexpr int64_t kTokenTotal = 14 * 14;

constexpr std::array<int64_t, 3> kInputStride = {
    kInputW * kChannels * static_cast<int64_t>(sizeof(_spe_fp16_)),
    kChannels * static_cast<int64_t>(sizeof(_spe_fp16_)),
    static_cast<int64_t>(sizeof(_spe_fp16_)),
};

constexpr std::array<int64_t, 4> kOutputStride = {
    kKc * kMb * kKb * static_cast<int64_t>(sizeof(_spe_fp16_)),
    kMb * kKb * static_cast<int64_t>(sizeof(_spe_fp16_)),
    kKb * static_cast<int64_t>(sizeof(_spe_fp16_)),
    static_cast<int64_t>(sizeof(_spe_fp16_)),
};

uint64_t ime2_march() {
    auto core_info                                      = SpineCoreInfo();
    core_info.arch_info.fields.vector_info              = __riscv_vlenb();
    core_info.arch_info.fields.core_ext_info.fields.rvv = (1 << 0);
    core_info.arch_info.fields.core_ext_info.fields.ime = SPE_ARCH_IME2;
    return core_info.arch_info.value;
}

std::vector<uint32_t> make_token_offsets(int64_t token_count, bool permuted) {
    std::vector<uint32_t> result(token_count);
    for (int64_t token_i = 0; token_i < token_count; ++token_i) {
        const int64_t source_token = permuted ? (token_i * 37) % kTokenTotal : token_i % kTokenTotal;
        const int64_t patch_y      = source_token / 14;
        const int64_t patch_x      = source_token % 14;
        result[token_i] =
            static_cast<uint32_t>(patch_y * kPatchH * kInputStride[0] + patch_x * kPatchW * kInputStride[1]);
    }
    return result;
}

void make_reference(const _spe_fp16_ * input_base,
                    const uint32_t *   token_offsets,
                    int64_t            token_count,
                    _spe_fp16_ *       output_base,
                    _spe_fp16_         padding_value) {
    const int64_t mc = (token_count + kMb - 1) / kMb;
    for (int64_t mc_i = 0; mc_i < mc; ++mc_i) {
        for (int64_t kc_i = 0; kc_i < kKc; ++kc_i) {
            for (int64_t mb_i = 0; mb_i < kMb; ++mb_i) {
                const int64_t token_i = mc_i * kMb + mb_i;
                for (int64_t kb_i = 0; kb_i < kKb; ++kb_i) {
                    auto * output_element = reinterpret_cast<_spe_fp16_ *>(
                        reinterpret_cast<int8_t *>(output_base) + mc_i * kOutputStride[0] + kc_i * kOutputStride[1] +
                        mb_i * kOutputStride[2] + kb_i * kOutputStride[3]);
                    if (token_i >= token_count) {
                        *output_element = padding_value;
                        continue;
                    }

                    const int64_t k             = kc_i * kKb + kb_i;
                    const int64_t kernel_y      = k / (kPatchW * kChannels);
                    const int64_t kernel_xc     = k % (kPatchW * kChannels);
                    const int64_t kernel_x      = kernel_xc / kChannels;
                    const int64_t channel       = kernel_xc % kChannels;
                    const auto *  input_element = reinterpret_cast<const _spe_fp16_ *>(
                        reinterpret_cast<const int8_t *>(input_base) + token_offsets[token_i] +
                        kernel_y * kInputStride[0] + kernel_x * kInputStride[1] + channel * kInputStride[2]);
                    *output_element = *input_element;
                }
            }
        }
    }
}

void run_single_view_case(uint64_t march, int64_t token_count, int64_t offset_stride, bool permuted) {
    constexpr int64_t input_guard_elements  = 32;
    constexpr int64_t output_guard_elements = 32;
    constexpr int64_t offset_guard_elements = 4;
    const int64_t     input_elements        = kInputH * kInputW * kChannels;
    const int64_t     mc                    = (token_count + kMb - 1) / kMb;
    const int64_t     packed_elements       = mc * kKc * kMb * kKb;

    std::vector<_spe_fp16_> input(input_guard_elements + input_elements + input_guard_elements);
    for (int64_t i = 0; i < input_elements; ++i) {
        input[input_guard_elements + i] = static_cast<_spe_fp16_>((i * 13 + 7) % 251 - 125);
    }

    const auto            logical_offsets = make_token_offsets(token_count, permuted);
    const int64_t         offset_step     = offset_stride / static_cast<int64_t>(sizeof(uint32_t));
    std::vector<uint32_t> offsets(
        offset_guard_elements + std::max<int64_t>(1, token_count * offset_step) + offset_guard_elements, 0xdeadbeefu);
    for (int64_t i = 0; i < token_count; ++i) {
        offsets[offset_guard_elements + i * offset_step] = logical_offsets[i];
    }

    const _spe_fp16_        canary = static_cast<_spe_fp16_>(-31);
    const _spe_fp16_        pad    = static_cast<_spe_fp16_>(-7);
    std::vector<_spe_fp16_> output(
        output_guard_elements + std::max<int64_t>(1, packed_elements) + output_guard_elements, canary);
    std::vector<_spe_fp16_> reference = output;
    if (token_count > 0) {
        make_reference(input.data() + input_guard_elements, logical_offsets.data(), token_count,
                       reference.data() + output_guard_elements, pad);
    }

    auto function = get_spe_patch_embedding_pack_3d_v2_function(march, sizeof(_spe_fp16_), sizeof(_spe_fp16_), kMb, kKb,
                                                                kChannels, { kPatchH, kPatchW }, { 1, 1 });
    ASSERT_NE(function, nullptr);
    function(input.data(), input_guard_elements * sizeof(_spe_fp16_), kInputStride, offsets.data(),
             offset_guard_elements * sizeof(uint32_t), { offset_stride }, output.data(),
             output_guard_elements * sizeof(_spe_fp16_), kOutputStride, token_count, const_cast<_spe_fp16_ *>(&pad));

    ASSERT_EQ(std::memcmp(output.data(), reference.data(), output.size() * sizeof(_spe_fp16_)), 0)
        << "token_count=" << token_count << ", offset_stride=" << offset_stride << ", permuted=" << permuted;
}

void run_partitioned_views_case(const std::vector<int64_t> & partitions) {
    constexpr int64_t input_guard_elements  = 32;
    constexpr int64_t output_guard_elements = 32;
    constexpr int64_t offset_guard_elements = 4;
    ASSERT_EQ(std::accumulate(partitions.begin(), partitions.end(), int64_t{ 0 }), kTokenTotal);

    const int64_t           input_elements  = kInputH * kInputW * kChannels;
    const int64_t           packed_elements = 13 * kKc * kMb * kKb;
    std::vector<_spe_fp16_> input(input_guard_elements + input_elements + input_guard_elements);
    for (int64_t i = 0; i < input_elements; ++i) {
        input[input_guard_elements + i] = static_cast<_spe_fp16_>((i * 17 + 3) % 241 - 120);
    }

    const auto            logical_offsets = make_token_offsets(kTokenTotal, true);
    std::vector<uint32_t> offsets(offset_guard_elements + kTokenTotal + offset_guard_elements, 0xdeadbeefu);
    std::copy(logical_offsets.begin(), logical_offsets.end(), offsets.begin() + offset_guard_elements);

    const _spe_fp16_        canary = static_cast<_spe_fp16_>(-31);
    const _spe_fp16_        pad    = static_cast<_spe_fp16_>(-7);
    std::vector<_spe_fp16_> output(output_guard_elements + packed_elements + output_guard_elements, canary);
    std::vector<_spe_fp16_> reference = output;
    make_reference(input.data() + input_guard_elements, logical_offsets.data(), kTokenTotal,
                   reference.data() + output_guard_elements, pad);

    const auto function = get_spe_patch_embedding_pack_3d_v2_function(
        ime2_march(), sizeof(_spe_fp16_), sizeof(_spe_fp16_), kMb, kKb, kChannels, { kPatchH, kPatchW }, { 1, 1 });
    ASSERT_NE(function, nullptr);

    std::vector<std::thread> workers;
    workers.reserve(partitions.size());
    int64_t token_begin = 0;
    int64_t mc_begin    = 0;
    for (size_t view_i = 0; view_i < partitions.size(); ++view_i) {
        const int64_t local_count = partitions[view_i];
        ASSERT_EQ(token_begin % kMb, 0);
        if (view_i + 1 != partitions.size()) {
            ASSERT_EQ(local_count % kMb, 0);
        }
        const int64_t offsets_offset = (offset_guard_elements + token_begin) * sizeof(uint32_t);
        const int64_t output_offset  = output_guard_elements * sizeof(_spe_fp16_) + mc_begin * kOutputStride[0];
        workers.emplace_back([&, local_count, offsets_offset, output_offset]() {
            function(input.data(), input_guard_elements * sizeof(_spe_fp16_), kInputStride, offsets.data(),
                     offsets_offset, { sizeof(uint32_t) }, output.data(), output_offset, kOutputStride, local_count,
                     const_cast<_spe_fp16_ *>(&pad));
        });
        token_begin += local_count;
        mc_begin += (local_count + kMb - 1) / kMb;
    }

    for (auto & worker : workers) {
        worker.join();
    }

    ASSERT_EQ(token_begin, kTokenTotal);
    ASSERT_EQ(mc_begin, 13);
    ASSERT_EQ(std::memcmp(output.data(), reference.data(), output.size() * sizeof(_spe_fp16_)), 0);
}

}  // namespace

TEST(PatchEmbeddingPack3dV2, Ime2FullBlocksAndEveryTail) {
    for (int64_t token_count = 0; token_count <= 31; ++token_count) {
        run_single_view_case(ime2_march(), token_count, sizeof(uint32_t), token_count % 2 != 0);
    }
    run_single_view_case(ime2_march(), 32, sizeof(uint32_t), true);
    run_single_view_case(ime2_march(), 48, sizeof(uint32_t), true);
    run_single_view_case(ime2_march(), kTokenTotal, sizeof(uint32_t), false);
    run_single_view_case(ime2_march(), kTokenTotal, sizeof(uint32_t), true);
}

TEST(PatchEmbeddingPack3dV2, Ime2Tail8FastPath) {
    run_single_view_case(ime2_march(), 8, sizeof(uint32_t), true);
    run_single_view_case(ime2_march(), 24, sizeof(uint32_t), true);
    run_single_view_case(ime2_march(), 40, sizeof(uint32_t), true);
}

TEST(PatchEmbeddingPack3dV2, ScalarStridedOffsetsAndMemRefOffsets) {
    run_single_view_case(0, 17, 2 * sizeof(uint32_t), true);
}

TEST(PatchEmbeddingPack3dV2, SharedOffsetsFourThreadViews) {
    run_partitioned_views_case({ 48, 48, 48, 52 });
}

TEST(PatchEmbeddingPack3dV2, SharedOffsetsSevenThreadViews) {
    run_partitioned_views_case({ 32, 32, 32, 32, 32, 32, 4 });
}

TEST(PatchEmbeddingPack3dV2, SharedOffsetsEightThreadViews) {
    run_partitioned_views_case({ 32, 32, 32, 32, 32, 16, 16, 4 });
}

TEST(PatchEmbeddingPack3dV2, FactoryRejectsUnsupportedConfiguration) {
    EXPECT_EQ(get_spe_patch_embedding_pack_3d_v2_function(ime2_march(), sizeof(_spe_fp16_), sizeof(_spe_fp16_), 16, 8,
                                                          3, { 16, 16 }, { 1, 1 }),
              nullptr);
    EXPECT_EQ(get_spe_patch_embedding_pack_3d_v2_function(ime2_march(), sizeof(int8_t), sizeof(int8_t), 16, 16, 4,
                                                          { 16, 16 }, { 1, 1 }),
              nullptr);
}

}  // namespace mlir::speir::spekernel::test
