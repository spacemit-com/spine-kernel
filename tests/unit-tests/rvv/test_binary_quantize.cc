// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

/**
 * @file test_binary_quantize.cc
 * @brief RVV quantized binary element-wise operation test suite.
 *
 * Tests quantized ADD, SUB, MUL, DIV operations on int8 and uint8 types with
 * scalar-broadcast support. Validates requantization correctness by comparing
 * RVV against scalar reference.
 */

#include "rvv/spe_kernel_helper.h"
#include "scalar/spe_kernel_helper.h"
#include "test_utils.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace mlir::speir::spekernel {
namespace test {

namespace {

constexpr int8_t kPreluCanary = static_cast<int8_t>(0x5a);

struct PreluQuantParams {
    const char * name;
    float        lhs_scale;
    int32_t      lhs_zero_point;
    float        rhs_scale;
    int32_t      rhs_zero_point;
    float        out_scale;
    int32_t      out_zero_point;
};

// All scales are positive and exactly representable in fp32. The first four
// cases use out_scale == lhs_scale * rhs_scale, so integer input deltas do not
// land on ambiguous half-way requantization points. FractionalThirds exercises
// non-integer rounding while staying a safe distance from half-way points.
constexpr std::array<PreluQuantParams, 5> kPreluQuantParams = {
    PreluQuantParams{"Mixed",             0.125f,      1,    0.125f,  3,    0.015625f,       5   },
    PreluQuantParams{ "MixedLargeAlpha",  0.5f,        -64,  0.25f,   -10,  0.125f,          -17 },
    PreluQuantParams{ "AllNegative",      0.00390625f, 127,  0.0625f, -128, 0.000244140625f, 127 },
    PreluQuantParams{ "AllNonNegative",   0.75f,       -128, 0.5f,    0,    0.375f,          -128},
    PreluQuantParams{ "FractionalThirds", 0.125f,      5,    0.125f,  -4,   0.046875f,       7   },
};

class PageEndBuffer final {
  public:
    static std::unique_ptr<PageEndBuffer> Create(size_t bytes) {
        const long page_value = ::sysconf(_SC_PAGESIZE);
        if (page_value <= 0) {
            ADD_FAILURE() << "sysconf(_SC_PAGESIZE) failed";
            return nullptr;
        }

        const size_t page_size   = static_cast<size_t>(page_value);
        const size_t payload     = std::max<size_t>(bytes, 1);
        const size_t rw_pages    = (payload + page_size - 1) / page_size;
        const size_t mapped_size = (rw_pages + 1) * page_size;
        void *       mapping = ::mmap(nullptr, mapped_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) {
            ADD_FAILURE() << "mmap failed: " << std::strerror(errno);
            return nullptr;
        }

        auto * guard = static_cast<uint8_t *>(mapping) + rw_pages * page_size;
        if (::mprotect(guard, page_size, PROT_NONE) != 0) {
            const int saved_errno = errno;
            ::munmap(mapping, mapped_size);
            ADD_FAILURE() << "mprotect failed: " << std::strerror(saved_errno);
            return nullptr;
        }

        return std::unique_ptr<PageEndBuffer>(new PageEndBuffer(mapping, mapped_size, guard - bytes));
    }

    ~PageEndBuffer() { ::munmap(mapping_, mapped_size_); }

    PageEndBuffer(const PageEndBuffer &)             = delete;
    PageEndBuffer & operator=(const PageEndBuffer &) = delete;

    int8_t * data() { return reinterpret_cast<int8_t *>(data_); }

  private:
    PageEndBuffer(void * mapping, size_t mapped_size, uint8_t * data) :
        mapping_(mapping),
        mapped_size_(mapped_size),
        data_(data) {}

    void *    mapping_;
    size_t    mapped_size_;
    uint8_t * data_;
};

spe_binary_quantize_function_def get_prelu_quantize_function(bool enable_rvv) {
    auto core_info                                      = SpineCoreInfo();
    core_info.arch_info.fields.vector_info              = enable_rvv ? __riscv_vlenb() : 0;
    core_info.arch_info.fields.core_ext_info.fields.rvv = enable_rvv ? (1 << 0) : 0;
    core_info.arch_info.fields.core_ext_info.fields.ime = 0;
    if (enable_rvv) {
        return rvv::get_spe_binary_quantize_function(core_info.arch_info.value, typeid(int8_t), typeid(int8_t),
                                                     typeid(int8_t), spe_binary_op::PReLU, false);
    }
    return scalar::get_spe_binary_quantize_function(core_info.arch_info.value, typeid(int8_t), typeid(int8_t),
                                                    typeid(int8_t), spe_binary_op::PReLU, false);
}

void run_prelu_quantize(const spe_binary_quantize_function_def & function,
                        int8_t *                                 lhs,
                        int8_t *                                 rhs,
                        int8_t *                                 out,
                        int64_t                                  size,
                        const PreluQuantParams &                 params) {
    function(lhs, 0, sizeof(int8_t), rhs, 0, sizeof(int8_t), out, 0, sizeof(int8_t), size, size, size, params.lhs_scale,
             params.lhs_zero_point, params.rhs_scale, params.rhs_zero_point, params.out_scale, params.out_zero_point);
}

void fill_prelu_inputs(int8_t * lhs, int8_t * rhs, int64_t size, const PreluQuantParams & params, int seed) {
    constexpr std::array<int32_t, 10> lhs_offsets = { -255, -31, -2, -1, 0, 1, 2, 7, 31, 255 };
    const int32_t                     rhs_room    = std::max<int32_t>(1, 127 - params.rhs_zero_point);
    for (int64_t i = 0; i < size; ++i) {
        const int32_t lhs_value =
            params.lhs_zero_point + lhs_offsets[(static_cast<size_t>(i) + seed) % lhs_offsets.size()];
        lhs[i] = static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, lhs_value)));
        rhs[i] = static_cast<int8_t>(params.rhs_zero_point + 1 + (i * 13 + seed * 7) % rhs_room);
    }
}

int8_t prelu_quantize_oracle(int8_t lhs, int8_t rhs, const PreluQuantParams & params) {
    const double lhs_value = (static_cast<double>(lhs) - params.lhs_zero_point) * params.lhs_scale;
    const double alpha     = (static_cast<double>(rhs) - params.rhs_zero_point) * params.rhs_scale;
    const double prelu     = lhs_value > 0.0 ? lhs_value : lhs_value * alpha;
    const float  rounded   = std::nearbyintf(static_cast<float>(prelu / params.out_scale));
    const float  shifted   = rounded + params.out_zero_point;
    const float  clipped =
        std::max<float>(numeric_limits_min<int8_t>(), std::min<float>(numeric_limits_max<int8_t>(), shifted));
    return static_cast<int8_t>(clipped);
}

std::vector<int64_t> prelu_boundary_sizes(int64_t vlmax) {
    std::vector<int64_t> sizes = {
        0, 1, 7, vlmax - 1, vlmax, vlmax + 1, 2 * vlmax - 1, 2 * vlmax, 2 * vlmax + 1, 4 * vlmax + 1
    };
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

void expect_exact(const int8_t * actual, const int8_t * expected, int64_t size) {
    for (int64_t i = 0; i < size; ++i) {
        EXPECT_EQ(static_cast<int>(actual[i]), static_cast<int>(expected[i])) << "mismatch at index " << i;
    }
}

void expect_canary(const int8_t * out, int64_t size, size_t guard_size) {
    for (size_t i = 0; i < guard_size; ++i) {
        EXPECT_EQ(static_cast<int>(out[size + static_cast<int64_t>(i)]), static_cast<int>(kPreluCanary))
            << "output overstore at guard index " << i;
    }
}

struct PreluBoundarySpec {
    int64_t      tiles;
    int64_t      delta;
    const char * name;
};

class RvvBinaryQuantizePreluGuardTest : public ::testing::TestWithParam<PreluBoundarySpec> {};

}  // namespace

template <typename lhs_type, typename rhs_type, typename out_type>
class RvvBinaryQuantizeTest
    : public ::testing::TestWithParam<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> {
  protected:
    void SetUp() override {
        int64_t lhs_offset = 0, lhs_stride_0, rhs_offset = 0, rhs_stride_0, out_offset = 0, out_stride_0, lhs_size,
                rhs_size, out_size;

        mlir::speir::spekernel::spe_binary_op op;
        bool                                  is_scalar     = false;
        int64_t                               who_is_scalar = 0;
        std::tie(op, out_size, who_is_scalar)               = GetParam();

        lhs_stride_0 = sizeof(lhs_type);
        rhs_stride_0 = sizeof(rhs_type);
        out_stride_0 = sizeof(out_type);
        if (who_is_scalar == 2) {
            rhs_size  = 1;
            lhs_size  = out_size;
            is_scalar = true;
        } else if (who_is_scalar == 1) {
            lhs_size  = 1;
            rhs_size  = out_size;
            is_scalar = true;
        } else {
            lhs_size = out_size;
            rhs_size = out_size;
        }
        float lhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float rhs_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        float out_scale = std::move(generateRandomNumbers((float) 1.0 / 128, (float) 128, 1))[0];
        if (op == spe_binary_op::PReLU) {
            lhs_scale = kPreluQuantParams[0].lhs_scale;
            rhs_scale = kPreluQuantParams[0].rhs_scale;
            out_scale = kPreluQuantParams[0].out_scale;
        }
        ASSERT_GT(lhs_scale, 0.0f);
        ASSERT_GT(rhs_scale, 0.0f);
        ASSERT_GT(out_scale, 0.0f);

        int32_t lhs_zero_point = 1;
        int32_t rhs_zero_point = 3;
        int32_t out_zero_point = 5;
        if (op == spe_binary_op::PReLU && out_size == 53) {
            lhs_zero_point = numeric_limits_min<int8_t>();
        } else if (op == spe_binary_op::PReLU && out_size == 127) {
            lhs_zero_point = numeric_limits_max<int8_t>();
        }
        std::vector<lhs_type> lhs_tensor_values = std::move(generateRandomNumbers<lhs_type>(lhs_size));
        std::vector<rhs_type> rhs_tensor_values = std::move(generateRandomNumbers<rhs_type>(rhs_size));
        std::vector<out_type> out_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        std::vector<out_type> ref_tensor_values = std::move(generateRandomNumbers<out_type>(out_size));
        if (op == spe_binary_op::PReLU) {
            constexpr int32_t lhs_pattern[] = { -128, 0, 1, 2, 127, -1, 3 };
            for (int64_t i = 0; i < lhs_size; ++i) {
                lhs_tensor_values[i] = static_cast<lhs_type>(lhs_pattern[i % std::size(lhs_pattern)]);
            }
            for (int64_t i = 0; i < rhs_size; ++i) {
                rhs_tensor_values[i] = static_cast<rhs_type>(rhs_zero_point + 1 + i % 31);
                ASSERT_GT((static_cast<int32_t>(rhs_tensor_values[i]) - rhs_zero_point) * rhs_scale, 0.0f);
            }
        }
        if (op == spe_binary_op::MUL_ADD) {
            memcpy(ref_tensor_values.data(), out_tensor_values.data(), out_size * sizeof(out_type));
        }

        auto core_info_rvv                                         = SpineCoreInfo();
        core_info_rvv.arch_info.fields.vector_info                 = __riscv_vlenb();
        core_info_rvv.arch_info.fields.core_ext_info.fields.rvv    = (1 << 0);
        core_info_rvv.arch_info.fields.core_ext_info.fields.ime    = 0;
        auto core_info_scalar                                      = SpineCoreInfo();
        core_info_scalar.arch_info.fields.core_ext_info.fields.rvv = 0;
        core_info_scalar.arch_info.fields.core_ext_info.fields.ime = 0;
        if (is_scalar) {
            auto self_func = mlir::speir::spekernel::get_spe_binary_quantize_function(
                core_info_rvv.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, true);
            auto ref_func = mlir::speir::spekernel::get_spe_binary_quantize_function(
                core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, true);
            ASSERT_TRUE(static_cast<bool>(self_func));
            ASSERT_TRUE(static_cast<bool>(ref_func));
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                      out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
            ref_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                     sizeof(rhs_type), ref_tensor_values.data(), out_offset, sizeof(out_type), lhs_size, rhs_size,
                     out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
            if (op == spe_binary_op::PReLU) {
                for (int64_t i = 0; i < out_size; ++i) {
                    ASSERT_EQ(static_cast<int>(out_tensor_values[i]), static_cast<int>(ref_tensor_values[i]))
                        << "mismatch at index " << i;
                }
            } else {
                CheckValue(out_tensor_values, ref_tensor_values);
            }
        } else {
            auto self_func = mlir::speir::spekernel::get_spe_binary_quantize_function(
                core_info_rvv.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, false);
            auto ref_func = mlir::speir::spekernel::get_spe_binary_quantize_function(
                core_info_scalar.arch_info.value, typeid(lhs_type), typeid(rhs_type), typeid(out_type), op, false);
            ASSERT_TRUE(static_cast<bool>(self_func));
            ASSERT_TRUE(static_cast<bool>(ref_func));
            self_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                      sizeof(rhs_type), out_tensor_values.data(), out_offset, sizeof(int8_t), lhs_size, rhs_size,
                      out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
            ref_func(lhs_tensor_values.data(), lhs_offset, sizeof(lhs_type), rhs_tensor_values.data(), rhs_offset,
                     sizeof(rhs_type), ref_tensor_values.data(), out_offset, sizeof(int8_t), lhs_size, rhs_size,
                     out_size, lhs_scale, lhs_zero_point, rhs_scale, rhs_zero_point, out_scale, out_zero_point);
            if (op == spe_binary_op::PReLU) {
                for (int64_t i = 0; i < out_size; ++i) {
                    ASSERT_EQ(out_tensor_values[i], ref_tensor_values[i]) << "mismatch at index " << i;
                }
            } else {
                CheckValue(out_tensor_values, ref_tensor_values);
            }
        }
    }
};

TEST(RvvBinaryQuantizePreluTest, PositiveScaleBoundaryAndCanary) {
    const auto rvv_function    = get_prelu_quantize_function(true);
    const auto scalar_function = get_prelu_quantize_function(false);
    ASSERT_TRUE(static_cast<bool>(rvv_function));
    ASSERT_TRUE(static_cast<bool>(scalar_function));

    const int64_t vlmax = 2 * static_cast<int64_t>(__riscv_vlenb());  // e8,m2
    ASSERT_GT(vlmax, 0);
    const size_t guard_size = std::max<size_t>(64, static_cast<size_t>(vlmax));

    for (size_t params_index = 0; params_index < kPreluQuantParams.size(); ++params_index) {
        const auto & params = kPreluQuantParams[params_index];
        SCOPED_TRACE(::testing::Message() << "params=" << params.name);
        ASSERT_GT(params.lhs_scale, 0.0f);
        ASSERT_GT(params.rhs_scale, 0.0f);
        ASSERT_GT(params.out_scale, 0.0f);

        for (int64_t size : prelu_boundary_sizes(vlmax)) {
            SCOPED_TRACE(::testing::Message() << "size=" << size << ", vlmax=" << vlmax);
            const size_t storage_size = std::max<size_t>(static_cast<size_t>(size), 1);

            std::vector<int8_t> lhs(storage_size);
            std::vector<int8_t> rhs(storage_size);
            fill_prelu_inputs(lhs.data(), rhs.data(), size, params, static_cast<int>(params_index));
            for (int64_t i = 0; i < size; ++i) {
                const float alpha = (static_cast<int32_t>(rhs[i]) - params.rhs_zero_point) * params.rhs_scale;
                ASSERT_GT(alpha, 0.0f) << "alpha must be positive at index " << i;
            }

            std::vector<int8_t> scalar_out(storage_size, kPreluCanary);
            std::vector<int8_t> rvv_out(static_cast<size_t>(size) + guard_size, kPreluCanary);
            run_prelu_quantize(scalar_function, lhs.data(), rhs.data(), scalar_out.data(), size, params);
            run_prelu_quantize(rvv_function, lhs.data(), rhs.data(), rvv_out.data(), size, params);

            for (int64_t i = 0; i < size; ++i) {
                const int expected = static_cast<int>(prelu_quantize_oracle(lhs[i], rhs[i], params));
                EXPECT_EQ(static_cast<int>(scalar_out[i]), expected) << "scalar mismatch at index " << i;
                EXPECT_EQ(static_cast<int>(rvv_out[i]), expected) << "RVV mismatch at index " << i;
            }
            expect_canary(rvv_out.data(), size, guard_size);
        }
    }
}

// Quantization uses round(real / out_scale) + out_zero_point. Test the exact
// half-way rule directly because the generic scalar backend currently places
// out_zero_point inside nearbyintf(), which differs for odd zero points.
TEST(RvvBinaryQuantizePreluTest, PositiveScaleHalfwayRounding) {
    const auto rvv_function = get_prelu_quantize_function(true);
    ASSERT_TRUE(static_cast<bool>(rvv_function));
    ASSERT_EQ(std::fegetround(), FE_TONEAREST);

    constexpr PreluQuantParams params{ "Halfway", 0.125f, 1, 0.03125f, 3, 0.0625f, 5 };
    static_assert(params.lhs_scale > 0.0f && params.rhs_scale > 0.0f && params.out_scale > 0.0f);
    std::array<int8_t, 6> lhs      = { -128, -126, -64, 0, 1, 2 };
    std::array<int8_t, 6> rhs      = { 11, 11, 11, 11, 11, 11 };
    std::array<int8_t, 6> rvv_out  = {};
    std::array<int8_t, 6> expected = { -59, -59, -27, 5, 5, 7 };

    for (int8_t rhs_value : rhs) {
        const float alpha = (static_cast<int32_t>(rhs_value) - params.rhs_zero_point) * params.rhs_scale;
        ASSERT_GT(alpha, 0.0f);
    }
    run_prelu_quantize(rvv_function, lhs.data(), rhs.data(), rvv_out.data(), lhs.size(), params);
    expect_exact(rvv_out.data(), expected.data(), expected.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        EXPECT_EQ(static_cast<int>(prelu_quantize_oracle(lhs[i], rhs[i], params)), static_cast<int>(expected[i]));
    }
}

TEST(RvvBinaryQuantizePreluTest, PositiveScaleExactAlias) {
    const auto rvv_function    = get_prelu_quantize_function(true);
    const auto scalar_function = get_prelu_quantize_function(false);
    ASSERT_TRUE(static_cast<bool>(rvv_function));
    ASSERT_TRUE(static_cast<bool>(scalar_function));

    const int64_t vlmax = 2 * static_cast<int64_t>(__riscv_vlenb());  // e8,m2
    ASSERT_GT(vlmax, 0);
    const size_t                 guard_size  = std::max<size_t>(64, static_cast<size_t>(vlmax));
    const std::array<int64_t, 5> alias_sizes = { 1, vlmax + 1, 2 * vlmax, 2 * vlmax + 1, 4 * vlmax + 1 };

    for (size_t params_index = 0; params_index < kPreluQuantParams.size(); ++params_index) {
        const auto & params = kPreluQuantParams[params_index];
        SCOPED_TRACE(::testing::Message() << "params=" << params.name);
        ASSERT_GT(params.lhs_scale, 0.0f);
        ASSERT_GT(params.rhs_scale, 0.0f);
        ASSERT_GT(params.out_scale, 0.0f);

        for (int64_t size : alias_sizes) {
            SCOPED_TRACE(::testing::Message() << "size=" << size << ", vlmax=" << vlmax);
            std::vector<int8_t> lhs(static_cast<size_t>(size));
            std::vector<int8_t> rhs(static_cast<size_t>(size));
            fill_prelu_inputs(lhs.data(), rhs.data(), size, params, static_cast<int>(params_index));

            std::vector<int8_t> expected(static_cast<size_t>(size));
            run_prelu_quantize(scalar_function, lhs.data(), rhs.data(), expected.data(), size, params);

            std::vector<int8_t> lhs_alias(static_cast<size_t>(size) + guard_size, kPreluCanary);
            std::copy(lhs.begin(), lhs.end(), lhs_alias.begin());
            std::vector<int8_t> rhs_input = rhs;
            run_prelu_quantize(rvv_function, lhs_alias.data(), rhs_input.data(), lhs_alias.data(), size, params);
            expect_exact(lhs_alias.data(), expected.data(), size);
            expect_canary(lhs_alias.data(), size, guard_size);
            expect_exact(rhs_input.data(), rhs.data(), size);

            std::vector<int8_t> rhs_alias(static_cast<size_t>(size) + guard_size, kPreluCanary);
            std::copy(rhs.begin(), rhs.end(), rhs_alias.begin());
            std::vector<int8_t> lhs_input = lhs;
            run_prelu_quantize(rvv_function, lhs_input.data(), rhs_alias.data(), rhs_alias.data(), size, params);
            expect_exact(rhs_alias.data(), expected.data(), size);
            expect_canary(rhs_alias.data(), size, guard_size);
            expect_exact(lhs_input.data(), lhs.data(), size);
        }
    }
}

TEST_P(RvvBinaryQuantizePreluGuardTest, InputDoesNotOverread) {
    const auto rvv_function    = get_prelu_quantize_function(true);
    const auto scalar_function = get_prelu_quantize_function(false);
    ASSERT_TRUE(static_cast<bool>(rvv_function));
    ASSERT_TRUE(static_cast<bool>(scalar_function));

    const int64_t vlmax = 2 * static_cast<int64_t>(__riscv_vlenb());  // e8,m2
    ASSERT_GT(vlmax, 0);
    const PreluBoundarySpec spec = GetParam();
    const int64_t           size = spec.tiles * vlmax + spec.delta;
    ASSERT_GE(size, 0);
    const auto & params = kPreluQuantParams[0];
    ASSERT_GT(params.lhs_scale, 0.0f);
    ASSERT_GT(params.rhs_scale, 0.0f);
    ASSERT_GT(params.out_scale, 0.0f);

    auto lhs_guarded = PageEndBuffer::Create(static_cast<size_t>(size));
    auto rhs_guarded = PageEndBuffer::Create(static_cast<size_t>(size));
    ASSERT_NE(lhs_guarded, nullptr);
    ASSERT_NE(rhs_guarded, nullptr);
    fill_prelu_inputs(lhs_guarded->data(), rhs_guarded->data(), size, params, 0);

    const size_t        storage_size = std::max<size_t>(static_cast<size_t>(size), 1);
    std::vector<int8_t> lhs_copy(storage_size);
    std::vector<int8_t> rhs_copy(storage_size);
    if (size > 0) {
        std::copy_n(lhs_guarded->data(), size, lhs_copy.data());
        std::copy_n(rhs_guarded->data(), size, rhs_copy.data());
    }
    std::vector<int8_t> expected(storage_size, kPreluCanary);
    std::vector<int8_t> rvv_out(storage_size, kPreluCanary);
    run_prelu_quantize(scalar_function, lhs_copy.data(), rhs_copy.data(), expected.data(), size, params);
    run_prelu_quantize(rvv_function, lhs_guarded->data(), rhs_guarded->data(), rvv_out.data(), size, params);
    expect_exact(rvv_out.data(), expected.data(), size);
    expect_exact(lhs_guarded->data(), lhs_copy.data(), size);
    expect_exact(rhs_guarded->data(), rhs_copy.data(), size);
}

TEST_P(RvvBinaryQuantizePreluGuardTest, OutputDoesNotOverwrite) {
    const auto rvv_function    = get_prelu_quantize_function(true);
    const auto scalar_function = get_prelu_quantize_function(false);
    ASSERT_TRUE(static_cast<bool>(rvv_function));
    ASSERT_TRUE(static_cast<bool>(scalar_function));

    const int64_t vlmax = 2 * static_cast<int64_t>(__riscv_vlenb());  // e8,m2
    ASSERT_GT(vlmax, 0);
    const PreluBoundarySpec spec = GetParam();
    const int64_t           size = spec.tiles * vlmax + spec.delta;
    ASSERT_GE(size, 0);
    const auto & params = kPreluQuantParams[0];
    ASSERT_GT(params.lhs_scale, 0.0f);
    ASSERT_GT(params.rhs_scale, 0.0f);
    ASSERT_GT(params.out_scale, 0.0f);

    const size_t        storage_size = std::max<size_t>(static_cast<size_t>(size), 1);
    std::vector<int8_t> lhs(storage_size);
    std::vector<int8_t> rhs(storage_size);
    std::vector<int8_t> expected(storage_size, kPreluCanary);
    fill_prelu_inputs(lhs.data(), rhs.data(), size, params, 0);
    run_prelu_quantize(scalar_function, lhs.data(), rhs.data(), expected.data(), size, params);

    auto out_guarded = PageEndBuffer::Create(static_cast<size_t>(size));
    ASSERT_NE(out_guarded, nullptr);
    if (size > 0) {
        std::fill_n(out_guarded->data(), size, kPreluCanary);
    }
    run_prelu_quantize(rvv_function, lhs.data(), rhs.data(), out_guarded->data(), size, params);
    expect_exact(out_guarded->data(), expected.data(), size);
}

std::string rvv_binary_quantize_prelu_guard_name(const ::testing::TestParamInfo<PreluBoundarySpec> & info) {
    return info.param.name;
}

INSTANTIATE_TEST_SUITE_P(PRELOADBOUNDARY,
                         RvvBinaryQuantizePreluGuardTest,
                         ::testing::Values(PreluBoundarySpec{ 0, 0, "N0" },
                                           PreluBoundarySpec{ 1, -1, "VlmaxMinus1" },
                                           PreluBoundarySpec{ 1, 0, "Vlmax" },
                                           PreluBoundarySpec{ 1, 1, "VlmaxPlus1" },
                                           PreluBoundarySpec{ 2, -1, "TwoVlmaxMinus1" },
                                           PreluBoundarySpec{ 2, 0, "TwoVlmax" },
                                           PreluBoundarySpec{ 2, 1, "TwoVlmaxPlus1" },
                                           PreluBoundarySpec{ 4, 1, "FourVlmaxPlus1" }),
                         rvv_binary_quantize_prelu_guard_name);

// ~15 explicit combinations for quantized binary ops
static const std::vector<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> binary_quantize_cases = {
  // ADD: N={1,7,8,16,32,1024} with various scalar modes
    {spe_binary_op::ADD,  1,    0},
    { spe_binary_op::ADD, 7,    0},
    { spe_binary_op::ADD, 8,    1},
    { spe_binary_op::ADD, 16,   2},
    { spe_binary_op::ADD, 32,   0},
    { spe_binary_op::ADD, 1024, 0},
 // MUL: vector and scalar modes
    { spe_binary_op::MUL, 1,    0},
    { spe_binary_op::MUL, 8,    0},
    { spe_binary_op::MUL, 16,   1},
    { spe_binary_op::MUL, 32,   2},
    { spe_binary_op::MUL, 1024, 0},
 // Edge cases
    { spe_binary_op::ADD, 64,   0},
    { spe_binary_op::MUL, 128,  0},
    { spe_binary_op::ADD, 256,  0},
};

std::string rvv_binary_quantize_name(
    const ::testing::TestParamInfo<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>> & info) {
    auto         op        = std::get<0>(info.param);
    auto         N         = std::get<1>(info.param);
    auto         S         = std::get<2>(info.param);
    const char * opNames[] = { "NONE", "ADD", "SUB", "MUL", "DIV", "MUL_ADD", "POW", "PReLU" };
    return opNames[static_cast<size_t>(op)] + std::string("_N") + std::to_string(N) + "_S" + std::to_string(S);
}

using RvvBinaryQuantizeU8 = RvvBinaryQuantizeTest<uint8_t, uint8_t, uint8_t>;
using RvvBinaryQuantizeS8 = RvvBinaryQuantizeTest<int8_t, int8_t, int8_t>;

static const std::vector<std::tuple<mlir::speir::spekernel::spe_binary_op, int64_t, int64_t>>
    binary_quantize_prelu_cases = {
        {spe_binary_op::PReLU,  1,    0},
        { spe_binary_op::PReLU, 7,    0},
        { spe_binary_op::PReLU, 17,   0},
        { spe_binary_op::PReLU, 53,   0},
        { spe_binary_op::PReLU, 127,  0},
        { spe_binary_op::PReLU, 257,  0},
        { spe_binary_op::PReLU, 1024, 0},
        { spe_binary_op::PReLU, 17,   2},
        { spe_binary_op::PReLU, 257,  2},
};

TEST_P(RvvBinaryQuantizeU8, _) {}

TEST_P(RvvBinaryQuantizeS8, _) {}

INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvBinaryQuantizeU8,
                         ::testing::ValuesIn(binary_quantize_cases),
                         rvv_binary_quantize_name);
INSTANTIATE_TEST_SUITE_P(SPINETEST,
                         RvvBinaryQuantizeS8,
                         ::testing::ValuesIn(binary_quantize_cases),
                         rvv_binary_quantize_name);
INSTANTIATE_TEST_SUITE_P(SPINEPRELU,
                         RvvBinaryQuantizeS8,
                         ::testing::ValuesIn(binary_quantize_prelu_cases),
                         rvv_binary_quantize_name);

}  // namespace test
}  // namespace mlir::speir::spekernel
