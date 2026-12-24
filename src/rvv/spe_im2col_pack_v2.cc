// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_im2col_pack_inner_kernel.h"
#include "spe_kernel_helper.h"
#include <algorithm>
#include <cstring>

namespace mlir::speir::spekernel::rvv {

#if defined(__riscv_vector)
static void pack_im2col_7x8_ic4_slice(int8_t * in,
                                      STATIC_RANGE_ARGS(in_stride, 2),
                                      int8_t * out,
                                      STATIC_RANGE_ARGS(out_stride, 2),
                                      int64_t width,
                                      int64_t start,
                                      int64_t count,
                                      int8_t  pad) {
    constexpr int64_t mb = 8, kb = 8, channels = 4, kernel_h = 7;
    // An IC4 output step is eight bytes. K1 requires every e64 load and strided store to be naturally aligned.
    const bool        use_e64 = reinterpret_cast<uintptr_t>(in) % kb == 0 && in_stride[0] % kb == 0 &&
                         has_aligned_pack_view<kb>(out, out_stride, { 1 + (count - 1) / mb, kernel_h * channels });
    for (int64_t mi = 0; mi < count;) {
        const int64_t pos = start + mi, row = pos / width, col = pos % width, lane = mi % mb;
        // The assembly numbers its first output lane zero. A run beginning inside a tile must end by its last lane.
        const int64_t remaining = count - mi;
        int64_t       run_width = std::min(width - col, remaining);
        if (lane || !use_e64) {
            run_width = std::min(run_width, mb - lane);
        }
        auto * src = in + 2 * (row * in_stride[0] + col * channels);
        auto * dst = out + mi / mb * out_stride[0] + lane * kb;
        if (use_e64) {
            const int64_t rows = !lane && run_width == width ? remaining / width : 1;
            _spe_im2col_pack_2d_s8_m8k8_k7x8s2_vlen256(src, dst, in_stride, out_stride, run_width, rows, channels);
            mi += run_width * rows;
        } else {
            // Adjacent output positions read consecutive KB8 groups within each K panel.
            const size_t vl = __riscv_vsetvl_e8m2(run_width * kb);
            for (int64_t kh = 0; kh < kernel_h; ++kh) {
                for (int64_t k = 0; k < channels; ++k) {
                    const auto bytes = __riscv_vle8_v_i8m2(src + kh * in_stride[0] + k * kb, vl);
                    __riscv_vse8_v_i8m2(dst + (kh * channels + k) * out_stride[1], bytes, vl);
                }
            }
            mi += run_width;
        }
    }
    const int64_t tail = count % mb;
    if (tail) {
        auto * dst = out + count / mb * out_stride[0] + tail * kb;
        for (int64_t panel = 0; panel < kernel_h * channels; ++panel) {
            std::memset(dst + panel * out_stride[1], pad, (mb - tail) * kb);
        }
    }
}
#endif

template <typename in_type,
          typename out_type,
          int kernel_h,
          int kernel_w,
          int stride_h,
          int stride_w,
          int dilation_h,
          int dilation_w>
auto spe_im2col_pack_2d_v2(in_type in,
                           STATIC_RANGE_ARGS(in_stride, 2),
                           out_type out,
                           STATIC_RANGE_ARGS(out_stride, 2),
                           STATIC_RANGE_ARGS(in_size, 2),
                           STATIC_RANGE_ARGS(out_size, 2),
                           int64_t pad_left,
                           int64_t pad_right,
                           int64_t pad_top,
                           int64_t pad_bottom,
                           int64_t start,
                           int64_t count,
                           void *  pad) -> std::enable_if_t<is_pack_storage<in_type, out_type>> {
    if (count <= 0) {
        return;
    }
    constexpr int64_t mb = out_type::logical_tile_r, kb = out_type::logical_tile_c;
    constexpr int64_t element_bytes = sizeof(typename in_type::elem_t);
    constexpr auto    scalar_pack   = scalar::spe_im2col_pack_2d_v2<in_type, out_type, kernel_h, kernel_w, stride_h,
                                                                    stride_w, dilation_h, dilation_w>;
    if (pad_left || pad_right || pad_top || pad_bottom) {
        scalar_pack(in, in_stride, out, out_stride, in_size, out_size, pad_left, pad_right, pad_top, pad_bottom, start,
                    count, pad);
        return;
    }
    if constexpr (element_bytes == sizeof(float)) {
        static_assert(mb == 16 && kb == 8 && kernel_h == stride_h && kernel_w == stride_w && kernel_w % kb == 0 &&
                      dilation_h == 1 && dilation_w == 1);
        const int64_t depth = kernel_h * kernel_w * (in_stride[1] / element_bytes);
        // The byte-storage ABI allows unaligned offsets and pitches. The e32 loads and stores require element alignment.
        if (!has_aligned_pack_view<element_bytes>(in.data(), in_stride, in_size) ||
            !has_aligned_pack_view<element_bytes>(out.data(), out_stride,
                                                  { 1 + (count - 1) / mb, 1 + (depth - 1) / kb })) {
            scalar_pack(in, in_stride, out, out_stride, in_size, out_size, 0, 0, 0, 0, start, count, pad);
            return;
        }
        const int64_t channels   = in_stride[1] / static_cast<int64_t>(element_bytes);
        const int64_t row_blocks = kernel_w * channels / kb;
        for (int64_t mi = 0; mi < count; mi += mb) {
            auto * block = byte_offset(out.data(), mi / mb * out_stride[0]);
            if (count - mi < mb) {
                scalar::spe_im2col_pack_2d_v2<in_type, out_type, kernel_h, kernel_w, stride_h, stride_w, dilation_h,
                                              dilation_w>(in, in_stride, out_type(block), out_stride, in_size, out_size,
                                                          0, 0, 0, 0, start + mi, count - mi, pad);
                return;
            }
            for (int64_t i = 0; i < mb; ++i) {
                const int64_t pos = start + mi + i;
                for (int64_t kh = 0; kh < kernel_h; ++kh) {
                    auto *       dst = byte_offset(block, kh * row_blocks * out_stride[1]) + i * kb;
                    const auto * src = byte_offset(in.data(), (pos / out_size[1] * stride_h + kh) * in_stride[0] +
                                                                  pos % out_size[1] * stride_w * in_stride[1]);
                    for (int64_t j = 0; j < row_blocks; ++j) {
                        _spe_im2col_pack_copy_8_f32(reinterpret_cast<float *>(byte_offset(dst, j * out_stride[1])),
                                                    reinterpret_cast<const float *>(src + j * kb));
                    }
                }
            }
        }
    } else if constexpr (element_bytes == sizeof(_spe_fp16_)) {
        scalar_pack(in, in_stride, out, out_stride, in_size, out_size, 0, 0, 0, 0, start, count, pad);
    } else {
        if constexpr (kernel_w == 8) {
            static_assert(kernel_h == 7 && mb == 8 && kb == 8 && stride_h == 2 && stride_w == 2 && dilation_h == 1 &&
                          dilation_w == 1);
            size_t vlen_bytes = 0;
#if defined(__riscv_vector)
            vlen_bytes = __riscv_vlenb();
            if (vlen_bytes == 32 && in_stride[1] == 4) {
                pack_im2col_7x8_ic4_slice(
                    reinterpret_cast<int8_t *>(const_cast<typename in_type::raw_elem_t *>(in.data())), in_stride,
                    reinterpret_cast<int8_t *>(out.data()), out_stride, out_size[1], start, count,
                    *static_cast<const int8_t *>(pad));
                return;
            }
#endif
            // VLEN256 loads exactly four 8-byte K panels. The other VLENs' legacy copy assumes adjacent K panels.
            if (vlen_bytes == 32 || out_stride[1] != static_cast<int64_t>(out_type::tile_bytes)) {
                scalar_pack(in, in_stride, out, out_stride, in_size, out_size, 0, 0, 0, 0, start, count, pad);
                return;
            }
        }
        detail::rvv_im2col_pack_2d<element_bytes, element_bytes, mb, kb, kernel_h, kernel_w, stride_h, stride_w,
                                   dilation_h, dilation_w>(const_cast<typename in_type::raw_elem_t *>(in.data()), 0,
                                                           in_stride, out.data(), 0, out_stride, in_size.data(),
                                                           out_size.data(), 0, 0, 0, 0, start, count, pad);
    }
}

// Keep the former RVV direct-call symbol available without advertising an RVV kernel to the factories.
using Im2colFp16Input  = ConstPackedPtr<std::array<std::byte, 2>, Tile2D<1, 1>>;
using Im2colFp16Output = PackedPtr<std::array<std::byte, 2>, Tile2D<16, 8>>;
template spe_im2col_pack_2d_v2_function_def<Im2colFp16Input, Im2colFp16Output>
    spe_im2col_pack_2d_v2<Im2colFp16Input, Im2colFp16Output, 3, 4, 2, 2, 1, 1>;

spe_im2col_pack_2d_function_def get_spe_im2col_pack_2d_function_v2(uint64_t                   march,
                                                                   std::type_index            layout,
                                                                   const std::array<int, 2> & kernel_shape,
                                                                   const std::array<int, 2> & strides,
                                                                   const std::array<int, 2> & dilations) {
    SpineArchInfoDef arch;
    arch.value = march;
    if (!(arch.fields.core_ext_info.fields.rvv & 0xFF)) {
        return nullptr;
    }

    struct spe_im2col_pack_2d_dispatch_entry_t {
        bool                            requires_ime2;
        std::type_index                 layout;
        std::array<int, 2>              kernel, strides, dilations;
        spe_im2col_pack_2d_function_def func;
    };

    // clang-format off
    static const std::vector<spe_im2col_pack_2d_dispatch_entry_t> func_table = {
        { false, typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {16, 16}, {16, 16}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
              16, 16, 16, 16, 1, 1,
              rvv::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
                  16, 16, 16, 16, 1, 1>> },
        { false, typeid(PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>), {8, 8}, {8, 8}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
              8, 8, 8, 8, 1, 1,
              rvv::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 4>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 4>, Tile2D<16, 8>>,
                  8, 8, 8, 8, 1, 1>> },
        { false, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {3, 4}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              3, 4, 2, 2, 1, 1,
              rvv::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
                  3, 4, 2, 2, 1, 1>> },
        { false, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {6, 6}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              6, 6, 2, 2, 1, 1,
              rvv::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
                  6, 6, 2, 2, 1, 1>> },
        { false, typeid(PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>), {7, 8}, {2, 2}, {1, 1},
          &spe_im2col_pack_2d_entry_v2<
              ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
              PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
              7, 8, 2, 2, 1, 1,
              rvv::spe_im2col_pack_2d_v2<
                  ConstPackedPtr<std::array<std::byte, 1>, Tile2D<1, 1>>,
                  PackedPtr<std::array<std::byte, 1>, Tile2D<8, 8>>,
                  7, 8, 2, 2, 1, 1>> },
    };
    // clang-format on
    for (const auto & [requires_ime2, dst, kernel, stride, dilation, func] : func_table) {
        if ((!requires_ime2 || (arch.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) && dst == layout &&
            kernel == kernel_shape && stride == strides && dilation == dilations) {
            return func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::rvv
