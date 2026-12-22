// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_reduce_avg_nc_quantize_channel_inner_kernel.h"

namespace mlir::speir::spekernel::rvv {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc_quantize_channel(          //
    MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),    //
    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),  //
    int64_t channels,
    int64_t kernel_elements,                      //
    int64_t channel_start,
    void *  epilogue                              //
) {
    // TODO
}

spe_reduce_avg_nc_quantize_channel_function_def get_spe_reduce_avg_nc_quantize_channel_function(
    const uint64_t         march,
    const std::type_info & in_type,
    const std::type_info & out_type,
    const size_t           epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, size_t, spe_reduce_avg_nc_quantize_channel_function_def>>
            func_table = {
                {
                 { typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP,
                      spe_reduce_avg_nc_quantize_channel<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP> },
                 { typeid(uint8_t), typeid(uint8_t), EPILOGUE_TYPE_MINMAXCLIP,
                      spe_reduce_avg_nc_quantize_channel<uint8_t, uint8_t, EPILOGUE_TYPE_MINMAXCLIP> },
                 }
        };

        for (const auto & [in_type_def, out_type_def, epilogue, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
                epilogue_type == epilogue) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
