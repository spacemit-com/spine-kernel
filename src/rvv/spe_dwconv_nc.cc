// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::rvv {

spe_dwconv_nc_function_def get_spe_dwconv_nc_function(const uint64_t         march,
                                                      const std::type_info & in_type,
                                                      const std::type_info & out_type,
                                                      const size_t           kb,
                                                      const size_t           epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.rvv & 0xFF) {
        static const std::vector<
            std::tuple<std::type_index, std::type_index, size_t, size_t, spe_dwconv_nc_function_def>>
            func_table = {
                {

                 { typeid(float), typeid(float), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv_nc<float, float, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> },
                 { typeid(_spe_fp16_), typeid(_spe_fp16_), 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                      spe_dwconv_nc<_spe_fp16_, _spe_fp16_, 9, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP> }

                }
        };

        for (const auto & [in_type_def, out_type_def, kb_def, epilogue_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def && kb == kb_def &&
                epilogue_type == epilogue_type_def) {
                return func;
            }
        }

        for (const auto & [in_type_def, out_type_def, kb_def, epilogue_type_def, func] : func_table) {
            if (std::type_index(in_type) == in_type_def && std::type_index(out_type) == out_type_def &&
                epilogue_type == epilogue_type_def) {
                return func;
            }
        }
    }
    return nullptr;
}
}  // namespace mlir::speir::spekernel::rvv
