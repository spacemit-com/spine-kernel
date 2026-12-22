// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {
spe_mmt4d_repack_quantize_function_def get_spe_mmt4d_repack_quantize_function(const uint64_t         march,
                                                                              const std::type_info & lhs_type,
                                                                              const std::type_info & rhs_type,
                                                                              const std::type_info & out_type,
                                                                              std::array<int, 3>     kernel_block,
                                                                              size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2) {
        static const std::vector<std::tuple<std::type_index, std::type_index, std::type_index, std::array<int, 3>,
                                            size_t, spe_mmt4d_repack_quantize_function_def>>
            func_table = {
                {
                 // requant
                    { typeid(int8_t),
                      typeid(int8_t),
                      typeid(int8_t),
                      { 32, 32, 16 },
                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16,
                                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(int8_t),
                      { 32, 32, 16 },
                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16,
                                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(int8_t),
                      { 16, 32, 16 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16,
                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(int8_t),
                      { 16, 32, 16 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16,
                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 { typeid(int8_t),
                      typeid(int8_t),
                      typeid(_spe_fp16_),
                      { 32, 32, 16 },
                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m32n32k16,
                                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },
                 // none
                    { typeid(int8_t),
                      typeid(int8_t),
                      typeid(_spe_fp16_),
                      { 32, 32, 16 },
                      EPILOGUE_TYPE_INPLACE_ADD,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m32n32k16,
                                                EPILOGUE_TYPE_INPLACE_ADD> },

                 //dequant

                    { typeid(int8_t),
                      typeid(int8_t),
                      typeid(float),
                      { 16, 32, 16 },
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
                      spe_mmt4d_repack_quantize<int8_t, int8_t, float, spe_kernel_block_m16n32k16,
                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

                 }
        };
        for (const auto & [lhs_type_def, rhs_type_def, out_type_def, kernel_block_def, epilogue_type_def, func_def] :
             func_table) {
            if (lhs_type_def == std::type_index(lhs_type) && rhs_type_def == std::type_index(rhs_type) &&
                out_type_def == std::type_index(out_type) && kernel_block_def[0] == kernel_block[0] &&
                kernel_block_def[1] == kernel_block[1] && kernel_block_def[2] == kernel_block[2] &&
                epilogue_type_def == epilogue_type) {
                return func_def;
            }
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
