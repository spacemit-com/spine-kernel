// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_helper.h"

namespace mlir::speir::spekernel::ime2 {

OP_DECL_MMT4D_QUANTIZE

spe_mmt4d_quantize_function_def get_spe_mmt4d_quantize_function(const uint64_t         march,
                                                                const std::type_info & lhs_type,
                                                                const std::type_info & rhs_type,
                                                                const std::type_info & out_type,
                                                                std::array<int, 3>     kernel_block,
                                                                bool                   blockwise_output,
                                                                size_t                 epilogue_type) {
    SpineArchInfoDef arch_info;
    arch_info.value = march;
    if (!(arch_info.fields.core_ext_info.fields.ime & SPE_ARCH_IME2)) {
        return nullptr;
    }

    struct spe_mmt4d_quantize_dispatch_entry_t {
        std::type_index                 lhs_type;
        std::type_index                 rhs_type;
        std::type_index                 out_type;
        std::array<int, 3>              kernel_block;
        bool                            blockwise_output;
        size_t                          epilogue_type;
        spe_mmt4d_quantize_function_def func;
    };

    // clang-format off
    static const std::vector<spe_mmt4d_quantize_dispatch_entry_t> func_table = {
        // packed x4, int32 dot with per-K32 fp32 dequant
        { typeid(int4x2_t), typeid(int4x2_t), typeid(int4x2_t),
          { 16, 16, 32 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int4x2_t, int4x2_t, int4x2_t, spe_kernel_block_m16n16k32, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        { typeid(uint4x2_t), typeid(int4x2_t), typeid(uint4x2_t),
          { 16, 16, 32 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<uint4x2_t, int4x2_t, uint4x2_t, spe_kernel_block_m16n16k32, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

        // signed int8 fmap x packed signed int4 symmetric weight
        { typeid(int8_t), typeid(int4x2_t), typeid(int8_t),
          { 16, 32, 16 },
          false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
          spe_mmt4d_quantize<int8_t, int4x2_t, int8_t, spe_kernel_block_m16n32k16, false,
                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

		// packed signed int4, generic K32 loop
		{ typeid(int4x2_t), typeid(int4x2_t), typeid(int4x2_t),
		{ 32, 32, 32 },
		false,
		EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
		spe_mmt4d_quantize<int4x2_t, int4x2_t, int4x2_t, spe_kernel_block_m32n32k32, false,
		                     EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

		// packed unsigned int4 fmap x signed int4 weight, lhs zero point is zero
		{ typeid(uint4x2_t), typeid(int4x2_t), typeid(uint4x2_t),
		{ 32, 32, 32 },
		false,
		EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
		spe_mmt4d_quantize<uint4x2_t, int4x2_t, uint4x2_t, spe_kernel_block_m32n32k32, false,
		                     EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

		// requant
		{ typeid(int8_t), typeid(int8_t), typeid(int8_t),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },

		// prelu + requant
		{ typeid(int8_t), typeid(int8_t), typeid(int8_t),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT> },

#if 0  // the kernel is too old.
		{ typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
			{ 16, 32, 16 },
			false,
			EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT,
			spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m16n32k16, false,
								EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> },
#endif

		// inplace add + requant
		{ typeid(int8_t), typeid(int8_t), typeid(int8_t),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },

		// swish + requant
		{ typeid(int8_t), typeid(int8_t), typeid(int8_t),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT> },

		// requant_hp
		{ typeid(int8_t), typeid(int8_t), typeid(int8_t),
		{ 32, 32, 16 },
		false,
		EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT> },

		// inplace add + requant_hp
		{ typeid(int8_t), typeid(int8_t), typeid(int8_t),
		{ 32, 32, 16 },
		false,
		EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT> },

		// dequant
		{ typeid(int8_t), typeid(int8_t), typeid(float),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, float, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

		{ typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT,
		spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT> },

		// none
		{ typeid(int8_t), typeid(int8_t), typeid(int32_t),
		{ 16, 32, 16 },
		false,
		EPILOGUE_TYPE_NONE,
		spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_NONE> },
	};

    // clang-format on
    const std::type_index lhs_type_index(lhs_type);
    const std::type_index rhs_type_index(rhs_type);
    const std::type_index out_type_index(out_type);

    for (const auto & entry : func_table) {
        if (entry.lhs_type == lhs_type_index &&
            entry.rhs_type == rhs_type_index &&
            entry.out_type == out_type_index &&
            entry.kernel_block == kernel_block &&
            entry.blockwise_output == blockwise_output &&
            entry.epilogue_type == epilogue_type) {
            return entry.func;
        }
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel::ime2
