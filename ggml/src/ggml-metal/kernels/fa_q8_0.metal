#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_q8_0_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 32,  32>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 64,  64>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 96,  96>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 96,  64>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 128, 128>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 128, 96>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 192, 192>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 192, 128>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 256, 256>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 320, 256>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 512, 512>;
template [[host_name("kernel_flash_attn_ext_q8_0_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0, 576, 512>;

// fork (modelai): mixed K/V type pairs (high-precision K, smaller V and the reverse); see
// ggml_metal_flash_attn_ext_supported_type_pair(). Vec kernels use the baseline tuning (no _qN_neN suffix).
// These live in the q8_0 libraries because every pair has q8_0 on one side.
#define FA_EXT_MIXED_TEMPLATE(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, DK, DV) \
template [[host_name("kernel_flash_attn_ext_" #KNAME "_" #VNAME "_dk" #DK "_dv" #DV)]] \
kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, KTYPE, KNL, KDEQ, VTYPE, VNL, VDEQ, DK, DV>;

#define FA_EXT_MIXED_DIMS(M, KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 32, 32) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 64, 64) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 96, 96) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 96, 64) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 128, 128) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 128, 96) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 192, 192) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 192, 128) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 256, 256) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 320, 256) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 512, 512) \
M(KNAME, KTYPE, KNL, KDEQ, VNAME, VTYPE, VNL, VDEQ, 576, 512)

// Mixed q8_0 + q4/q5 pairs preserve the practical "high-K, smaller-V" cache configurations on Metal.
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q8_0, block_q8_0, 2, dequantize_q8_0, q4_0, block_q4_0, 2, dequantize_q4_0)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q4_0, block_q4_0, 2, dequantize_q4_0, q8_0, block_q8_0, 2, dequantize_q8_0)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q8_0, block_q8_0, 2, dequantize_q8_0, q4_1, block_q4_1, 2, dequantize_q4_1)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q4_1, block_q4_1, 2, dequantize_q4_1, q8_0, block_q8_0, 2, dequantize_q8_0)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q8_0, block_q8_0, 2, dequantize_q8_0, q5_0, block_q5_0, 2, dequantize_q5_0)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q5_0, block_q5_0, 2, dequantize_q5_0, q8_0, block_q8_0, 2, dequantize_q8_0)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q8_0, block_q8_0, 2, dequantize_q8_0, q5_1, block_q5_1, 2, dequantize_q5_1)
FA_EXT_MIXED_DIMS(FA_EXT_MIXED_TEMPLATE, q5_1, block_q5_1, 2, dequantize_q5_1, q8_0, block_q8_0, 2, dequantize_q8_0)

#undef FA_EXT_MIXED_DIMS
#undef FA_EXT_MIXED_TEMPLATE

#undef FA_TYPES
