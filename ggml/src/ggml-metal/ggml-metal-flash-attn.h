#pragma once

#include "ggml.h"

// Head shapes instantiated by the Metal attention kernel libraries.
static inline bool ggml_metal_flash_attn_ext_supported_shape(enum ggml_type type_k, int64_t dk, int64_t dv) {
    // All supported mixed pairs use 32-element quantization blocks for both K and V.
    if ((ggml_is_quantized(type_k) || type_k == GGML_TYPE_F8_E4M3) && (dk % 32 != 0 || dv % 32 != 0)) {
        return false;
    }

    switch (dk) {
        case 32: case 40: case 48: case 64: case 72: case 80: case 112: case 256: case 512:
            return dv == dk;
        case 96:  return dv == 96  || dv == 64;
        case 128: return dv == 128 || dv == 96;
        case 192: return dv == 192 || dv == 128;
        case 320: return dv == 256;
        case 576: return dv == 512;
        default:  return false;
    }
}

static inline bool ggml_metal_flash_attn_ext_supported_type(enum ggml_type type, bool has_bfloat) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            return true;
        case GGML_TYPE_BF16:
            return has_bfloat;
        default:
            return false;
    }
}

static inline bool ggml_metal_flash_attn_ext_supported_type_pair(
        enum ggml_type type_k,
        enum ggml_type type_v,
        bool has_bfloat) {
    if (!ggml_metal_flash_attn_ext_supported_type(type_k, has_bfloat) ||
        !ggml_metal_flash_attn_ext_supported_type(type_v, has_bfloat)) {
        return false;
    }

    if (type_k == type_v) {
        return true;
    }

    // Support the practical mixed quant pairs used to keep K at q8_0 while shrinking V more aggressively.
    return
        (type_k == GGML_TYPE_Q8_0 && (type_v == GGML_TYPE_Q4_0 || type_v == GGML_TYPE_Q4_1 ||
                                      type_v == GGML_TYPE_Q5_0 || type_v == GGML_TYPE_Q5_1)) ||
        (type_v == GGML_TYPE_Q8_0 && (type_k == GGML_TYPE_Q4_0 || type_k == GGML_TYPE_Q4_1 ||
                                      type_k == GGML_TYPE_Q5_0 || type_k == GGML_TYPE_Q5_1));
}
