#pragma once

#include <cstdio>

int llama_build_number(void);

const char * llama_commit(void);
const char * llama_compiler(void);

const char * llama_build_target(void);
const char * llama_build_info(void);
extern const char * MODELAI_UPSTREAM_BASE_COMMIT;

void llama_print_build_info(const char *, FILE * = stderr);
