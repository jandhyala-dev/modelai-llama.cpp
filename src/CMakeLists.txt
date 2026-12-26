llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

# fork (modelai): the state files are replaced when their new version is complete
target_sources(llama PRIVATE llama-file-replace.cpp)
set_source_files_properties(llama-file-replace.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# KV cache compaction (arXiv:2602.16284 Attention Matching)
if (LLAMA_KV_COMPACTION)
    set(LLAMA_KV_COMPACTION_SOURCES
        llama-kv-compacted-prefix.cpp
        llama-kv-compacted-prefix-exec.cpp
        llama-kv-compact-api.cpp
        llama-kv-compact-budget.cpp
        llama-kv-compact-on-policy.cpp
        llama-kv-compact-pipeline.cpp
        llama-kv-compact-prefill-q.cpp
        llama-kv-compact-query.cpp
        llama-kv-compact-select.cpp
        llama-kv-compact-self-study.cpp
        llama-kv-compact-solver.cpp
    )
    target_sources(llama PRIVATE
        ${LLAMA_KV_COMPACTION_SOURCES}
        $<$<PLATFORM_ID:Darwin>:llama-kv-compact-solver-metal.mm>
    )
    # the unity build above is for model sources only; the compaction sources have file-local
    # helpers with the same names (e.g. dot_row) that collide when batched into one unit
    set_source_files_properties(${LLAMA_KV_COMPACTION_SOURCES} llama-kv-compact-solver-metal.mm
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

    # fork (modelai): prefill-Q capture and self-study still decode through the llama_batch /
    # llama_decode API that upstream deprecated in #32306. llama_batch_ext needs explicit
    # positions where llama_batch_get_one assigns them, so the migration is a behavior change
    # of its own; until then keep -Werror builds (CI) from failing on it. TODO: migrate.
    if (NOT MSVC)
        set_property(SOURCE llama-kv-compact-prefill-q.cpp llama-kv-compact-self-study.cpp
            APPEND PROPERTY COMPILE_OPTIONS -Wno-deprecated-declarations)
    endif()
    target_compile_definitions(llama PUBLIC LLAMA_KV_COMPACTION)

    # Link Accelerate framework on macOS for LAPACK sgels (V2 solver core)
    # Link Metal + Foundation for GPU solver (Phase 3)
    if (APPLE)
        find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
        find_library(METAL_FRAMEWORK Metal REQUIRED)
        find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
        target_link_libraries(llama PRIVATE
            ${ACCELERATE_FRAMEWORK}
            ${METAL_FRAMEWORK}
            ${FOUNDATION_FRAMEWORK})
        set_source_files_properties(llama-kv-compact-solver-metal.mm
            PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
