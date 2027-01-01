find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-ngram-map.cpp) # fork (modelai)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)
    # fork (modelai)
    llama_build_and_test(test-unicode-split.cpp)
    llama_build(test-server-common.cpp)
    target_link_libraries(test-server-common PRIVATE server-context)
    llama_test(test-server-common WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    if (GGML_METAL)
        llama_build_and_test(test-metal-flash-attn-types.cpp)
    endif()

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
# fork (modelai): PLM on every device, with flash attention in the default mode
llama_test(test-llama-archs NAME test-llama-archs-plm LABEL "main behavior backend" ARGS -a plm -s 1)
# fork (modelai): upstream runs this one only from a workflow. The shift of compacted tokens uses the same code
llama_test(test-llama-archs NAME test-llama-archs-kv-shift LABEL "main behavior backend" ARGS --kv-shift -s 1)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

# fork (modelai): chameleon decodes a prompt without outputs, see test_chameleon_no_outputs
llama_test(test-llama-archs NAME test-llama-archs-chameleon LABEL "main behavior backend" ARGS -a chameleon -s 1)

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# fork (modelai): compaction support gate on generated models
# (uses internal functions, which Windows shared builds do not export)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build(test-kv-compact-arch-gate.cpp)
    target_include_directories(test-kv-compact-arch-gate PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-kv-compact-arch-gate
        LABEL main
        ARGS "${MODEL_DIR}/qwen4exp-moe.gguf" "${MODEL_DIR}/qwen35-dense.gguf" "${MODEL_DIR}/deepseek2-moe.gguf"
             "${MODEL_DIR}/inkling2-moe.gguf" "${MODEL_DIR}/qwen4exp-qsa-no-ple.gguf" "${MODEL_DIR}/qwen4exp-dense-no-ple.gguf"
             "${MODEL_DIR}/lfm2-dense.gguf" "${MODEL_DIR}/llama-dense.gguf" "${MODEL_DIR}/laguna-moe.gguf"
    )
    set_tests_properties(test-kv-compact-arch-gate PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_METAL_DEVICES=2" # split mode tensor needs two GPUs, Metal can emulate them
    )

    # every architecture that the gate accepts gives the right logits after a compaction
    llama_build(test-kv-compact-archs.cpp)
    target_include_directories(test-kv-compact-archs PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-kv-compact-archs
        LABEL main
        ARGS --models "${MODEL_DIR}"
    )
    set_tests_properties(test-kv-compact-archs PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    # the methods that decode leave the rest of the memory as it was
    llama_test(
        test-kv-compact-archs
        NAME test-kv-compact-archs-decoding
        LABEL main
        ARGS --models "${MODEL_DIR}" --decoding
    )
    set_tests_properties(test-kv-compact-archs-decoding PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # a state load replaces live cells and compacted tokens together: plain, iSWA, hybrid and hybrid iSWA caches. A load that
    # fails leaves no part of its state, in every kind of memory: also DSA, DSA iSWA, MSA, DeepSeek V4, hybrid with an indexer
    # and recurrent
    llama_build(test-kv-compact-state-load.cpp)
    target_include_directories(test-kv-compact-state-load PRIVATE ${PROJECT_SOURCE_DIR})
    foreach(model llama-dense gemma3-dense qwen35-dense lfm3-dense deepseek32-moe dots3note-moe minimax-m3-moe deepseek4-moe qwen4exp-moe mamba-dense)
        llama_test(
            test-kv-compact-state-load
            NAME test-kv-compact-state-load-${model}
            LABEL main
            ARGS "${MODEL_DIR}/${model}.gguf"
        )
        set_tests_properties(test-kv-compact-state-load-${model} PROPERTIES
            FIXTURES_REQUIRED generate-models
        )
    endforeach()

    # every token of a decode call with several ubatches attends to its whole sliding window
    llama_build(test-kv-cache-ubatches.cpp)
    llama_test(
        test-kv-cache-ubatches
        LABEL main
        ARGS "${MODEL_DIR}/gemma3-dense.gguf" "${MODEL_DIR}/exaone4-dense.gguf" "${MODEL_DIR}/llama-dense.gguf"
    )
    # the GELU table of the CPU makes the rounding of Gemma 4 larger, see the test
    llama_test(
        test-kv-cache-ubatches
        NAME test-kv-cache-ubatches-gemma4
        LABEL main
        ARGS -d 3e-3 "${MODEL_DIR}/gemma4-dense.gguf"
    )
    set_tests_properties(test-kv-cache-ubatches test-kv-cache-ubatches-gemma4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # a save that fails leaves the last good file
    llama_build(test-state-file.cpp)
    target_include_directories(test-state-file PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-state-file
        LABEL main
        ARGS "${MODEL_DIR}/llama-dense.gguf"
    )
    set_tests_properties(test-state-file PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # llama_memory_seq_cp() on every kind of memory, also next to a recurrent state that was rolled back
    llama_build(test-seq-cp.cpp)
    target_include_directories(test-seq-cp PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-seq-cp
        LABEL main
        ARGS "${MODEL_DIR}/llama-dense.gguf" "${MODEL_DIR}/gemma3-dense.gguf" "${MODEL_DIR}/qwen35-dense.gguf" "${MODEL_DIR}/nemotron_h-dense.gguf"
             "${MODEL_DIR}/jamba-dense.gguf" "${MODEL_DIR}/lfm3-dense.gguf" "${MODEL_DIR}/inkling2-moe.gguf" "${MODEL_DIR}/qwen4exp-dense-no-ple.gguf"
             "${MODEL_DIR}/mamba2-dense.gguf" "${MODEL_DIR}/deepseek4-moe.gguf" "${MODEL_DIR}/deepseek41-moe.gguf" "${MODEL_DIR}/deepseek32-moe.gguf"
             "${MODEL_DIR}/dots3note-moe.gguf" "${MODEL_DIR}/minimax-m3-moe.gguf" "${MODEL_DIR}/kimi-linear-moe.gguf" "${MODEL_DIR}/minimax-01-moe.gguf"
    )
    set_tests_properties(test-seq-cp PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # the sequence operations on a compacted sequence, against the same history without a compaction
    llama_build(test-kv-compact-seq-ops.cpp)
    target_include_directories(test-kv-compact-seq-ops PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-kv-compact-seq-ops
        LABEL main
        ARGS "${MODEL_DIR}/llama-dense.gguf" "${MODEL_DIR}/gemma3-dense.gguf" "${MODEL_DIR}/qwen35-dense.gguf" "${MODEL_DIR}/lfm3-dense.gguf"
    )
    set_tests_properties(test-kv-compact-seq-ops PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # the memory of compacted tokens: KV cache, iSWA, hybrid, hybrid iSWA, ALiBi, and graphs that need the most memory for a single
    # sequence (MiniMax-01). Also such a model that cannot be compacted (Kimi Linear), and an encode (LLaDA). Without a model: next to
    # the MoE cache
    llama_build(test-kv-compact-memory.cpp)
    target_include_directories(test-kv-compact-memory PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-kv-compact-memory
        NAME test-kv-compact-memory-moe-cache
        LABEL main
    )
    foreach(arch llama-dense gemma3-dense qwen35-dense lfm3-dense bloom-dense minimax-01-moe kimi-linear-moe llada-dense)
        llama_test(
            test-kv-compact-memory
            NAME test-kv-compact-memory-${arch}
            LABEL main
            ARGS "${MODEL_DIR}/${arch}.gguf"
        )
        set_tests_properties(test-kv-compact-memory-${arch} PROPERTIES
            FIXTURES_REQUIRED generate-models
        )
    endforeach()
    # random ubatches for models that need more plans than most: the last layers of Gemma 4 compute the outputs only, the last one of Beam
    # does not choose expert groups without outputs, recurrent layers have a row for each token of a sequence, Metis 16 has several
    # for each token, and gpt-oss has biases with a row for each expert and token
    set(models_random beam-moe jamba-dense metis16-moe plamo2-dense gpt-oss-moe)
    list(TRANSFORM models_random REPLACE "(.+)" "${MODEL_DIR}/\\1.gguf")
    llama_test(
        test-kv-compact-memory
        NAME test-kv-compact-memory-random
        LABEL main
        ARGS --random 20 1 ${models_random}
    )
    llama_test(
        test-kv-compact-memory
        NAME test-kv-compact-memory-random-gemma4
        LABEL main
        ARGS --random 20 1 "${MODEL_DIR}/gemma4-dense.gguf"
    )
    set_tests_properties(test-kv-compact-memory-random test-kv-compact-memory-random-gemma4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    # compaction of a target whose KV cells a draft context reads
    llama_build(test-kv-compact-draft.cpp)
    target_include_directories(test-kv-compact-draft PRIVATE ${PROJECT_SOURCE_DIR})
    llama_test(
        test-kv-compact-draft
        LABEL main
        ARGS "${MODEL_DIR}/gemma4-dense.gguf"
    )
    set_tests_properties(test-kv-compact-draft PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endif()

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
unset(LLAMA_TEST_NAME)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)

llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

# fork (modelai): upstream only builds test-backend-ops; keep it in the gate, it covers the
# Metal mixed K/V flash-attention cases
llama_test(test-backend-ops)

# fork (modelai): KV compaction unit tests
llama_build_and_test(test-kv-compacted-prefix.cpp)
target_include_directories(test-kv-compacted-prefix PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compact-plans.cpp)
target_include_directories(test-kv-compact-plans PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compacted-prefix-exec.cpp)
target_include_directories(test-kv-compacted-prefix-exec PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compact-solver.cpp)
target_include_directories(test-kv-compact-solver PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compact-solver-metal.cpp)
target_include_directories(test-kv-compact-solver-metal PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compact-self-study.cpp)
target_include_directories(test-kv-compact-self-study PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compact-features.cpp)
target_include_directories(test-kv-compact-features PRIVATE ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-kv-compact-imrope.cpp)
target_include_directories(test-kv-compact-imrope PRIVATE ${PROJECT_SOURCE_DIR})


llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-cpu-buffer-types.cpp LABEL "main behavior backend" LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

llama_build_and_test(test-state-restore-compacted-prefix.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-state-restore-compacted-prefix PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-state-restore-compacted-prefix PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compacted-prefix-pack.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compacted-prefix-pack PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compacted-prefix-pack PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compact-quality.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-quality PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-quality PROPERTIES FIXTURES_REQUIRED test-download-model)

# the same quality bar for the pipelines that fit beta and V (the default run above is select, zero beta).
# nonuniform refuses a target below 2 tokens per KV head (stories15M: 72), so at 4x and 8x its run checks the refusal
foreach(mode SOLVER OMP CHUNKED ON_POLICY NONUNIFORM)
    string(TOLOWER "${mode}" mode_name)
    string(REPLACE "_" "-" mode_name "${mode_name}")
    llama_test(test-kv-compact-quality NAME test-kv-compact-quality-${mode_name} LABEL "model" ARGS -m "${MODEL_DEST}")
    set_tests_properties(test-kv-compact-quality-${mode_name} PROPERTIES
        ENVIRONMENT "USE_${mode}=1"
        FIXTURES_REQUIRED test-download-model)
endforeach()

# an F32 KV cache: the compacted rows are stored without conversion (F32 has no from_float_ref)
llama_test(test-kv-compact-quality NAME test-kv-compact-quality-f32-cache LABEL "model" ARGS -m "${MODEL_DEST}" -ctk f32 -ctv f32)
set_tests_properties(test-kv-compact-quality-f32-cache PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compact-quality-multi.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-quality-multi PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-quality-multi PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compact-pipeline-integration.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-pipeline-integration PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-pipeline-integration PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compact-exhaustion.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-exhaustion PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-exhaustion PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compact-parallel-slots.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-parallel-slots PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-parallel-slots PROPERTIES FIXTURES_REQUIRED test-download-model)

# compaction on a cache shared by several sequences (the server's default -np auto): reclaim,
# no prefix attended twice, other sequences untouched
llama_build_and_test(test-kv-compact-shared-cache.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-shared-cache PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-shared-cache PROPERTIES FIXTURES_REQUIRED test-download-model)
# the same on generated models: plain KV cache, iSWA, hybrid, hybrid iSWA
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    foreach(arch llama-dense gemma3-dense qwen35-dense lfm3-dense)
        llama_test(test-kv-compact-shared-cache NAME test-kv-compact-shared-cache-${arch} LABEL main
            ARGS -m "${MODEL_DIR}/${arch}.gguf")
        set_tests_properties(test-kv-compact-shared-cache-${arch} PROPERTIES FIXTURES_REQUIRED generate-models)
    endforeach()
    # a quantized cache: a non-zero beta needs V in F32, and a K-shift rotates K in F32
    llama_test(test-kv-compact-shared-cache NAME test-kv-compact-shared-cache-q8_0 LABEL main
        ARGS -m "${MODEL_DIR}/llama-dense.gguf" -ctk q8_0 -ctv q8_0 -fa on)
    set_tests_properties(test-kv-compact-shared-cache-q8_0 PROPERTIES FIXTURES_REQUIRED generate-models)
endif()

llama_build_and_test(test-kv-compact-quality-gate.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-quality-gate PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-quality-gate PROPERTIES FIXTURES_REQUIRED test-download-model)

# compacted-prefix beta enters the logits after the softmax scale, as the solver fits it
llama_build_and_test(test-kv-compact-beta-units.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-beta-units PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-beta-units PROPERTIES FIXTURES_REQUIRED test-download-model)

# the same identities on generated models, one per attention input that carries a compacted prefix:
# KV cache with GQA, iSWA, hybrid (attention + recurrent), hybrid iSWA, and ALiBi
# (uses internal functions, which Windows shared builds do not export)
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    foreach(arch llama-dense gemma3-dense qwen35-dense lfm3-dense bloom-dense)
        llama_test(test-kv-compact-beta-units NAME test-kv-compact-beta-units-${arch} LABEL main
            ARGS -m "${MODEL_DIR}/${arch}.gguf")
        set_tests_properties(test-kv-compact-beta-units-${arch} PROPERTIES FIXTURES_REQUIRED generate-models)
    endforeach()
endif()

# F-C-12: register model-dependent tests (previously built but never registered)
llama_build_and_test(test-kv-compact-workload.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-workload PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-workload PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compact-longctx.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compact-longctx PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compact-longctx PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-kv-compacted-prefix-perf.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
target_include_directories(test-kv-compacted-prefix-perf PRIVATE ${PROJECT_SOURCE_DIR})
set_tests_properties(test-kv-compacted-prefix-perf PROPERTIES FIXTURES_REQUIRED test-download-model)


if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# fork (modelai): the compaction tests still use the llama_batch / llama_decode API that upstream
# deprecated in favor of llama_batch_ext / llama_process (#32306). TODO: migrate them.
foreach(t
        test-state-restore-compacted-prefix test-kv-compacted-prefix-pack test-kv-compact-quality
        test-kv-compact-quality-multi test-kv-compact-pipeline-integration test-kv-compact-exhaustion
        test-kv-compact-parallel-slots test-kv-compact-shared-cache test-kv-compact-quality-gate test-kv-compact-workload
        test-kv-compact-longctx test-kv-compacted-prefix-perf test-kv-compact-beta-units)
    if (TARGET ${t} AND NOT MSVC)
        target_compile_options(${t} PRIVATE -Wno-deprecated-declarations)
    endif()
endforeach()
