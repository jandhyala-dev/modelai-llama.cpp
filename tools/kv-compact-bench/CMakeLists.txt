set(TARGET llama-kv-compact-bench)
add_executable(${TARGET} kv-compact-bench.cpp)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
# uses the llama_batch / llama_decode API deprecated upstream (#32306); TODO: migrate to llama_batch_ext
if (NOT MSVC)
    target_compile_options(${TARGET} PRIVATE -Wno-deprecated-declarations)
endif()
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
