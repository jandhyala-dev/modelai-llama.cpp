set(BUILD_NUMBER 0)
set(BUILD_COMMIT "unknown")
set(BUILD_COMPILER "unknown")
set(BUILD_TARGET "unknown")
set(MODELAI_UPSTREAM_BASE_COMMIT "unknown")
# upstream's build number (commit count) of that base: upstream names its releases b<N>
set(MODELAI_UPSTREAM_BUILD_NUMBER "")

# Look for git
find_package(Git)
if(NOT Git_FOUND)
    find_program(GIT_EXECUTABLE NAMES git git.exe)
    if(GIT_EXECUTABLE)
        set(Git_FOUND TRUE)
        message(STATUS "Found Git: ${GIT_EXECUTABLE}")
    else()
        message(WARNING "Git not found. Build info will not be accurate.")
    endif()
endif()

# Get the commit count and hash
if(Git_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE HEAD
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE RES
    )
    if (RES EQUAL 0)
        set(BUILD_COMMIT ${HEAD})
    endif()

    set(UPSTREAM_BASE "")
    if(DEFINED ENV{MODELAI_UPSTREAM_BASE_COMMIT} AND NOT "$ENV{MODELAI_UPSTREAM_BASE_COMMIT}" STREQUAL "")
        set(MODELAI_UPSTREAM_BASE_COMMIT "$ENV{MODELAI_UPSTREAM_BASE_COMMIT}")
        set(UPSTREAM_BASE "$ENV{MODELAI_UPSTREAM_BASE_COMMIT}")
    else()
        foreach(UPSTREAM_REF
                origin/upstream-master
                refs/remotes/origin/upstream-master
                upstream-master
                refs/heads/upstream-master)
            # the last upstream commit merged into HEAD: the ref's tip is ahead of it while a sync is in progress
            execute_process(
                COMMAND ${GIT_EXECUTABLE} merge-base HEAD ${UPSTREAM_REF}
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                OUTPUT_VARIABLE UPSTREAM_BASE
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE RES
                ERROR_QUIET
            )
            if (RES EQUAL 0)
                execute_process(
                    COMMAND ${GIT_EXECUTABLE} rev-parse --short ${UPSTREAM_BASE}
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                    OUTPUT_VARIABLE UPSTREAM_HEAD
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE RES
                )
                if (RES EQUAL 0)
                    set(MODELAI_UPSTREAM_BASE_COMMIT ${UPSTREAM_HEAD})
                    break()
                endif()
            endif()
            set(UPSTREAM_BASE "")
        endforeach()
    endif()

    if(NOT "${UPSTREAM_BASE}" STREQUAL "")
        # a shallow clone counts only the history it fetched, which is no upstream build number
        execute_process(
            COMMAND ${GIT_EXECUTABLE} rev-parse --is-shallow-repository
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            OUTPUT_VARIABLE GIT_IS_SHALLOW
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(NOT GIT_IS_SHALLOW STREQUAL "true")
            execute_process(
                COMMAND ${GIT_EXECUTABLE} rev-list --count ${UPSTREAM_BASE}
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                OUTPUT_VARIABLE UPSTREAM_COUNT
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE RES
                ERROR_QUIET
            )
            if (RES EQUAL 0)
                set(MODELAI_UPSTREAM_BUILD_NUMBER ${UPSTREAM_COUNT})
            endif()
        endif()
    endif()

    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-list --count HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE COUNT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE RES
    )
    if (RES EQUAL 0)
        set(BUILD_NUMBER ${COUNT})
    endif()
endif()

set(BUILD_COMPILER "${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}")

if(CMAKE_VS_PLATFORM_NAME)
    set(BUILD_TARGET ${CMAKE_VS_PLATFORM_NAME})
else()
    set(BUILD_TARGET "${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
endif()
