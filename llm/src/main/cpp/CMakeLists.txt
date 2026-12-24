cmake_minimum_required(VERSION 3.22.1)
if (POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
project(hearsayllm)

set(CMAKE_CXX_STANDARD 17)
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

# Same reasoning as the whisper build: always optimize, even in debug APKs.
add_compile_options(-O3 -DNDEBUG)
if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_CPU_ARM_ARCH "armv8.2-a+fp16+dotprod" CACHE STRING "" FORCE)
    set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    set(GGML_VULKAN_SHADERC_SHARED OFF CACHE BOOL "" FORCE)
    if (GGML_VULKAN)
        # Android NDK 27.2 ships C Vulkan headers (VK_HEADER_VERSION 275) but not C++
        # vulkan/vulkan.hpp, which ggml-vulkan-types.h includes. Fetch matching Vulkan-Hpp.
        include(FetchContent)
        set(_VK_HPP_FETCH_ARGS
            URL "https://github.com/KhronosGroup/Vulkan-Hpp/archive/refs/tags/v1.3.275.tar.gz"
            SOURCE_SUBDIR unused
        )
        if (POLICY CMP0135)
            list(APPEND _VK_HPP_FETCH_ARGS DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        endif()
        FetchContent_Declare(vulkan_hpp ${_VK_HPP_FETCH_ARGS})
        FetchContent_MakeAvailable(vulkan_hpp)

        # ggml-vulkan builds vulkan-shaders-gen for the host via ExternalProject; pass
        # CMAKE_MAKE_PROGRAM explicitly because Android SDK's ninja is not on PATH.
        find_program(_VK_HOST_CC NAMES cc gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(_VK_HOST_CXX NAMES c++ g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
        if (NOT _VK_HOST_CC OR NOT _VK_HOST_CXX)
            message(FATAL_ERROR "Host C/C++ compiler not found for vulkan-shaders-gen")
        endif()
        file(WRITE "${CMAKE_BINARY_DIR}/vk-host-toolchain.cmake"
            "set(CMAKE_BUILD_TYPE Release)\n"
            "set(CMAKE_C_FLAGS -O2)\n"
            "set(CMAKE_CXX_FLAGS -O2)\n"
            "set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)\n"
            "set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY NEVER)\n"
            "set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE NEVER)\n"
            "set(CMAKE_C_COMPILER \"${_VK_HOST_CC}\")\n"
            "set(CMAKE_CXX_COMPILER \"${_VK_HOST_CXX}\")\n"
            "set(CMAKE_MAKE_PROGRAM \"${CMAKE_MAKE_PROGRAM}\" CACHE FILEPATH \"\" FORCE)\n"
        )
        set(GGML_VULKAN_SHADERS_GEN_TOOLCHAIN "${CMAKE_BINARY_DIR}/vk-host-toolchain.cmake" CACHE FILEPATH "" FORCE)
    endif()
    add_compile_options(-march=armv8.2-a+fp16+dotprod)
elseif (ANDROID_ABI STREQUAL "x86_64")
    set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    # Debug-only ABI (emulator). CI hosts have AVX2; without it inference crawls.
    add_compile_options(-mavx2 -mfma -mf16c)
else()
    set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
endif()

add_subdirectory(${LLAMA_DIR} llama)
if (TARGET ggml-vulkan AND DEFINED vulkan_hpp_SOURCE_DIR)
    target_include_directories(ggml-vulkan SYSTEM PRIVATE "${vulkan_hpp_SOURCE_DIR}")
endif()

add_library(hearsayllm SHARED llama_jni.cpp lfm3_audio_jni.cpp)
find_library(log-lib log)
target_link_libraries(hearsayllm llama mtmd ${log-lib})
# Keep this library's statically linked ggml private (whisper ships its own copy).
target_link_options(hearsayllm PRIVATE "-Wl,--exclude-libs,ALL")
