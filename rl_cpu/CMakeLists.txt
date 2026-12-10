cmake_minimum_required(VERSION 3.14)
project(rl_sampler LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Point this at the SAME llama.cpp checkout you used for convert_hf_to_gguf.py / llama-quantize.
set(LLAMA_DIR "$ENV{HOME}/llama.cpp" CACHE PATH "llama.cpp source dir")

# CPU only (Metal off on Apple Silicon, CUDA off on the GPU box)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA  OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_BLAS  OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(part TESTS TOOLS EXAMPLES SERVER COMMON)
    set(LLAMA_BUILD_${part} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${LLAMA_DIR} llama.cpp EXCLUDE_FROM_ALL)

add_executable(sampler sampler.cpp)
target_include_directories(sampler PRIVATE ${LLAMA_DIR}/vendor)
target_link_libraries(sampler PRIVATE llama)
