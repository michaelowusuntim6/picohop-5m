cmake_minimum_required(VERSION 3.16)
project(picohop5m LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# This target is an Ivy Bridge i5-3210M: -march=native yields AVX1/F16C but
# never AVX2/AVX-512. All SIMD code must therefore have a scalar fallback.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")

find_package(Threads REQUIRED)

add_compile_options(-Wall -Wextra -pthread)
add_compile_definitions(_POSIX_C_SOURCE=200809L)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")

set(PICOHOP_CORE_SOURCES
  cpp/src/tokenizer.cpp
  cpp/src/mmap_loader.cpp
  cpp/src/fp8_kv.cpp
  cpp/src/kv_cache.cpp
  cpp/src/model.cpp
  cpp/src/gemm.cpp
  cpp/src/kernels.cpp
  cpp/src/thread_pool.cpp
  cpp/src/backward.cpp
)

add_library(picohop_core STATIC ${PICOHOP_CORE_SOURCES})
target_include_directories(picohop_core PUBLIC "${CMAKE_SOURCE_DIR}/cpp/include")
target_link_libraries(picohop_core PUBLIC Threads::Threads)

add_executable(prep_data cpp/src/prep_data.cpp)
target_link_libraries(prep_data PRIVATE picohop_core)

add_executable(infer cpp/src/infer.cpp)
target_link_libraries(infer PRIVATE picohop_core)

add_executable(train cpp/src/train.cpp)
target_link_libraries(train PRIVATE picohop_core)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE picohop_core)

add_executable(test_kv_cache tests/test_kv_cache.cpp)
target_link_libraries(test_kv_cache PRIVATE picohop_core)

add_executable(test_gemm tests/test_gemm.cpp)
target_link_libraries(test_gemm PRIVATE picohop_core)

add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE picohop_core)

add_executable(test_backward tests/test_backward.cpp)
target_link_libraries(test_backward PRIVATE picohop_core)

add_executable(test_gla_ref tests/gla_ref_double.cpp)
target_link_libraries(test_gla_ref PRIVATE picohop_core)

enable_testing()
add_test(NAME tokenizer COMMAND test_tokenizer)
add_test(NAME kv_cache COMMAND test_kv_cache)
add_test(NAME gemm COMMAND test_gemm)
