cmake_minimum_required(VERSION 3.20)
project(mapoc LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_compile_options(-Wall -Wextra)

include(FetchContent)
set(FETCHCONTENT_QUIET ON)
# KISS FFT (BSD-3-Clause): mixed-radix real FFT, caller-provided memory -> portable kernels
set(KISSFFT_DATATYPE float CACHE STRING "" FORCE)
set(KISSFFT_STATIC ON CACHE BOOL "" FORCE)
set(KISSFFT_TEST OFF CACHE BOOL "" FORCE)
set(KISSFFT_TOOLS OFF CACHE BOOL "" FORCE)
set(KISSFFT_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(KISSFFT_OPENMP OFF CACHE BOOL "" FORCE)
FetchContent_Declare(kissfft GIT_REPOSITORY https://github.com/mborgerding/kissfft.git GIT_TAG 131.1.0)
FetchContent_MakeAvailable(kissfft)

# ---- portable kernels (C99, no STL; candidates for Audio-DSP / SOF module adapters in Phase 2)
add_library(mapoc_kernels STATIC cpp/kernels/kfft.c cpp/kernels/aec_pbfdaf.c)
target_include_directories(mapoc_kernels PUBLIC cpp)
target_link_libraries(mapoc_kernels PRIVATE kissfft::kissfft m)

# ---- host library: core, io, modules, runner
add_library(mapoc_core STATIC
  cpp/core/wav_io.cpp
  cpp/io/sources.cpp
  cpp/aec/pbfdaf_aec.cpp
  cpp/pipeline/factory.cpp)
target_include_directories(mapoc_core PUBLIC cpp)
target_link_libraries(mapoc_core PUBLIC mapoc_kernels)

add_executable(mapoc_run cpp/app/mapoc_run.cpp)
target_link_libraries(mapoc_run PRIVATE mapoc_core)

# ---- tests
option(MAPOC_TESTS "build unit tests" ON)
if(MAPOC_TESTS)
  FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.15.2)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(mapoc_tests tests/cpp/test_runner.cpp tests/cpp/test_pbfdaf.cpp)
  target_link_libraries(mapoc_tests PRIVATE mapoc_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(mapoc_tests)
endif()
