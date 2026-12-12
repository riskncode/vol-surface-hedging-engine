cmake_minimum_required(VERSION 3.18...3.30)
project(volengine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# -march=native is opt-in-by-detection: it is enabled only when the compiler
# accepts it AND VOLENGINE_NATIVE is ON. CI wheels and shared Colab images can
# set VOLENGINE_NATIVE=OFF to avoid illegal-instruction crashes when a binary
# built on one CPU runs on another.
option(VOLENGINE_NATIVE "Compile with -march=native when supported" ON)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# pybind11: prefer the CMake config shipped with the pip package. Under
# scikit-build-core it is found through the cmake.prefix entry point; as a
# fallback ask the interpreter for its location.
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE _pybind11_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _pybind11_rc)
  if(_pybind11_rc EQUAL 0)
    list(APPEND CMAKE_PREFIX_PATH "${_pybind11_dir}")
  endif()
  find_package(pybind11 CONFIG REQUIRED)
endif()

find_package(Threads REQUIRED)

pybind11_add_module(_volengine_cpp
  src/bindings.cpp
  src/iv_solver.cpp
  src/heston_cos.cpp
  src/sabr_hagan.cpp
  src/qe_simulator.cpp)

target_include_directories(_volengine_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(_volengine_cpp PRIVATE Threads::Threads)
target_compile_features(_volengine_cpp PRIVATE cxx_std_20)

include(CheckCXXCompilerFlag)
if(MSVC)
  target_compile_options(_volengine_cpp PRIVATE /O2 /W4)
else()
  # No -ffast-math: the IV solver and COS sums rely on IEEE semantics
  # (erfc tails, NaN propagation) for the 1e-12 Python parity gate.
  target_compile_options(_volengine_cpp PRIVATE -O3 -Wall -Wextra -Wpedantic)
  if(VOLENGINE_NATIVE)
    check_cxx_compiler_flag("-march=native" VOLENGINE_HAS_MARCH_NATIVE)
    if(VOLENGINE_HAS_MARCH_NATIVE)
      target_compile_options(_volengine_cpp PRIVATE -march=native)
      message(STATUS "volengine: -march=native enabled")
    else()
      message(STATUS "volengine: -march=native not supported; using generic tuning")
    endif()
  endif()
endif()

install(TARGETS _volengine_cpp LIBRARY DESTINATION volengine)
