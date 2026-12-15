# The compiled part of jaxpower: the Python extension jaxpower._cuda, which holds the XLA FFI handlers of the CUDA
# kernels in csrc/ (painting and reading of jaxpower.resamplers with backend='cuda').
#
# Built by pip (scikit-build-core, see pyproject.toml):
#
#     pip install .
#
# or in place, for a checkout on the PYTHONPATH (the extension is then written into jaxpower/):
#
#     cmake -S . -B build -DPython_EXECUTABLE=$(which python) && cmake --build build
#
# On Perlmutter, on a GPU node: module load cudatoolkit/13.0 first, and -DCMAKE_CXX_COMPILER=g++.
# Without a CUDA compiler the extension is skipped: jaxpower then runs without backend='cuda'.

cmake_minimum_required(VERSION 3.18)
project(jaxpower LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(WARNING "no CUDA compiler: jaxpower is installed without its CUDA extension")
    return()
endif()
# Overridable with -DCMAKE_CUDA_ARCHITECTURES; 80 is the A100 of Perlmutter
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)

set(PYBIND11_FINDPYTHON ON)
if(NOT SKBUILD AND NOT DEFINED pybind11_DIR)
    # Outside pip, the CMake files of the pybind11 Python package
    execute_process(
        COMMAND "${Python_EXECUTABLE}" "-m" "pybind11" "--cmakedir"
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE pybind11_DIR)
endif()
find_package(pybind11 CONFIG REQUIRED)
# The XLA FFI headers come with jax
execute_process(
    COMMAND "${Python_EXECUTABLE}" "-c" "from jax import ffi; print(ffi.include_dir())"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE XLA_DIR RESULT_VARIABLE XLA_RESULT)
if(NOT XLA_RESULT EQUAL 0)
    message(FATAL_ERROR "jax.ffi.include_dir() failed with ${Python_EXECUTABLE}: is jax importable?")
endif()
message(STATUS "XLA FFI headers: ${XLA_DIR}")

pybind11_add_module(jaxpower_cuda csrc/bind.cpp csrc/resample.cu)
set_target_properties(jaxpower_cuda PROPERTIES OUTPUT_NAME _cuda)
target_include_directories(jaxpower_cuda PRIVATE ${XLA_DIR})
target_compile_options(jaxpower_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
if(NOT SKBUILD)
    # in place, next to the Python sources
    set_target_properties(jaxpower_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/jaxpower)
endif()
install(TARGETS jaxpower_cuda LIBRARY DESTINATION jaxpower)
