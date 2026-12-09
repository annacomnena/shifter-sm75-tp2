cmake_minimum_required(VERSION 3.28)
project(ShifterEngine LANGUAGES NONE)
option(SHIFTER_BUILD_CUDA "Build native CUDA recipes" OFF)
option(SHIFTER_STAGE_BLACKWELL_WHEEL "Stage the optimized CUDA backend for a combined wheel" OFF)
option(SHIFTER_BUILD_HOST_TESTS "Build the accelerator-independent native host checks" OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(SHIFTER_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
if(SHIFTER_BUILD_CUDA OR SHIFTER_BUILD_HOST_TESTS)
  enable_language(CXX)
  add_library(shifter_native_host OBJECT
    src/shifter/native/host/file.cpp
    src/shifter/native/host/shared_library.cpp)
  target_compile_features(shifter_native_host PUBLIC cxx_std_20)
  target_include_directories(shifter_native_host PUBLIC "${SHIFTER_SOURCE_ROOT}/src")
  target_link_libraries(shifter_native_host PUBLIC ${CMAKE_DL_LIBS})
endif()
if(SHIFTER_BUILD_HOST_TESTS)
  enable_testing()
  add_executable(shifter_host_file_test tests/native/host_file.cpp)
  target_link_libraries(shifter_host_file_test PRIVATE shifter_native_host)
  add_test(NAME host_file COMMAND shifter_host_file_test "${CMAKE_CURRENT_BINARY_DIR}/host-test-file")
endif()
if(SHIFTER_BUILD_CUDA)
  enable_language(C CXX)
  set(SHIFTER_NATIVE_BUILD_MODELS ON CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(CMAKE_INSTALL_RPATH "$ORIGIN")
  set(cuda_install_dir shifter)
  if(SHIFTER_STAGE_BLACKWELL_WHEEL)
    if(NOT SKBUILD OR NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^120a(-real)?$")
      message(FATAL_ERROR "Blackwell wheel staging requires a dedicated 120a wheel build")
    endif()
    set(cuda_install_dir shifter/_cuda_sm120a)
  endif()
  add_subdirectory(cmake/cuda cuda)
  if(SKBUILD)
    include(cmake/cuda/Wheel.cmake)
  endif()
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cuda/component.json DESTINATION shifter/recipes/types/cuda)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  set(native_includes src "${SHIFTER_QUANT_CUDA_INCLUDE_DIR}" ${CMAKE_CURRENT_BINARY_DIR}/cuda/generated)
  add_library(shifter_cuda_recipe STATIC src/shifter/recipes/shifter/qwen3_5/cuda.cpp)
  target_compile_features(shifter_cuda_recipe PRIVATE cxx_std_20)
  target_include_directories(shifter_cuda_recipe PUBLIC ${native_includes})
  target_link_libraries(shifter_cuda_recipe PUBLIC shifter_native_model_execution shifter_native_pquant_e0)
  add_executable(shifter_native_recipe_contract EXCLUDE_FROM_ALL tests/native/recipe_contract.cpp)
  target_compile_features(shifter_native_recipe_contract PRIVATE cxx_std_20)
  target_link_libraries(shifter_native_recipe_contract PRIVATE shifter_cuda_recipe)
  add_executable(shifter_balanced_three_projection EXCLUDE_FROM_ALL tests/native/balanced_three_projection.cpp)
  target_compile_features(shifter_balanced_three_projection PRIVATE cxx_std_20)
  target_include_directories(shifter_balanced_three_projection PRIVATE ${native_includes})
  target_link_libraries(shifter_balanced_three_projection PRIVATE shifter_native_ops shifter_native_core shifter_native_pquant_e0)
  # Needs two GPUs. The allreduce ends in a device-side spin barrier, so it must
  # run under a wall-clock timeout (tools/safe_run.sh --timeout).
  add_executable(shifter_p2p_allreduce_probe EXCLUDE_FROM_ALL tests/native/p2p_allreduce_probe.cpp)
  target_compile_features(shifter_p2p_allreduce_probe PRIVATE cxx_std_20)
  target_include_directories(shifter_p2p_allreduce_probe PRIVATE ${native_includes})
  target_link_libraries(shifter_p2p_allreduce_probe PRIVATE shifter_native_ops shifter_native_core)
  # Geometry-only: no device, no kernel. Reads an artifact produced by
  # tools/gen_tp_shard_artifact.py and checks the sharded shape contract.
  add_executable(shifter_tp_shard_probe EXCLUDE_FROM_ALL tests/native/tp_shard_probe.cpp)
  target_compile_features(shifter_tp_shard_probe PRIVATE cxx_std_20)
  target_include_directories(shifter_tp_shard_probe PRIVATE ${native_includes})
  target_link_libraries(shifter_tp_shard_probe PRIVATE shifter_native_model_loading)

  # Which S8 GEMM path actually serves the shapes prefill issues. Written while
  # chasing transpose_s8: the honest answer is "CUTLASS handles them all, but
  # production still transposes because that is faster."
  add_executable(shifter_s8_path_probe EXCLUDE_FROM_ALL tests/native/s8_path_probe.cpp)
  target_compile_features(shifter_s8_path_probe PRIVATE cxx_std_20)
  target_include_directories(shifter_s8_path_probe PRIVATE ${native_includes})
  target_link_libraries(shifter_s8_path_probe PRIVATE shifter_native_ops shifter_native_pquant_e0)

  # Peak INT4 Tensor Core throughput. Bounds what the three-product MLP path
  # can possibly reach, separating "kernel is slow" from "algorithm needs three
  # passes". Also the source of the corrected 237 TOPS figure.
  add_executable(shifter_sm75_s4_peak_probe EXCLUDE_FROM_ALL tests/native/sm75_s4_peak_probe.cpp)
  target_compile_features(shifter_sm75_s4_peak_probe PRIVATE cxx_std_20)
  target_include_directories(shifter_sm75_s4_peak_probe PRIVATE ${native_includes})
  # sm75_s4_gemm_strided is defined in the e0 codec library; ops only references it.
  target_link_libraries(shifter_sm75_s4_peak_probe PRIVATE shifter_native_ops shifter_native_pquant_e0)
  # Peak INT8 Tensor Core throughput. Bounds the A8 path (attention and GDN
  # projections) and separates GEMM efficiency from quantize/finish overhead.
  add_executable(shifter_sm75_s8_peak_probe EXCLUDE_FROM_ALL tests/native/sm75_s8_peak_probe.cpp)
  target_compile_features(shifter_sm75_s8_peak_probe PRIVATE cxx_std_20)
  target_include_directories(shifter_sm75_s8_peak_probe PRIVATE ${native_includes})
  target_link_libraries(shifter_sm75_s8_peak_probe PRIVATE shifter_native_ops shifter_native_pquant_e0)

  pybind11_add_module(_cuda
    src/shifter/recipes/types/cuda/bindings/cuda.cpp
    src/shifter/processing/cuda/native/binding.cpp)
  target_compile_features(_cuda PRIVATE cxx_std_20)
  target_include_directories(_cuda PRIVATE ${native_includes})
  target_link_libraries(_cuda PRIVATE shifter_cuda_recipe)
  set_target_properties(_cuda PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}")
  install(TARGETS _cuda LIBRARY DESTINATION ${cuda_install_dir})
  install(TARGETS shifter_native_core shifter_native_cpu shifter_native_ops shifter_native_pquant_e0
    LIBRARY DESTINATION ${cuda_install_dir})
endif()
add_custom_target(shifter_package)
if(TARGET _cuda)
  add_dependencies(shifter_package _cuda)
endif()
