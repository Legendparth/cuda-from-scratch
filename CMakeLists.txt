cmake_minimum_required(VERSION 3.22)

# RTX 3050 Laptop = GA107 = compute capability 8.6. Jetson Orin Nano = 8.7.
# Override with: cmake -B build -DCFS_CUDA_ARCH=87
# (A plain default is not enough: the conda cuda-nvcc package exports CUDAARCHS, which would
# otherwise make CMake build for every architecture.)
set(CFS_CUDA_ARCH 86 CACHE STRING "CUDA architecture to build for")
set(CMAKE_CUDA_ARCHITECTURES ${CFS_CUDA_ARCH})

project(cuda_from_scratch LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

# -lineinfo lets Nsight Compute map stalls back to your source lines.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")

set(RESULTS_DIR "${CMAKE_SOURCE_DIR}/results")
set(DATA_DIR "${CMAKE_SOURCE_DIR}/data")

function(add_bench name src)
  add_executable(${name} ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
  target_compile_definitions(${name} PRIVATE RESULTS_DIR="${RESULTS_DIR}" DATA_DIR="${DATA_DIR}")
  target_link_libraries(${name} PRIVATE CUDA::cudart ${ARGN})
endfunction()

add_bench(vector_add src/vector_add.cu)
add_bench(reduction  src/reduction.cu)
add_bench(transpose  src/transpose.cu)
add_bench(sgemm      src/sgemm.cu CUDA::cublas)
add_bench(conv2d     src/conv2d.cu)
add_bench(mlp        mlp/mlp.cu CUDA::cublas)

# Correctness tests: small sizes, exit code != 0 if any implemented version fails.
enable_testing()
add_test(NAME vector_add COMMAND vector_add 1000003)
add_test(NAME reduction  COMMAND reduction 1000003)
add_test(NAME transpose  COMMAND transpose 1000 777)
add_test(NAME sgemm      COMMAND sgemm 257)
add_test(NAME conv2d     COMMAND conv2d 513 311 5)
file(MAKE_DIRECTORY ${CMAKE_SOURCE_DIR}/test_results)
set_tests_properties(vector_add reduction transpose sgemm conv2d PROPERTIES
                     ENVIRONMENT "CFS_RESULTS_DIR=${CMAKE_SOURCE_DIR}/test_results")
