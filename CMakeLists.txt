cmake_minimum_required(VERSION 3.16)
# CMP0104: require explicit CUDA architectures (set early so CUDA targets get it)
cmake_policy(SET CMP0104 NEW)
project(libxvidgpu VERSION 0.43.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENABLE_CUDA "Build with CUDA GPU backend (NVIDIA)" ON)
option(BUILD_SHARED_LIBS "Build shared library" ON)

# Find CUDA Toolkit: help CMake and VS find the install path (Windows)
if(ENABLE_CUDA AND WIN32)
  if(DEFINED ENV{CUDA_PATH})
    set(CUDAToolkit_ROOT "$ENV{CUDA_PATH}" CACHE PATH "CUDA Toolkit root")
  elseif(NOT CUDAToolkit_ROOT)
    file(GLOB _cuda_roots "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*")
    list(GET _cuda_roots -1 _cuda_latest)
    if(_cuda_latest)
      set(CUDAToolkit_ROOT "${_cuda_latest}" CACHE PATH "CUDA Toolkit root")
    endif()
  endif()
endif()

# Find CUDA Toolkit first; if not found, fall back to CPU-only build
if(ENABLE_CUDA)
  find_package(CUDAToolkit QUIET)
  if(NOT CUDAToolkit_FOUND)
    set(ENABLE_CUDA OFF CACHE BOOL "CUDA Toolkit not found" FORCE)
    message(STATUS "CUDA Toolkit not found -- building without GPU. Install from https://developer.nvidia.com/cuda-downloads to enable NVIDIA GPU (e.g. RTX 4070 Ti).")
  endif()
endif()

# Library
add_library(xvidgpu
  src/encoder.cpp
  src/quadrant_bitstream.cpp
  src/dct_8x8.cpp
  src/idct_xvid.cpp
  src/quant.cpp
  src/mpeg4_syntax.cpp
  src/rate_control.cpp
  src/job.cpp
  src/avi_writer.cpp
  gpu/gpu_backend_null.cpp
)
target_include_directories(xvidgpu PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/gpu
)
target_compile_definitions(xvidgpu PRIVATE XVIDGPU_EXPORTS
  $<$<COMPILE_LANGUAGE:CXX>:XVIDGPU_VERSION="${PROJECT_VERSION}">)
target_sources(xvidgpu PRIVATE src/simd_avx2.cpp)
if(MSVC)
  set_source_files_properties(src/simd_avx2.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
endif()
set(XVIDGPU_FFMPEG_ROOT "C:/FFmpeg" CACHE PATH "Shared FFmpeg SDK with include, lib and bin")
if(EXISTS "${XVIDGPU_FFMPEG_ROOT}/include/libavcodec/avcodec.h" AND
   EXISTS "${XVIDGPU_FFMPEG_ROOT}/lib/avcodec.lib")
  target_sources(xvidgpu PRIVATE src/lavc_source.cpp)
  target_include_directories(xvidgpu PRIVATE "${XVIDGPU_FFMPEG_ROOT}/include")
  target_link_libraries(xvidgpu PRIVATE
    "${XVIDGPU_FFMPEG_ROOT}/lib/avformat.lib"
    "${XVIDGPU_FFMPEG_ROOT}/lib/avcodec.lib"
    "${XVIDGPU_FFMPEG_ROOT}/lib/avutil.lib"
    "${XVIDGPU_FFMPEG_ROOT}/lib/swscale.lib"
    "${XVIDGPU_FFMPEG_ROOT}/lib/swresample.lib")
  if(WIN32)
    target_link_libraries(xvidgpu PRIVATE bcrypt secur32 ole32 user32)
  endif()
  target_compile_definitions(xvidgpu PRIVATE XVIDGPU_LAVC)
  message(STATUS "In-process decode: FFmpeg at ${XVIDGPU_FFMPEG_ROOT}")
endif()
if(MSVC)
  target_compile_options(xvidgpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/openmp>)
else()
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(xvidgpu PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

if(ENABLE_CUDA)
  # Force CUDA compiler path so VS generator gets CudaToolkitDir (fixes "directory '' does not exist")
  if(CUDAToolkit_BIN_DIR AND EXISTS "${CUDAToolkit_BIN_DIR}/nvcc.exe")
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_BIN_DIR}/nvcc.exe" CACHE FILEPATH "CUDA compiler")
  elseif(CUDAToolkit_ROOT AND EXISTS "${CUDAToolkit_ROOT}/bin/nvcc.exe")
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_ROOT}/bin/nvcc.exe" CACHE FILEPATH "CUDA compiler")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_ARCHITECTURES 89 75)  # RTX 4070 Ti = sm_89; 75 for older GPUs
  target_sources(xvidgpu PRIVATE
    gpu/cuda/cuda_backend_cuda.cu
    gpu/cuda/me_dct_kernels.cu
  )
  set_property(TARGET xvidgpu PROPERTY CUDA_ARCHITECTURES 89 75)
  target_compile_definitions(xvidgpu PRIVATE XVIDGPU_CUDA_BUILD)
  target_compile_options(xvidgpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>)
  target_link_libraries(xvidgpu PRIVATE CUDA::cudart)
  message(STATUS "Building with CUDA (NVIDIA GPU)")
else()
  target_sources(xvidgpu PRIVATE gpu/cuda/cuda_backend.cpp)
  message(STATUS "Building without CUDA (CPU only)")
endif()

# Tests
enable_testing()
add_executable(tests_runner tests/runner.cpp)
target_link_libraries(tests_runner PRIVATE xvidgpu)
target_include_directories(tests_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME libxvidgpu_tests COMMAND tests_runner)

add_executable(test_bitstream tests/test_bitstream.cpp)
target_link_libraries(test_bitstream PRIVATE xvidgpu)
target_include_directories(test_bitstream PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME test_bitstream COMMAND test_bitstream)

add_executable(test_dct tests/test_dct.cpp)
target_link_libraries(test_dct PRIVATE xvidgpu)
target_include_directories(test_dct PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME test_dct COMMAND test_dct)

add_executable(test_compat tests/test_compat.cpp)
target_link_libraries(test_compat PRIVATE xvidgpu)
target_include_directories(test_compat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME test_compat COMMAND test_compat)

add_executable(test_sizes tests/test_sizes.cpp)
target_link_libraries(test_sizes PRIVATE xvidgpu)
target_include_directories(test_sizes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME test_sizes COMMAND test_sizes)

add_executable(test_ratecontrol tests/test_ratecontrol.cpp src/rate_control.cpp)
target_link_libraries(test_ratecontrol PRIVATE xvidgpu)
target_include_directories(test_ratecontrol PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME test_ratecontrol COMMAND test_ratecontrol)

# Demo: encode frames to file
add_executable(encode_demo examples/encode_demo.cpp)
target_link_libraries(encode_demo PRIVATE xvidgpu)
target_include_directories(encode_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# NVEncC-style CLI
add_executable(xvidgpuC examples/xvidgpuC.cpp)
target_link_libraries(xvidgpuC PRIVATE xvidgpu)
target_include_directories(xvidgpuC PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Simple test GUI (Win32): file pickers + progress bar
if(WIN32)
  add_executable(xvidgpuGUI WIN32 examples/xvidgpuGUI.cpp examples/xvidgpuGUI.rc)
  target_link_libraries(xvidgpuGUI PRIVATE xvidgpu comctl32 comdlg32)
  target_include_directories(xvidgpuGUI PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(MSVC)
    target_compile_options(xvidgpuGUI PRIVATE /utf-8)
  endif()
endif()

# The C API, bitstream signature and Windows file properties share the project version.
if(WIN32)
  function(xvidgpu_version_resource target filename type)
    set(resource "${CMAKE_CURRENT_BINARY_DIR}/${target}_version.rc")
    configure_file(cmake/version.rc.in "${resource}" @ONLY)
    target_sources(${target} PRIVATE "${resource}")
  endfunction()
  if(BUILD_SHARED_LIBS)
    xvidgpu_version_resource(xvidgpu xvidgpu.dll VFT_DLL)
  endif()
  xvidgpu_version_resource(xvidgpuC xvidgpuC.exe VFT_APP)
  xvidgpu_version_resource(xvidgpuGUI xvidgpuGUI.exe VFT_APP)
endif()

add_test(NAME test_version COMMAND xvidgpuC --version)
set_tests_properties(test_version PROPERTIES
  PASS_REGULAR_EXPRESSION "xvidgpuC ${PROJECT_VERSION_MAJOR}[.]${PROJECT_VERSION_MINOR}[.]${PROJECT_VERSION_PATCH}")

add_executable(test_job tests/test_job.cpp)
target_link_libraries(test_job PRIVATE xvidgpu)
target_include_directories(test_job PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME test_job COMMAND test_job)

add_executable(test_bvop tests/test_bvop.cpp)
target_link_libraries(test_bvop PRIVATE xvidgpu)
target_include_directories(test_bvop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME test_bvop COMMAND test_bvop)

# Install
set(_install_runtime xvidgpu xvidgpuC encode_demo)
if(WIN32)
  list(APPEND _install_runtime xvidgpuGUI)
endif()
install(TARGETS ${_install_runtime}
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/ DESTINATION include FILES_MATCHING PATTERN "*.h")
