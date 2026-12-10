cmake_minimum_required(VERSION 3.24)
project(capri_centi_image_recognize LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
find_package(PNG REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(TORCH_ROOT "" CACHE PATH "Root of the native CUDA LibTorch distribution")
find_path(TORCH_HEADERS torch/torch.h PATHS "${TORCH_ROOT}/include/torch/csrc/api/include" REQUIRED)
find_path(ATEN_HEADERS ATen/ATen.h PATHS "${TORCH_ROOT}/include" REQUIRED)

# The two-pass model of the capri_centi notes (model_en.md): pass 1 reads every 9 x 9 tile alone,
# pass 2 runs the main stream and one fork per tile.
add_executable(centi-two-pass two_pass_main.cpp two_pass_model.cpp two_pass_attention.cpp two_pass_attention.cu two_pass_rows.cpp two_pass_rows.cu two_pass_draw.cpp two_pass_check.cpp)
target_include_directories(centi-two-pass SYSTEM PRIVATE "${TORCH_HEADERS}" "${ATEN_HEADERS}")
target_link_libraries(centi-two-pass PRIVATE CUDA::cudart PNG::PNG)
foreach(component torch torch_cuda torch_cpu c10_cuda c10)
  find_library(${component}_library ${component} HINTS "${TORCH_ROOT}/lib" REQUIRED)
  target_link_libraries(centi-two-pass PRIVATE "${${component}_library}")
endforeach()
