cmake_minimum_required(VERSION 3.24)
project(capri_centi_image_recognize LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
find_package(PNG REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(TORCH_ROOT "" CACHE PATH "Root of the native CUDA LibTorch distribution")
set(ARROW_ROOT "" CACHE PATH "Root containing Arrow/Parquet headers and shared libraries")
find_path(TORCH_HEADERS torch/torch.h PATHS "${TORCH_ROOT}/include/torch/csrc/api/include" REQUIRED)
find_path(ATEN_HEADERS ATen/ATen.h PATHS "${TORCH_ROOT}/include" REQUIRED)
option(BUILD_MASKEDIT_PREPARE "Build the MaskEdit Parquet converter" ON)
if(BUILD_MASKEDIT_PREPARE)
  find_path(ARROW_HEADERS parquet/arrow/reader.h HINTS "${ARROW_ROOT}/include" REQUIRED)
  foreach(component arrow parquet)
    if(ARROW_ROOT)
      file(GLOB candidates "${ARROW_ROOT}/lib${component}.so*" "${ARROW_ROOT}/lib/lib${component}.so*")
      if(NOT candidates)
        message(FATAL_ERROR "Missing lib${component} under ARROW_ROOT")
      endif()
      list(GET candidates 0 ${component}_library)
    else()
      find_library(${component}_library ${component} REQUIRED)
    endif()
  endforeach()
  add_executable(centi-prepare prepare.cpp)
  target_include_directories(centi-prepare SYSTEM PRIVATE "${ARROW_HEADERS}")
  target_link_libraries(centi-prepare PRIVATE "${parquet_library}" "${arrow_library}" PNG::PNG)
endif()

add_executable(centi-recognize main.cpp model.cpp prefix_tiles.cpp projection.cpp gemm.cu attention.cu rows.cu block.cu loss.cu gather.cu)
target_include_directories(centi-recognize SYSTEM PRIVATE "${TORCH_HEADERS}" "${ATEN_HEADERS}")
# The toolkit's cuBLAS comes first, so LibTorch's runpath cannot pair it with another cuBLASLt.
target_link_libraries(centi-recognize PRIVATE CUDA::cublasLt CUDA::cublas CUDA::cudart PNG::PNG)
foreach(component torch torch_cuda torch_cpu c10_cuda c10)
  find_library(${component}_library ${component} HINTS "${TORCH_ROOT}/lib" REQUIRED)
  target_link_libraries(centi-recognize PRIVATE "${${component}_library}")
endforeach()

option(BUILD_CENTI_ARITHMETIC "Enable image-only field division modulo 97 with image-then-text replies" OFF)
if(BUILD_CENTI_ARITHMETIC)
  find_program(CARGO_EXECUTABLE cargo REQUIRED)
  set(raster_lib "${CMAKE_CURRENT_BINARY_DIR}/rust/release/libcenti_sum_data.a")
  add_custom_command(OUTPUT "${raster_lib}"
    COMMAND "${CARGO_EXECUTABLE}" build --release --locked --lib
            --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/digit_sum/Cargo.toml"
            --target-dir "${CMAKE_CURRENT_BINARY_DIR}/rust"
    DEPENDS digit_sum/Cargo.toml digit_sum/Cargo.lock digit_sum/src/lib.rs digit_sum/src/images.rs
            digit_sum/src/division97.rs digit_sum/src/division97/native.rs ../capri_nano/src/data.rs
    VERBATIM)
  add_custom_target(centi-raster DEPENDS "${raster_lib}")
  add_dependencies(centi-recognize centi-raster)
  target_link_libraries(centi-recognize PRIVATE "${raster_lib}" ${CMAKE_DL_LIBS})
  set_property(SOURCE main.cpp APPEND PROPERTY COMPILE_DEFINITIONS CENTI_ARITHMETIC)
endif()

# The two-pass model of the capri_centi notes (model_en.md): pass 1 reads every 9 x 9 tile alone,
# pass 2 runs the main stream and one fork per tile.
add_executable(centi-two-pass two_pass_main.cpp two_pass_model.cpp two_pass_attention.cpp two_pass_attention.cu two_pass_rows.cpp two_pass_rows.cu two_pass_draw.cpp)
target_include_directories(centi-two-pass SYSTEM PRIVATE "${TORCH_HEADERS}" "${ATEN_HEADERS}")
target_link_libraries(centi-two-pass PRIVATE CUDA::cudart PNG::PNG)
foreach(component torch torch_cuda torch_cpu c10_cuda c10)
  target_link_libraries(centi-two-pass PRIVATE "${${component}_library}")
endforeach()
