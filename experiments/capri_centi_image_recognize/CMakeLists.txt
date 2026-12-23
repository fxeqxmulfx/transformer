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
foreach(component torch torch_cuda torch_cpu c10_cuda c10)
  find_library(${component}_library ${component} HINTS "${TORCH_ROOT}/lib" REQUIRED)
endforeach()

# The attention, projection and RMS kernels serve both models.
set(KERNELS two_pass_attention.cpp two_pass_attention.cu two_pass_mma.cu flash_mma.cu two_pass_rows.cpp two_pass_rows.cu)
# The two-pass model of the capri_centi notes (model_en.md): pass 1 reads every 9 x 9 tile alone,
# pass 2 runs the main stream and one fork per tile.
add_executable(centi-two-pass two_pass_main.cpp two_pass_model.cpp two_pass_draw.cpp two_pass_check.cpp ${KERNELS})
# Its revision model_v2.md: a canvas padded with background, one snake, a size token, targets over the whole vocabulary.
add_executable(centi-v2 v2_main.cpp v2_model.cpp v2_draw.cpp v2_check.cpp ${KERNELS})
# Its revision model_v3.md, the two-pass model: every tile read alone in pass 1, EOS after the last row.
add_executable(centi-v3 v3_main.cpp v3_model.cpp v3_draw.cpp v3_check.cpp ${KERNELS})
foreach(target centi-two-pass centi-v2 centi-v3)
  target_include_directories(${target} SYSTEM PRIVATE "${TORCH_HEADERS}" "${ATEN_HEADERS}")
  target_link_libraries(${target} PRIVATE CUDA::cudart PNG::PNG)
  foreach(component torch torch_cuda torch_cpu c10_cuda c10)
    target_link_libraries(${target} PRIVATE "${${component}_library}")
  endforeach()
endforeach()

# Capri-Centi v5, the two-pass model of model_v5.md, in plain CUDA: cuBLAS and kernels, no LibTorch; with --model 3
# or 4 that of model_v3.md or model_v4.md.
add_executable(centi-v5 v5_main.cpp v5.cu v5_ffn.cu v5_qkv.cu v5_out.cu v5_wgrad.cu v5_logits.cu
               two_pass_attention.cu two_pass_mma.cu flash_mma.cu two_pass_rows.cu)
target_link_libraries(centi-v5 PRIVATE CUDA::cudart CUDA::cublas PNG::PNG)
# Its check against centi-v3 in FP64.
add_executable(centi-v5-check v5_check.cpp v5.cu v5_ffn.cu v5_qkv.cu v5_out.cu v5_wgrad.cu v5_logits.cu
               v3_model.cpp ${KERNELS})
target_include_directories(centi-v5-check SYSTEM PRIVATE "${TORCH_HEADERS}" "${ATEN_HEADERS}")
target_link_libraries(centi-v5-check PRIVATE CUDA::cudart CUDA::cublas PNG::PNG)
foreach(component torch torch_cuda torch_cpu c10_cuda c10)
  target_link_libraries(centi-v5-check PRIVATE "${${component}_library}")
endforeach()

# The grouped attention kernels against the one-row kernels, bit for bit, the tensor-core kernels against
# the grouped ones within the rounding of TF32, and their speed (--time).
add_executable(centi-attention-check attention_check.cu two_pass_attention.cu two_pass_mma.cu flash_mma.cu)
target_link_libraries(centi-attention-check PRIVATE CUDA::cudart)

# The fused row kernels and weight gradients of centi-v5 against FP64 references with TF32 operands,
# and their speed (--time).
add_executable(centi-fused-check fused_check.cu v5_ffn.cu v5_qkv.cu v5_out.cu v5_wgrad.cu v5_logits.cu)
target_link_libraries(centi-fused-check PRIVATE CUDA::cudart)

# The attention alone with its scores divided by √16 in one pass (flash_mma.cu) instead of by their RMS:
# against FP64, and its speed against two_pass_mma.cu (--time).
add_executable(centi-flash-bench flash_bench.cu flash_mma.cu two_pass_mma.cu)
target_link_libraries(centi-flash-bench PRIVATE CUDA::cudart)

# Every kernel of centi-v5 once on small images, without LibTorch: the program to run under compute-sanitizer.
add_executable(centi-v5-smoke v5_smoke.cpp v5.cu v5_ffn.cu v5_qkv.cu v5_out.cu v5_wgrad.cu v5_logits.cu
               two_pass_attention.cu two_pass_mma.cu flash_mma.cu two_pass_rows.cu)
target_link_libraries(centi-v5-smoke PRIVATE CUDA::cudart CUDA::cublas)
