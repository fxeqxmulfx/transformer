// TF32 products on tensor cores for the kernels of centi-v3-cuda: mma.sync m16n8k8 with FP32 sums.
// Lane l of a warp has g = l / 4 and t = l % 4. A product reads A (16 × 8) by rows g, g + 8 and columns
// t, t + 4, B (8 × 8) by columns g and rows t, t + 4, and leaves C (16 × 8) by rows g, g + 8 and columns
// 2t, 2t + 1: c0 = (g, 2t), c1 = (g, 2t + 1), c2 = (g + 8, 2t), c3 = (g + 8, 2t + 1).
#pragma once
#include <cstdint>

// x rounded to TF32 (to nearest, ties away from zero), as the bits of an FP32 number.
__device__ inline uint32_t tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
// c += a b: a = (a0, a1, a2, a3) = A(g, t), A(g + 8, t), A(g, t + 4), A(g + 8, t + 4); b0 = B(t, g),
// b1 = B(t + 4, g).
__device__ inline void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
