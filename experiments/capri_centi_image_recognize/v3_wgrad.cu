// The weight gradients of a block of centi-v3-cuda on tensor cores: C[M, N] += Aᵀ B over K rows, A [K, M]
// and B [K, N] row-major, for the four shapes of width 64 and inner width 128, in TF32 with FP32 sums like
// the cuBLAS product they replace. cuBLAS takes 128 × 128 tiles for these thin outputs and needs twice the
// time the bytes do for 64 × 192 and 64 × 64. Here a block streams a contiguous share of the rows through
// shared memory with cp.async, and each warp keeps a slice of C in registers. The blocks write their sums to
// a workspace, and a second kernel adds them to C in block order, so the result does not depend on timing.
#include "row_products.cuh"
#include <algorithm>
#include <cuda_runtime.h>

namespace {
using rowmma::multiprocessors;
constexpr int Warps = 8, Rows = 32; // rows per stage

__device__ inline void cp16(void *dst, const void *src, bool valid) {
    const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ inline void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ inline void wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// The warps form WM rows × 8 / WM columns over C; warp (wm, wn) holds MT m-tiles × NT n-tiles of it.
template <int M_, int N_, int WM_, int Stages_> struct Shape {
    static constexpr int M = M_, N = N_, WM = WM_, Stages = Stages_;
    static constexpr int WN = Warps / WM, MT = M / 16 / WM, NT = N / 8 / WN;
    // Padded strides: rows r and r + 1 lie 8 banks apart, so the fragments of a warp hit 32 banks.
    static constexpr int SA = M + 8, SB = N + 8;
    static constexpr int Stage = Rows * (SA + SB), Bytes = Stages * Stage * 4;
    static_assert(MT * 16 * WM == M && NT * 8 * WN == N, "the warps must cover C");
};
using Qkv = Shape<64, 192, 1, 2>;
using Square = Shape<64, 64, 2, 3>;
using Up = Shape<64, 128, 2, 3>;
using Down = Shape<128, 64, 2, 3>;

// Block b sums rows [b chunk, (b + 1) chunk) into work[b].
template <class S>
__global__ void __launch_bounds__(Warps * 32)
    wgrad(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ work, long K, long chunk) {
    constexpr int M = S::M, N = S::N;
    extern __shared__ float smem[];
    const long k0 = blockIdx.x * chunk, k1 = min(K, k0 + chunk);
    const int steps = int((k1 - k0 + Rows - 1) / Rows);
    // Stage i: rows k0 + Rows i … of A, then of B; rows from k1 on are zero.
    auto load = [&](int i) {
        float *a = smem + (i % S::Stages) * S::Stage, *b = a + Rows * S::SA;
        const long base = k0 + long(i) * Rows;
        for (int c = threadIdx.x; c < Rows * (M + N) / 4; c += Warps * 32) {
            const int r = c / ((M + N) / 4), q = c % ((M + N) / 4) * 4;
            const bool valid = base + r < k1;
            const long row = valid ? base + r : k0;
            if (q < M)
                cp16(a + r * S::SA + q, A + row * M + q, valid);
            else
                cp16(b + r * S::SB + q - M, B + row * N + q - M, valid);
        }
    };
    const int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, w = threadIdx.x / 32;
    const int m0 = w / S::WN * S::MT * 16, n0 = w % S::WN * S::NT * 8;
    float acc[S::MT][S::NT][4] = {};
#pragma unroll
    for (int i = 0; i < S::Stages - 1; ++i) {
        if (i < steps)
            load(i);
        commit();
    }
    for (int i = 0; i < steps; ++i) {
        wait<S::Stages - 2>();
        __syncthreads(); // stage i is in, and every warp is done with the stage the next load overwrites
        if (i + S::Stages - 1 < steps)
            load(i + S::Stages - 1);
        commit();
        const float *a = smem + (i % S::Stages) * S::Stage, *b = a + Rows * S::SA;
#pragma unroll
        for (int kk = 0; kk < Rows; kk += 8) {
            // Aᵀ by rows m (columns of A) and columns k (rows of A); B by rows k.
            uint32_t fa[S::MT][4], fb[S::NT][2];
#pragma unroll
            for (int mt = 0; mt < S::MT; ++mt) {
                const float *p = a + (kk + t) * S::SA + m0 + 16 * mt + g;
                fa[mt][0] = tf32(p[0]), fa[mt][1] = tf32(p[8]), fa[mt][2] = tf32(p[4 * S::SA]),
                fa[mt][3] = tf32(p[4 * S::SA + 8]);
            }
#pragma unroll
            for (int nt = 0; nt < S::NT; ++nt) {
                const float *p = b + (kk + t) * S::SB + n0 + 8 * nt + g;
                fb[nt][0] = tf32(p[0]), fb[nt][1] = tf32(p[4 * S::SB]);
            }
#pragma unroll
            for (int mt = 0; mt < S::MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < S::NT; ++nt)
                    mma(acc[mt][nt], fa[mt], fb[nt][0], fb[nt][1]);
        }
    }
    wait<0>(); // no copy may outlive the block
    float *out = work + long(blockIdx.x) * M * N;
#pragma unroll
    for (int mt = 0; mt < S::MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < S::NT; ++nt) {
            const int m = m0 + 16 * mt + g, n = n0 + 8 * nt + 2 * t;
            *reinterpret_cast<float2 *>(out + m * N + n) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            *reinterpret_cast<float2 *>(out + (m + 8) * N + n) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
}

// C[i] += work[0][i] + work[1][i] + … over `parts` blocks, in that order.
__global__ void add_parts(const float *__restrict__ work, float *__restrict__ C, int size, int parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    float s = 0;
    for (int b = 0; b < parts; ++b)
        s += work[long(b) * size + i];
    C[i] += s;
}

// The blocks of one launch: as many as stay resident together.
template <class S> int grid() {
    static const int perSM = [] {
        cudaFuncSetAttribute(wgrad<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::Bytes);
        int n = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, wgrad<S>, Warps * 32, S::Bytes);
        return std::max(n, 1);
    }();
    return perSM * multiprocessors();
}
template <class S> long work_of() { return long(grid<S>()) * S::M * S::N; }
template <class S> void launch(const float *A, const float *B, float *C, long K, float *work, cudaStream_t stream) {
    const long chunk = ((K + grid<S>() - 1) / grid<S>() + Rows - 1) / Rows * Rows;
    const int parts = int((K + chunk - 1) / chunk), size = S::M * S::N;
    wgrad<S><<<parts, Warps * 32, S::Bytes, stream>>>(A, B, work, K, chunk);
    add_parts<<<(size + 255) / 256, 256, 0, stream>>>(work, C, size, parts);
}
} // namespace

bool v3_wgrad_fits(int M, int N) {
    return (M == 64 && (N == 64 || N == 128 || N == 192)) || (M == 128 && N == 64);
}

long v3_wgrad_work() { return std::max({work_of<Qkv>(), work_of<Square>(), work_of<Up>(), work_of<Down>()}); }

// A, B on 16 bytes; work of v3_wgrad_work() floats.
void v3_wgrad(const float *A, const float *B, float *C, int M, int N, long K, float *work, cudaStream_t stream) {
    if (K <= 0)
        return;
    if (M == 128)
        launch<Down>(A, B, C, K, work, stream);
    else if (N == 192)
        launch<Qkv>(A, B, C, K, work, stream);
    else if (N == 128)
        launch<Up>(A, B, C, K, work, stream);
    else
        launch<Square>(A, B, C, K, work, stream);
}
