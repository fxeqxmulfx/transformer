// The gradient of a row gather out[r] = rows[ids[r]] with width 32: drows[v] is the sum of
// dout[r] over the rows r with ids[r] = v. Hundreds of thousands of token rows land on a few
// hundred table rows, where float atomics in global memory would queue up. Instead one warp per
// CTA takes a contiguous range of token rows, in order, and lane d adds dimension d into the
// CTA's own copy of the table in shared memory; the CTA writes its copy as a partial and the
// caller sums the partials. Nothing depends on scheduling.
#include "tile.cuh"

namespace {
constexpr int D = 32, Unroll = 8;

__global__ void __launch_bounds__(32)
    gather_backward(const float *dout, const int64_t *ids, float *partial, long M, int V) {
    extern __shared__ float4 smem4[];
    float *acc = reinterpret_cast<float *>(smem4);
    const int lane = threadIdx.x;
    for (int v = 0; v < V; ++v)
        acc[v * D + lane] = 0;
    const long per = (M + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = lo + per < M ? lo + per : M;
    long r = lo;
    for (; r + Unroll <= hi; r += Unroll) {
        int64_t id[Unroll];
        float g[Unroll];
#pragma unroll
        for (int k = 0; k < Unroll; ++k) {
            id[k] = __ldg(ids + r + k);
            g[k] = __ldg(dout + (r + k) * D + lane);
        }
#pragma unroll
        for (int k = 0; k < Unroll; ++k)
            acc[id[k] * D + lane] += g[k];
    }
    for (; r < hi; ++r)
        acc[__ldg(ids + r) * D + lane] += __ldg(dout + r * D + lane);
    float *mine = partial + size_t(blockIdx.x) * V * D;
    for (int v = 0; v < V; ++v)
        mine[v * D + lane] = acc[v * D + lane];
}
size_t bytes(int V) {
    return sizeof(float) * size_t(V) * D;
}
} // namespace

bool centi_gather_supported(int V, int d) {
    int device = 0, limit = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return d == D && V >= 1 && bytes(V) <= size_t(limit);
}
// CTAs of gather_backward for M rows over a table of V rows: the number of partials.
int centi_gather_partials(long M, int V) {
    int device = 0, sms = 0, perSm = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    check(cudaFuncSetAttribute(gather_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes(V))));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, gather_backward, 32, bytes(V)));
    const long most = long(sms) * (perSm > 0 ? perSm : 1), want = (M + 255) / 256;
    return int(want < 1 ? 1 : want < most ? want : most);
}
// partial [centi_gather_partials(M, V)][V][32].
void centi_gather_backward(const float *dout, const int64_t *ids, float *partial, long M, int V, int blocks,
                           cudaStream_t stream) {
    check(cudaFuncSetAttribute(gather_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes(V))));
    gather_backward<<<blocks, 32, bytes(V), stream>>>(dout, ids, partial, M, V);
    check(cudaGetLastError());
}
