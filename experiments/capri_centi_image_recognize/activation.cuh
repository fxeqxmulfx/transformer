// The activation f between W_up and W_down, for v3_cuda.cu and v3_ffn.cu: SiLU, u σ(u), of model_v3.md and
// model_v4.md, or Bounded, c tanh(u / c) σ(u) with c = 6, of model_v5.md: SiLU near 0, and |f(u)| < c.
#pragma once

template <bool Bounded> __device__ inline float activate(float u) {
    if constexpr (Bounded)
        return 6.f * tanhf(u / 6.f) / (1.f + expf(-u));
    else
        return u / (1.f + expf(-u));
}
// g f'(u): the gradient of u from the gradient g of f(u). f' = σ (1 + u (1 − σ)) for SiLU, and
// σ ((1 − t²) + c t (1 − σ)) with t = tanh(u / c) for Bounded.
template <bool Bounded> __device__ inline float activate_back(float u, float g) {
    const float sg = 1.f / (1.f + expf(-u));
    if constexpr (Bounded) {
        const float t = tanhf(u / 6.f);
        return g * sg * ((1.f - t * t) + 6.f * t * (1.f - sg));
    } else
        return g * sg * (1.f + u * (1.f - sg));
}
