// Rotary frequencies and rotations.
//
// Paper: Karypis et al., "LeRoPE: Learnable RoPE Frequencies", arXiv:2607.10134, Eq. (1)–(5).
// Code: 598a48881:experiments/capri_centi_image_recognize/model.cpp, rotary_angles and rotated_qkv.

export const BASE = 10000;

/** Eq. (1): θ_m = b^(−2m/d_h) for m = 0 … d_h/2 − 1. */
export function ropeFrequencies(dh: number, base = BASE): number[] {
  return Array.from({ length: dh / 2 }, (_, m) => base ** ((-2 * m) / dh));
}

/** Eq. (5): θ̂_m = e^(α_m) θ_m. With every α_m = 0 this is plain RoPE. */
export function learnedFrequencies(freqs: number[], alphas: number[]): number[] {
  return freqs.map((omega, m) => Math.exp(alphas[m] ?? 0) * omega);
}

/** One-dimensional angles: band m at position s turns by s · θ̂_m. */
export function angles1D(position: number, freqs: number[]): number[] {
  return freqs.map((omega) => position * omega);
}

/**
 * Capri-Centi's two-axis frequencies. Bands 2k (the y axis) and 2k + 1 (the x axis) share the
 * base 10000^(−4k/d_h). Each band has its own learned log scale δ_j, so θ̂_j = e^(δ_j) · base.
 */
export function axialFrequencies(dh: number, deltas: number[], base = BASE): number[] {
  return Array.from({ length: dh / 2 }, (_, j) => Math.exp(deltas[j] ?? 0) * base ** ((-4 * Math.floor(j / 2)) / dh));
}

/** The axis that band j follows: 0 for y (even bands), 1 for x (odd bands). */
export function bandAxis(j: number): 0 | 1 {
  return (j % 2) as 0 | 1;
}

/** Two-axis angles: band j turns by pos[axis(j)] · θ̂_j. */
export function axialAngles(pos: readonly [number, number], freqs: number[]): number[] {
  return freqs.map((omega, j) => pos[bandAxis(j)] * omega);
}

/**
 * Rotate each chunk (v[2m], v[2m+1]) by angles[m], the paper's pairing of Eq. (2).
 * ρ(θ) = [[cos, −sin], [sin, cos]] acts on that pair.
 */
export function rotatePaper(v: readonly number[], angles: readonly number[]): number[] {
  const out = v.slice();
  angles.forEach((a, m) => {
    const x = v[2 * m];
    const y = v[2 * m + 1];
    const c = Math.cos(a);
    const s = Math.sin(a);
    out[2 * m] = c * x - s * y;
    out[2 * m + 1] = s * x + c * y;
  });
  return out;
}

/**
 * Rotate pairs (v[m], v[m + bands]) as the Capri-Centi code does (split-half pairing, model.cpp
 * rotated_qkv). It relabels the channels relative to the paper, so every score is unchanged.
 */
export function rotateSplit(v: readonly number[], angles: readonly number[]): number[] {
  const bands = angles.length;
  const out = v.slice();
  angles.forEach((a, m) => {
    const lo = v[m];
    const hi = v[m + bands];
    const c = Math.cos(a);
    const s = Math.sin(a);
    out[m] = c * lo - s * hi;
    out[m + bands] = s * lo + c * hi;
  });
  return out;
}

export function dot(a: readonly number[], b: readonly number[]): number {
  let total = 0;
  for (let i = 0; i < a.length; i++) total += a[i] * b[i];
  return total;
}

export function norm(a: readonly number[]): number {
  return Math.sqrt(dot(a, a));
}
