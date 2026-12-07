// The toy head used by chapters 3 and 4. Its content vectors are random but seeded, so every
// reload shows the same numbers. Nothing here is trained: the head illustrates the mechanics.

import { gaussianMatrix, makeRng } from './random';

export interface ToyHead {
  q: number[][];
  k: number[][];
  v: number[][];
}

/**
 * Content vectors for T tokens with head dimension dh. With `identical`, every token carries
 * the content of token 0, so any difference between rows comes from position alone.
 */
export function toyHead(T: number, dh: number, seed: number, identical: boolean): ToyHead {
  const rng = makeRng(seed * 7919 + dh);
  const q = gaussianMatrix(rng, T, dh);
  const k = gaussianMatrix(rng, T, dh);
  const v = gaussianMatrix(rng, T, dh);
  if (!identical) return { q, k, v };
  return {
    q: Array.from({ length: T }, () => q[0].slice()),
    k: Array.from({ length: T }, () => k[0].slice()),
    v,
  };
}
