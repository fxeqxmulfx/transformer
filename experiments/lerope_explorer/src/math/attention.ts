// One causal attention head, written as the Capri-Centi code computes it.
//
// Reference: model.cpp, rotated_qkv (joint RMS of q and k, then rotation) and attention_reference
// (score RMS over the visible rows, gain, and the SSMax factor log(i + e)).
// The plain mode is the textbook head: rotation only, then q · k / √d_h.

import { dot, rotateSplit } from './rope';

export type Scoring = 'plain' | 'capri';

export interface Options {
  scoring: Scoring;
  /** Per-head gain, multiplied into the Capri scores. */
  gain: number;
  /** Epsilon inside the RMS of q and k together (model.cpp uses 1e-5). */
  qkEps: number;
  /** Epsilon inside the RMS over the visible scores (model.cpp uses 1e-5). */
  scoreEps: number;
}

export const DEFAULT_OPTIONS: Options = { scoring: 'plain', gain: 1, qkEps: 1e-5, scoreEps: 1e-5 };

export interface RotatedRow {
  q: number[];
  k: number[];
  /** The joint RMS scale of this row, 1 in plain mode. */
  scale: number;
}

/** Normalize q and k of one row together (Capri-Centi only), then rotate both by the same angles. */
export function rotateRow(q: readonly number[], k: readonly number[], angles: readonly number[], opts: Options): RotatedRow {
  const dh = q.length;
  let scale = 1;
  if (opts.scoring === 'capri') {
    scale = 1 / Math.sqrt((dot(q, q) + dot(k, k)) / (2 * dh) + opts.qkEps);
  }
  return {
    q: rotateSplit(q.map((x) => x * scale), angles),
    k: rotateSplit(k.map((x) => x * scale), angles),
    scale,
  };
}

/** Numerically stable softmax over the given values, returning the probabilities. */
export function softmax(values: readonly number[]): number[] {
  const top = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - top));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

export interface RowResult {
  /** q̃_i · k̃_j for every visible j. */
  raw: number[];
  /** Scores after the scaling of the chosen mode. */
  scores: number[];
  weights: number[];
  out: number[];
}

/**
 * Attention of one query row over the rotated keys 0 … i (the last key is the row itself).
 * `index` is the absolute row index i. It fixes the visible count and the SSMax factor.
 */
export function attendRow(query: readonly number[], keys: readonly number[][], values: readonly number[][], index: number, opts: Options): RowResult {
  const raw = keys.map((k) => dot(query, k));
  let scores: number[];
  if (opts.scoring === 'plain') {
    scores = raw.map((r) => r / Math.sqrt(query.length));
  } else {
    const meanSquare = raw.reduce((acc, r) => acc + r * r, 0) / (index + 1);
    const rms = Math.sqrt(meanSquare + opts.scoreEps);
    const ssmax = Math.log(index + Math.E);
    scores = raw.map((r) => (r / rms) * opts.gain * ssmax);
  }
  const weights = softmax(scores);
  const out = values[0].map((_, c) => weights.reduce((acc, w, j) => acc + w * values[j][c], 0));
  return { raw, scores, weights, out };
}

export interface Head {
  q: number[][];
  k: number[][];
  v: number[][];
}

export interface HeadResult {
  rotated: RotatedRow[];
  /** Full T × T matrices; entries above the diagonal are not visible and are left at 0 or −∞. */
  raw: number[][];
  scores: number[][];
  weights: number[][];
  out: number[][];
}

/** Causal attention over a whole sequence. angles[i] is the rotation of row i. */
export function causalAttention(head: Head, angles: readonly (readonly number[])[], opts: Options): HeadResult {
  const T = head.q.length;
  const rotated = Array.from({ length: T }, (_, i) => rotateRow(head.q[i], head.k[i], angles[i], opts));
  const keys = rotated.map((r) => r.k);
  const raw: number[][] = [];
  const scores: number[][] = [];
  const weights: number[][] = [];
  const out: number[][] = [];
  for (let i = 0; i < T; i++) {
    const row = attendRow(rotated[i].q, keys.slice(0, i + 1), head.v.slice(0, i + 1), i, opts);
    raw.push(row.raw);
    scores.push(row.scores);
    weights.push(row.weights);
    out.push(row.out);
  }
  return { rotated, raw, scores, weights, out };
}

/** The keys and values a decoder has stored. Each key is stored once, already rotated. */
export interface Cache {
  keys: number[][];
  values: number[][];
}

export const EMPTY_CACHE: Cache = { keys: [], values: [] };

/** Append the token at position t to the cache, then attend from it over the whole cache. */
export function decodeStep(
  cache: Cache,
  q: readonly number[],
  k: readonly number[],
  v: readonly number[],
  angle: readonly number[],
  opts: Options,
): { cache: Cache; rotated: RotatedRow; row: RowResult } {
  const rotated = rotateRow(q, k, angle, opts);
  const next: Cache = {
    keys: [...cache.keys, rotated.k],
    values: [...cache.values, v.slice()],
  };
  const index = next.keys.length - 1;
  const row = attendRow(rotated.q, next.keys, next.values, index, opts);
  return { cache: next, rotated, row };
}
