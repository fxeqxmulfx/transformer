// The derived quantities of the toy head, computed once for each set of inputs. Views read
// from here; nothing here touches the DOM or the store.

import {
  causalAttention,
  DEFAULT_OPTIONS,
  decodeStep,
  EMPTY_CACHE,
  type Cache,
  type HeadResult,
  type Options,
  type Scoring,
} from './attention';
import { angles1D, learnedFrequencies, ropeFrequencies } from './rope';
import { toyHead, type ToyHead } from './toy';

export interface ToyComputation {
  head: ToyHead;
  freqs: number[];
  angles: number[][];
  opts: Options;
  result: HeadResult;
}

export function computeToy(T: number, dh: number, scales: readonly number[], seed: number, identical: boolean, scoring: Scoring): ToyComputation {
  const freqs = learnedFrequencies(ropeFrequencies(dh), scales.slice(0, dh / 2));
  const head = toyHead(T, dh, seed, identical);
  const angles = Array.from({ length: T }, (_, i) => angles1D(i, freqs));
  const opts: Options = { ...DEFAULT_OPTIONS, scoring };
  const result = causalAttention(head, angles, opts);
  return { head, freqs, angles, opts, result };
}

/** Memoize on the identity of the inputs. Slices keep their identity until they change. */
export function memoize<A extends readonly unknown[], R>(fn: (...args: A) => R): (...args: A) => R {
  let lastArgs: A | null = null;
  let lastResult: R | undefined;
  return (...args: A): R => {
    const same = lastArgs !== null && args.every((a, i) => Object.is(a, lastArgs![i]));
    if (same && lastResult !== undefined) return lastResult;
    lastArgs = args;
    lastResult = fn(...args);
    return lastResult;
  };
}

/**
 * The score q̃_i · k̃_j split by band: band m contributes rq[m]·rk[m] + rq[m+B]·rk[m+B] in the
 * code's pairing. The contributions add up to the raw score, which the test suite checks.
 */
export function bandContributions(result: HeadResult, i: number, j: number): number[] {
  const rq = result.rotated[i].q;
  const rk = result.rotated[j].k;
  const bands = rq.length / 2;
  return Array.from({ length: bands }, (_, m) => rq[m] * rk[m] + rq[m + bands] * rk[m + bands]);
}

/**
 * Decoding the toy sequence one token at a time. Step t appends token t to the cache, then attends
 * from it. The returned list holds every step, so the view can show the cache as it grows.
 */
export function computeDecode(T: number, dh: number, scales: readonly number[], seed: number, scoring: Scoring) {
  const freqs = learnedFrequencies(ropeFrequencies(dh), scales.slice(0, dh / 2));
  const head = toyHead(T, dh, seed, false);
  const opts: Options = { ...DEFAULT_OPTIONS, scoring };
  let cache: Cache = EMPTY_CACHE;
  const steps = [];
  for (let t = 0; t < T; t++) {
    const step = decodeStep(cache, head.q[t], head.k[t], head.v[t], angles1D(t, freqs), opts);
    cache = step.cache;
    steps.push(step);
  }
  // The same sequence recomputed in full, to check the cached rows against.
  const full = causalAttention(head, Array.from({ length: T }, (_, t) => angles1D(t, freqs)), opts);
  return { head, freqs, opts, steps, full };
}

export type DecodeComputation = ReturnType<typeof computeDecode>;
