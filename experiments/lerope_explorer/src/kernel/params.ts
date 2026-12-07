// Parameters shared by the chapters: the head dimension, one learned log-scale per frequency
// band (α in one dimension, δ in two), and the seed of the toy head. Every chapter reads them.

import type { Msg } from './messages';

export const MAX_BANDS = 32;
export const HEAD_DIMS = [8, 16, 32, 64] as const;
export type HeadDim = (typeof HEAD_DIMS)[number];

export interface ParamsState {
  dh: HeadDim;
  /** log-scale α_m (1D) or δ_j (2D) per band; zero means the unmodified RoPE grid. */
  scales: number[];
  /** Seed of the toy content vectors. */
  seed: number;
}

export type ParamsMsg =
  | { type: 'params/dh'; dh: HeadDim }
  | { type: 'params/scale'; band: number; value: number }
  | { type: 'params/seed'; seed: number }
  | { type: 'params/reset' };

export function initialParams(): ParamsState {
  return { dh: 8, scales: new Array(MAX_BANDS).fill(0), seed: 7 };
}

export function reduceParams(state: ParamsState, msg: Msg): ParamsState {
  switch (msg.type) {
    case 'params/dh':
      return msg.dh === state.dh ? state : { ...state, dh: msg.dh };
    case 'params/scale': {
      const scales = state.scales.slice();
      scales[msg.band] = msg.value;
      return { ...state, scales };
    }
    case 'params/seed':
      return msg.seed === state.seed ? state : { ...state, seed: msg.seed };
    case 'params/reset':
      return { ...state, scales: new Array(MAX_BANDS).fill(0) };
    default:
      return state;
  }
}
