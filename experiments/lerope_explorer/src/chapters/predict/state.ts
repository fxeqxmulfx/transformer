// Chapter 5: prediction. A hidden row scores the table, and a softmax turns the scores into
// probabilities.

import type { Msg } from '../../kernel/messages';

export interface PredictState {
  /** Direction of the hidden row, in degrees. */
  angle: number;
  /** Length of the hidden row. */
  magnitude: number;
  temperature: number;
  /** Whether each table row is RMS-normalized before the dot product, as in the Capri-Centi code. */
  normalize: boolean;
  /** The uniform number used by the last draw, in [0, 1). */
  u: number;
  /** How many draws have been taken. */
  draws: number;
}

export type PredictMsg =
  | { type: 'predict/angle'; angle: number }
  | { type: 'predict/magnitude'; magnitude: number }
  | { type: 'predict/temperature'; temperature: number }
  | { type: 'predict/normalize'; normalize: boolean }
  | { type: 'predict/draw'; u: number };

export function initialPredict(): PredictState {
  return { angle: 40, magnitude: 1.6, temperature: 1, normalize: true, u: 0.5, draws: 0 };
}

export function reducePredict(state: PredictState, msg: Msg): PredictState {
  switch (msg.type) {
    case 'predict/angle':
      return { ...state, angle: ((msg.angle % 360) + 360) % 360 };
    case 'predict/magnitude':
      return { ...state, magnitude: Math.min(3, Math.max(0.2, msg.magnitude)) };
    case 'predict/temperature':
      return { ...state, temperature: Math.min(3, Math.max(0.05, msg.temperature)) };
    case 'predict/normalize':
      return msg.normalize === state.normalize ? state : { ...state, normalize: msg.normalize };
    case 'predict/draw':
      return { ...state, u: Math.min(0.999999, Math.max(0, msg.u)), draws: state.draws + 1 };
    default:
      return state;
  }
}
