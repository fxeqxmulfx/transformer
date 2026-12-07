// Chapter 3: one head over a six-token sentence, with the pipeline shown stage by stage.

import type { Scoring } from '../../math/attention';
import type { Msg } from '../../kernel/messages';

export const TOKENS = ['the', 'cat', 'sat', 'on', 'the', 'mat'] as const;
export const STAGES = [
  'content',
  'normalize',
  'rotate',
  'dot',
  'scale',
  'softmax',
  'output',
] as const;

export interface EncodeState {
  scoring: Scoring;
  /** When true, every token carries the same q and k, so only position distinguishes rows. */
  identical: boolean;
  /** The query token being traced. */
  query: number;
  /** Pipeline stage shown for the query, 0 … 6. */
  stage: number;
  playing: boolean;
  /** Seconds since the stage last changed while playing. */
  acc: number;
}

export type EncodeMsg =
  | { type: 'encode/scoring'; scoring: Scoring }
  | { type: 'encode/identical'; identical: boolean }
  | { type: 'encode/query'; query: number }
  | { type: 'encode/stage'; stage: number }
  | { type: 'encode/play' };

export function initialEncode(): EncodeState {
  return { scoring: 'plain', identical: false, query: 4, stage: 0, playing: false, acc: 0 };
}

const STEP_SECONDS = 1.1;

export function reduceEncode(state: EncodeState, msg: Msg): EncodeState {
  switch (msg.type) {
    case 'encode/scoring':
      return msg.scoring === state.scoring ? state : { ...state, scoring: msg.scoring };
    case 'encode/identical':
      return msg.identical === state.identical ? state : { ...state, identical: msg.identical };
    case 'encode/query':
      return { ...state, query: Math.min(TOKENS.length - 1, Math.max(0, msg.query)), stage: 0, acc: 0 };
    case 'encode/stage':
      return { ...state, stage: Math.min(STAGES.length - 1, Math.max(0, msg.stage)), acc: 0 };
    case 'encode/play':
      return { ...state, playing: !state.playing, acc: 0 };
    case 'tick': {
      if (!state.playing) return state;
      const acc = state.acc + msg.dt;
      if (acc < STEP_SECONDS) return { ...state, acc };
      // Advance one stage. After the last stage, trace the next query token.
      if (state.stage + 1 < STAGES.length) return { ...state, stage: state.stage + 1, acc: 0 };
      return { ...state, stage: 0, query: (state.query + 1) % TOKENS.length, acc: 0 };
    }
    default:
      return state;
  }
}
