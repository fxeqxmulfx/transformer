// Chapter 4: decoding one token at a time, with a cache of rotated keys.

import type { Scoring } from '../../math/attention';
import type { Msg } from '../../kernel/messages';
import { TOKENS } from '../encode/state';

export interface DecodeState {
  scoring: Scoring;
  /** Number of tokens processed so far, from 1 to TOKENS.length. */
  step: number;
  playing: boolean;
  acc: number;
}

export type DecodeMsg =
  | { type: 'decode/step'; step: number }
  | { type: 'decode/play' }
  | { type: 'decode/scoring'; scoring: Scoring };

export function initialDecode(): DecodeState {
  return { scoring: 'plain', step: 1, playing: false, acc: 0 };
}

const STEP_SECONDS = 1.2;

export function reduceDecode(state: DecodeState, msg: Msg): DecodeState {
  switch (msg.type) {
    case 'decode/step':
      return { ...state, step: Math.min(TOKENS.length, Math.max(1, msg.step)), acc: 0 };
    case 'decode/play': {
      // Pressing play at the end starts again from the first token.
      const restart = state.step >= TOKENS.length;
      return { ...state, playing: !state.playing, step: restart ? 1 : state.step, acc: 0 };
    }
    case 'decode/scoring':
      return msg.scoring === state.scoring ? state : { ...state, scoring: msg.scoring };
    case 'tick': {
      if (!state.playing) return state;
      const acc = state.acc + msg.dt;
      if (acc < STEP_SECONDS) return { ...state, acc };
      if (state.step >= TOKENS.length) return { ...state, playing: false, acc: 0 };
      return { ...state, step: state.step + 1, acc: 0 };
    }
    default:
      return state;
  }
}
