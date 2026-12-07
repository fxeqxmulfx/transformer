// Chapter 2: the frequency of each band, and what a learned log-scale α does to it.

import type { Msg } from '../../kernel/messages';

export interface BandsState {
  /** The band whose α the slider edits. */
  selected: number;
  /** Largest offset drawn, in tokens. */
  range: number;
}

export type BandsMsg =
  | { type: 'bands/select'; band: number }
  | { type: 'bands/range'; range: number };

export function initialBands(): BandsState {
  return { selected: 0, range: 96 };
}

export function reduceBands(state: BandsState, msg: Msg): BandsState {
  switch (msg.type) {
    case 'bands/select':
      return msg.band === state.selected ? state : { ...state, selected: msg.band };
    case 'bands/range':
      return msg.range === state.range ? state : { ...state, range: msg.range };
    default:
      return state;
  }
}
