// Chapter 6: two axes. Even bands follow y, odd bands follow x.

import type { Msg } from '../../kernel/messages';

export type AxesView = 'sum' | 'split' | 'band';

export interface AxesState {
  /** Position of the query patch. The score map does not depend on it, only the dials do. */
  y: number;
  x: number;
  /** The band whose contribution is shown alone in the "band" view. */
  band: number;
  view: AxesView;
}

export type AxesMsg =
  | { type: 'axes/pos'; y: number; x: number }
  | { type: 'axes/band'; band: number }
  | { type: 'axes/view'; view: AxesView };

export function initialAxes(): AxesState {
  return { y: 12, x: 20, band: 0, view: 'sum' };
}

export function reduceAxes(state: AxesState, msg: Msg): AxesState {
  switch (msg.type) {
    case 'axes/pos':
      return {
        ...state,
        y: Math.min(40, Math.max(0, Math.round(msg.y))),
        x: Math.min(40, Math.max(0, Math.round(msg.x))),
      };
    case 'axes/band':
      return msg.band === state.band ? state : { ...state, band: msg.band };
    case 'axes/view':
      return msg.view === state.view ? state : { ...state, view: msg.view };
    default:
      return state;
  }
}
