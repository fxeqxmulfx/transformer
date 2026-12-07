// Chapter 7: a typed stream of text and images, and the positions of its rows.

import type { Msg } from '../../kernel/messages';
import type { Segment, WindowOrder } from '../../math/stream';

export interface StreamState {
  segments: Segment[];
  order: WindowOrder;
  /** The row whose positions and visibility are drawn. */
  row: number;
}

export type StreamMsg =
  | { type: 'stream/order'; order: WindowOrder }
  | { type: 'stream/row'; row: number }
  | { type: 'stream/text'; segment: number; tokens: number }
  | { type: 'stream/grid'; segment: number; rows: number; cols: number }
  | { type: 'stream/add'; kind: 'text' | 'image' }
  | { type: 'stream/remove'; segment: number };

export const MAX_SEGMENTS = 6;

export function initialStream(): StreamState {
  return {
    segments: [
      { kind: 'text', tokens: 3 },
      { kind: 'image', gridRows: 2, gridCols: 3 },
      { kind: 'text', tokens: 2 },
    ],
    order: 'checkerboard',
    row: 3,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, Math.round(v)));
}

export function reduceStream(state: StreamState, msg: Msg): StreamState {
  switch (msg.type) {
    case 'stream/order':
      return msg.order === state.order ? state : { ...state, order: msg.order };
    case 'stream/row':
      return { ...state, row: Math.max(0, msg.row) };
    case 'stream/text': {
      const seg = state.segments[msg.segment];
      if (!seg || seg.kind !== 'text') return state;
      const segments = state.segments.slice();
      segments[msg.segment] = { kind: 'text', tokens: clamp(msg.tokens, 1, 8) };
      return { ...state, segments };
    }
    case 'stream/grid': {
      const seg = state.segments[msg.segment];
      if (!seg || seg.kind !== 'image') return state;
      const segments = state.segments.slice();
      segments[msg.segment] = { kind: 'image', gridRows: clamp(msg.rows, 1, 4), gridCols: clamp(msg.cols, 1, 4) };
      return { ...state, segments };
    }
    case 'stream/add': {
      if (state.segments.length >= MAX_SEGMENTS) return state;
      const added: Segment =
        msg.kind === 'text' ? { kind: 'text', tokens: 2 } : { kind: 'image', gridRows: 1, gridCols: 2 };
      return { ...state, segments: [...state.segments, added] };
    }
    case 'stream/remove': {
      if (state.segments.length <= 1) return state;
      return { ...state, segments: state.segments.filter((_, i) => i !== msg.segment) };
    }
    default:
      return state;
  }
}
