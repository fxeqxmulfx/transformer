// Chapter 8: three orders that are easy to confuse. Window order, segment order, and the order
// of pixels inside a window. Each changes visibility, and some change offsets too.

import type { Msg } from '../../kernel/messages';
import type { WindowOrder } from '../../math/stream';

export type SegmentOrder = 'image-first' | 'text-first';
export type PixelOrder = 'raster' | 'snake';

export interface OrdersState {
  windowOrder: WindowOrder;
  segmentOrder: SegmentOrder;
  pixelOrder: PixelOrder;
  /** The window, by its visit number, whose visibility is drawn. */
  visit: number;
  /** The pixel, by its visit number inside the window, whose visibility is drawn. */
  pixel: number;
}

export type OrdersMsg =
  | { type: 'orders/window-order'; order: WindowOrder }
  | { type: 'orders/segment-order'; order: SegmentOrder }
  | { type: 'orders/pixel-order'; order: PixelOrder }
  | { type: 'orders/visit'; visit: number }
  | { type: 'orders/pixel'; pixel: number };

export function initialOrders(): OrdersState {
  return { windowOrder: 'checkerboard', segmentOrder: 'image-first', pixelOrder: 'raster', visit: 3, pixel: 9 };
}

export function reduceOrders(state: OrdersState, msg: Msg): OrdersState {
  switch (msg.type) {
    case 'orders/window-order':
      return msg.order === state.windowOrder ? state : { ...state, windowOrder: msg.order };
    case 'orders/segment-order':
      return msg.order === state.segmentOrder ? state : { ...state, segmentOrder: msg.order };
    case 'orders/pixel-order':
      return msg.order === state.pixelOrder ? state : { ...state, pixelOrder: msg.order };
    case 'orders/visit':
      return { ...state, visit: Math.min(5, Math.max(0, msg.visit)) };
    case 'orders/pixel':
      return { ...state, pixel: Math.min(15, Math.max(0, msg.pixel)) };
    default:
      return state;
  }
}
