// The root state and its reducer. The reducer keeps the object identity of every slice that a
// message leaves alone, so a view subscribed to one slice does not wake for another.

import type { ChapterId, Msg } from './messages';
import type { Locale } from '../i18n';
import { initialParams, reduceParams, type ParamsState } from './params';
import { initialRotate, reduceRotate, type RotateState } from '../chapters/rotate/state';
import { initialBands, reduceBands, type BandsState } from '../chapters/bands/state';
import { initialEncode, reduceEncode, type EncodeState } from '../chapters/encode/state';
import { initialDecode, reduceDecode, type DecodeState } from '../chapters/decode/state';
import { initialPredict, reducePredict, type PredictState } from '../chapters/predict/state';
import { initialAxes, reduceAxes, type AxesState } from '../chapters/axes/state';
import { initialStream, reduceStream, type StreamState } from '../chapters/stream/state';
import { initialOrders, reduceOrders, type OrdersState } from '../chapters/orders/state';

export interface RootState {
  nav: { chapter: ChapterId };
  locale: Locale;
  params: ParamsState;
  rotate: RotateState;
  bands: BandsState;
  encode: EncodeState;
  decode: DecodeState;
  predict: PredictState;
  axes: AxesState;
  stream: StreamState;
  orders: OrdersState;
}

export function initialState(): RootState {
  return {
    nav: { chapter: 'rotate' },
    locale: 'en',
    params: initialParams(),
    rotate: initialRotate(),
    bands: initialBands(),
    encode: initialEncode(),
    decode: initialDecode(),
    predict: initialPredict(),
    axes: initialAxes(),
    stream: initialStream(),
    orders: initialOrders(),
  };
}

export function reduce(state: RootState, msg: Msg): RootState {
  if (msg.type === 'nav') {
    return msg.chapter === state.nav.chapter ? state : { ...state, nav: { chapter: msg.chapter } };
  }
  if (msg.type === 'locale') {
    return msg.locale === state.locale ? state : { ...state, locale: msg.locale };
  }
  const slices = {
    params: reduceParams(state.params, msg),
    rotate: reduceRotate(state.rotate, msg),
    bands: reduceBands(state.bands, msg),
    encode: reduceEncode(state.encode, msg),
    decode: reduceDecode(state.decode, msg),
    predict: reducePredict(state.predict, msg),
    axes: reduceAxes(state.axes, msg),
    stream: reduceStream(state.stream, msg),
    orders: reduceOrders(state.orders, msg),
  };
  const changed = (Object.keys(slices) as (keyof typeof slices)[]).some((k) => slices[k] !== state[k]);
  return changed ? { ...state, ...slices } : state;
}
