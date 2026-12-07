// Every message the kernel accepts. A view builds one of these and sends it; nothing else
// changes the state.

import type { ParamsMsg } from './params';
import type { RotateMsg } from '../chapters/rotate/state';
import type { BandsMsg } from '../chapters/bands/state';
import type { EncodeMsg } from '../chapters/encode/state';
import type { DecodeMsg } from '../chapters/decode/state';
import type { PredictMsg } from '../chapters/predict/state';
import type { AxesMsg } from '../chapters/axes/state';
import type { StreamMsg } from '../chapters/stream/state';
import type { OrdersMsg } from '../chapters/orders/state';
import type { Locale } from '../i18n';

export const CHAPTER_IDS = [
  'rotate',
  'bands',
  'encode',
  'decode',
  'predict',
  'axes',
  'stream',
  'orders',
] as const;
export type ChapterId = (typeof CHAPTER_IDS)[number];

export type NavMsg = { type: 'nav'; chapter: ChapterId };
export type TickMsg = { type: 'tick'; dt: number };
export type LocaleMsg = { type: 'locale'; locale: Locale };

export type Msg =
  | NavMsg
  | TickMsg
  | LocaleMsg
  | ParamsMsg
  | RotateMsg
  | BandsMsg
  | EncodeMsg
  | DecodeMsg
  | PredictMsg
  | AxesMsg
  | StreamMsg
  | OrdersMsg;
