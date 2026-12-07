// The chapters, in reading order. Each one mounts its own view into the article element.

import type { Kernel } from '../kernel/kernel';
import type { ChapterId } from '../kernel/messages';
import { mount as mountRotate } from './rotate/view';
import { mount as mountBands } from './bands/view';
import { mount as mountEncode } from './encode/view';
import { mount as mountDecode } from './decode/view';
import { mount as mountPredict } from './predict/view';
import { mount as mountAxes } from './axes/view';
import { mount as mountStream } from './stream/view';
import { mount as mountOrders } from './orders/view';

export interface ChapterSpec {
  id: ChapterId;
  title: string;
  mount: (root: HTMLElement, kernel: Kernel) => () => void;
}

export const CHAPTERS: ChapterSpec[] = [
  { id: 'rotate', title: 'One pair turns', mount: mountRotate },
  { id: 'bands', title: 'Many bands, one scale each', mount: mountBands },
  { id: 'encode', title: 'Encoding a sequence', mount: mountEncode },
  { id: 'decode', title: 'Decoding, token by token', mount: mountDecode },
  { id: 'predict', title: 'Prediction and the table', mount: mountPredict },
  { id: 'axes', title: 'Two axes: a patch grid', mount: mountAxes },
  { id: 'stream', title: 'From a line to a plane', mount: mountStream },
  { id: 'orders', title: 'Order changes who sees whom', mount: mountOrders },
];
