// The chapters, in reading order. Each one mounts its own view into the article element.

import type { Kernel } from '../kernel/kernel';
import type { ChapterId } from '../kernel/messages';
import type { Key } from '../i18n';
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
  /** The dictionary key of the title shown in the contents list and the pager. */
  titleKey: Key;
  mount: (root: HTMLElement, kernel: Kernel) => () => void;
}

export const CHAPTERS: ChapterSpec[] = [
  { id: 'rotate', titleKey: 'title.rotate', mount: mountRotate },
  { id: 'bands', titleKey: 'title.bands', mount: mountBands },
  { id: 'encode', titleKey: 'title.encode', mount: mountEncode },
  { id: 'decode', titleKey: 'title.decode', mount: mountDecode },
  { id: 'predict', titleKey: 'title.predict', mount: mountPredict },
  { id: 'axes', titleKey: 'title.axes', mount: mountAxes },
  { id: 'stream', titleKey: 'title.stream', mount: mountStream },
  { id: 'orders', titleKey: 'title.orders', mount: mountOrders },
];
