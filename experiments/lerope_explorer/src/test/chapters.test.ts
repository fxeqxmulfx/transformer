// @vitest-environment happy-dom
// Smoke test: every chapter mounts, shows its text, reacts to ticks and to the messages a reader
// sends, and unmounts without an exception.

import { describe, expect, it } from 'vitest';
import { CHAPTERS } from '../chapters';
import { createKernel } from '../kernel/kernel';
import type { Msg } from '../kernel/messages';

const READER_MESSAGES: Partial<Record<string, Msg[]>> = {
  rotate: [{ type: 'rotate/set', field: 't', value: 5 }, { type: 'rotate/shift', by: 1 }],
  bands: [{ type: 'bands/select', band: 2 }],
  encode: [{ type: 'encode/stage', stage: 3 }, { type: 'encode/scoring', scoring: 'capri' }],
  decode: [{ type: 'decode/step', step: 4 }, { type: 'decode/scoring', scoring: 'capri' }],
  predict: [{ type: 'predict/normalize', normalize: false }, { type: 'predict/draw', u: 0.4 }],
  axes: [{ type: 'axes/band', band: 3 }, { type: 'axes/view', view: 'split' }],
  stream: [{ type: 'stream/order', order: 'raster' }, { type: 'stream/add', kind: 'image' }],
  orders: [{ type: 'orders/window-order', order: 'raster' }, { type: 'orders/pixel-order', order: 'snake' }],
};

describe('chapter views', () => {
  for (const chapter of CHAPTERS) {
    it(`${chapter.id} mounts, reacts and unmounts`, () => {
      const kernel = createKernel();
      const root = document.createElement('div');
      document.body.append(root);
      const unmount = chapter.mount(root, kernel);
      expect(root.textContent?.length ?? 0).toBeGreaterThan(200);
      for (let i = 0; i < 20; i++) kernel.send({ type: 'tick', dt: 0.1 });
      for (const msg of READER_MESSAGES[chapter.id] ?? []) kernel.send(msg);
      expect(root.textContent?.length ?? 0).toBeGreaterThan(200);
      unmount();
      root.remove();
    });
  }
});
