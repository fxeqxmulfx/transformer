// Chapter 8 view: three orders. Which windows, segments and pixels come first, and what each one moves.

import type { Kernel } from '../../kernel/kernel';
import {
  layoutStream,
  pixelPosition,
  pixelVisitOrder,
  windowVisitOrder,
  type PixelOrder,
  type Segment,
  type StreamRow,
  type WindowOrder,
} from '../../math/stream';
import { choice, COLOR, controls, h, p, panel, quiz, tex } from '../../ui/dom';
import { heatMap } from '../../ui/plot';
import type { SegmentOrder } from './state';

const ROWS = 2;
const COLS = 3;
const QUESTION_TOKENS = 3;

function segmentsFor(order: SegmentOrder): Segment[] {
  const image: Segment = { kind: 'image', gridRows: ROWS, gridCols: COLS };
  const text: Segment = { kind: 'text', tokens: QUESTION_TOKENS };
  return order === 'image-first' ? [image, text] : [text, image];
}

function cellLabel(row: StreamRow): string {
  return row.grid ? `(${row.grid[0]}, ${row.grid[1]})` : '';
}

function segmentRowName(row: StreamRow): string {
  switch (row.kind) {
    case 'window':
      return `window ${cellLabel(row)}`;
    case 'imageBegin':
      return 'IMAGE';
    case 'imageEnd':
      return 'END_IMAGE';
    default:
      return row.kind;
  }
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const controlSlot = h('div');
  const windowGridSlot = h('div');
  const windowTableSlot = h('div');
  const visibilitySlot = h('div');
  const offsetSlot = h('div');
  const pixelGridSlot = h('div');
  const pixelTextSlot = h('div');
  const segmentSlot = h('div');

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 8'),
    h('h2', null, 'Order changes who sees whom'),
    p('Three orders decide a Capri-Centi image. The windows of the grid are visited in some order. The segments of the stream are arranged in some order. The pixels of one window are read in some order. Each one changes something, and the three changes are not the same.'),
    p('Start with the windows. A window enters the prefix as one row. Its position is fixed by its grid cell, so the order changes only who sees whom. But entering a window also fixes the prefix length at that moment, and the pixels of the window take that length as their origin. So the window order moves the pixels, relative to every summary that came before.'),
    controlSlot,
    panel('Visit order of the windows', windowGridSlot, windowTableSlot),
    panel('Who can see whom: summaries in visit order', visibilitySlot),
    panel('Offsets from the first pixel of the selected window', offsetSlot),
    panel('Pixel order inside a 4 × 4 tile', pixelGridSlot, pixelTextSlot),
    panel('Segment order: the stream moves, the image does not', segmentSlot),
    quiz(
      p('Visit the same 2 × 3 grid in raster order instead of checkerboard. Does the summary of cell (1, 0) move?'),
      p('No. Its cell fixes its position at (N + 1, N), whatever its visit number. What changes is its entry length, so the origin of its pixels changes, and with it their offsets to every earlier summary.'),
    ),
    quiz(
      p('Change the pixel order from raster to snake. Do the pixel positions change?'),
      p('No. Pixel (y, x) of a window is always at (L + y, L + x). The snake order changes only which pixels are visible to which: a pixel sees the earlier pixels of its own tile. Positions come from the grid, visibility from the order.'),
    ),
    h('h3', null, 'What this means for training'),
    p('Each order is a valid causal sequence. The same weights give different outputs under a different order, because both the positions and the visibility change.'),
    h('p', { className: 'note' }, 'Sources: src/Transformer/CapriCenti/Stream.lean, commitTile and advance; experiments/capri_centi_image_recognize/prefix_tiles.cpp, tile_points (local coordinates plus the prefix length).'),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.orders] as const,
    ([orders]) => {
      const windowOrder = orders.windowOrder;
      const rows = layoutStream(segmentsFor(orders.segmentOrder), windowOrder);
      const windows = rows.filter((r) => r.kind === 'window');
      const visits = windowVisitOrder(ROWS, COLS, windowOrder);
      const visit = Math.min(visits.length - 1, orders.visit);
      const selected = windows[visit];
      const originY = selected?.entryLength ?? 0;

      controlSlot.replaceChildren(
        controls(
          h('span', { className: 'control-label' }, 'windows '),
          choice(
            [
              { value: 'checkerboard' as WindowOrder, label: 'Checkerboard' },
              { value: 'raster' as WindowOrder, label: 'Raster' },
            ],
            windowOrder,
            (order: WindowOrder) => send({ type: 'orders/window-order', order }),
          ),
          h('span', { className: 'control-label' }, 'segments '),
          choice(
            [
              { value: 'image-first' as SegmentOrder, label: 'Image first' },
              { value: 'text-first' as SegmentOrder, label: 'Text first' },
            ],
            orders.segmentOrder,
            (order: SegmentOrder) => send({ type: 'orders/segment-order', order }),
          ),
          h('span', { className: 'control-label' }, 'pixels '),
          choice(
            [
              { value: 'raster' as PixelOrder, label: 'Raster' },
              { value: 'snake' as PixelOrder, label: 'Snake' },
            ],
            orders.pixelOrder,
            (order: PixelOrder) => send({ type: 'orders/pixel-order', order }),
          ),
        ),
      );

      const visitOf = new Map<string, number>();
      visits.forEach(([r, c], k) => visitOf.set(`${r},${c}`, k));
      windowGridSlot.replaceChildren(
        heatMap({
          rows: ROWS,
          cols: COLS,
          cell: 54,
          value: (r, c) => visitOf.get(`${r},${c}`) ?? 0,
          color: (v) => (v === visit ? COLOR.query : '#1b2430'),
          onCell: (r, c) => send({ type: 'orders/visit', visit: visitOf.get(`${r},${c}`) ?? 0 }),
          rowLabels: Array.from({ length: ROWS }, (_, r) => `row ${r}`),
          colLabels: Array.from({ length: COLS }, (_, c) => `col ${c}`),
          showValues: true,
          format: (v) => String(v),
          textColor: (v) => (v === visit ? '#0c1015' : COLOR.ink),
          title: 'visit order',
        }),
      );
      windowTableSlot.replaceChildren(
        h(
          'table',
          { className: 'grid' },
          h(
            'thead',
            null,
            h('tr', null, h('th', null, 'visit'), h('th', null, 'cell'), h('th', null, 'row'), h('th', null, 'summary position'), h('th', null, 'entry length L'), h('th', null, 'pixel (0, 0) at')),
          ),
          h(
            'tbody',
            null,
            windows.map((r) => {
              const L = r.entryLength ?? 0;
              return h(
                'tr',
                { className: r.visit === visit ? 'selected click' : 'click', on: { click: () => send({ type: 'orders/visit', visit: r.visit ?? 0 }) } },
                h('td', null, String(r.visit)),
                h('td', null, cellLabel(r)),
                h('td', null, String(r.index)),
                h('td', null, `(${r.pos[0]}, ${r.pos[1]})`),
                h('td', null, String(L)),
                h('td', null, `(${L}, ${L})`),
              );
            }),
          ),
        ),
      );

      // Window a (row) reads the summaries of the windows visited before it (columns).
      visibilitySlot.replaceChildren(
        heatMap({
          rows: windows.length,
          cols: windows.length,
          cell: 40,
          value: (a, b) => (b < a ? 1 : null),
          color: () => COLOR.key,
          highlightRow: visit,
          rowLabels: windows.map((w) => `visit ${w.visit}`),
          colLabels: windows.map((w) => `${w.visit}`),
          onCell: (a) => send({ type: 'orders/visit', visit: a }),
          title: 'visibility of summaries',
        }),
      );

      // Offsets from pixel (0, 0) of the selected window to every earlier summary.
      const earlier = windows.filter((w) => (w.visit ?? 0) < visit);
      offsetSlot.replaceChildren(
        earlier.length === 0
          ? p('This window is visited first. It sees no earlier summary, and its pixels sit at (L, L) with L = ', String(originY), '.')
          : h(
              'table',
              { className: 'grid' },
              h('thead', null, h('tr', null, h('th', null, 'earlier window'), h('th', null, 'summary position'), h('th', null, tex('\\Delta y')), h('th', null, tex('\\Delta x')))),
              h(
                'tbody',
                null,
                earlier.map((w) =>
                  h(
                    'tr',
                    null,
                    h('td', null, cellLabel(w)),
                    h('td', null, `(${w.pos[0]}, ${w.pos[1]})`),
                    h('td', null, String(originY - w.pos[0])),
                    h('td', null, String(originY - w.pos[1])),
                  ),
                ),
              ),
            ),
      );

      // Pixel order: the 4 × 4 tile, with the selected pixel and what is visible to it.
      const pixels = pixelVisitOrder(4, 4, orders.pixelOrder);
      const pixelVisit = Math.min(pixels.length - 1, orders.pixel);
      const pixelIndex = new Map<string, number>();
      pixels.forEach(([y, x], k) => pixelIndex.set(`${y},${x}`, k));
      const [cy, cx] = pixels[pixelVisit];
      const [py, px] = pixelPosition(originY, cy, cx);
      pixelGridSlot.replaceChildren(
        heatMap({
          rows: 4,
          cols: 4,
          cell: 46,
          value: (y, x) => pixelIndex.get(`${y},${x}`) ?? 0,
          color: (v) => (v === pixelVisit ? COLOR.query : v < pixelVisit ? '#2a3a4d' : '#1b2430'),
          onCell: (y, x) => send({ type: 'orders/pixel', pixel: pixelIndex.get(`${y},${x}`) ?? 0 }),
          showValues: true,
          format: (v) => String(v),
          textColor: (v) => (v === pixelVisit ? '#0c1015' : COLOR.ink),
          title: 'pixel visit order',
        }),
      );
      pixelTextSlot.replaceChildren(
        p(
          `Pixel (${cy}, ${cx}) is visit ${pixelVisit}. Its position is (`,
          tex(`L + ${cy}`),
          ', ',
          tex(`L + ${cx}`),
          `) = (${py}, ${px}), with L = ${originY}. Lighter cells come earlier and are visible to it; darker cells come later.`,
        ),
      );

      segmentSlot.replaceChildren(
        h(
          'table',
          { className: 'grid' },
          h('thead', null, h('tr', null, h('th', null, 'row'), h('th', null, 'kind'), h('th', null, tex('(y, x)')))),
          h(
            'tbody',
            null,
            rows.map((r) =>
              h(
                'tr',
                null,
                h('td', null, String(r.index)),
                h('td', null, segmentRowName(r)),
                h('td', null, `(${r.pos[0]}, ${r.pos[1]})`),
              ),
            ),
          ),
        ),
        p('Change the segment order and the image rows all move by the same amount. The distances among them, and between each window and its own pixels, stay the same. What changes is the distance from the question to the image.'),
      );
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
