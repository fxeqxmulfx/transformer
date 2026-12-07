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
import { translator, type Translator } from '../../i18n';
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

function segmentRowName(row: StreamRow, tr: Translator): string {
  switch (row.kind) {
    case 'window':
      return tr.format('orders.windowRow', cellLabel(row));
    case 'imageBegin':
      return tr.t('orders.imageRow');
    case 'imageEnd':
      return tr.t('orders.endRow');
    default:
      return tr.t('orders.textRow');
  }
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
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
    h('p', { className: 'kicker' }, tr.rich('chapter', 8)),
    h('h2', null, tr.t('orders.h2')),
    p(tr.t('orders.p1')),
    p(tr.t('orders.p2')),
    controlSlot,
    panel(tr.t('orders.windowsPanel'), windowGridSlot, windowTableSlot),
    panel(tr.t('orders.visibilityPanel'), visibilitySlot),
    panel(tr.t('orders.offsetsPanel'), offsetSlot),
    panel(tr.t('orders.pixelPanel'), pixelGridSlot, pixelTextSlot),
    panel(tr.t('orders.segmentPanel'), segmentSlot),
    quiz(
      p(tr.t('orders.quizQ')),
      p(tr.t('orders.quizA')),
      tr.t('ui.quiz'),
    ),
    quiz(
      p(tr.t('orders.quiz2Q')),
      p(tr.t('orders.quiz2A')),
      tr.t('ui.quiz'),
    ),
    h('h3', null, tr.t('orders.trainingH')),
    p(tr.t('orders.trainingP')),
    h('p', { className: 'note' }, tr.t('orders.source')),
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
          h('span', { className: 'control-label' }, tr.t('orders.windows')),
          choice(
            [
              { value: 'checkerboard' as WindowOrder, label: tr.t('orders.checkerboard') },
              { value: 'raster' as WindowOrder, label: tr.t('orders.raster') },
            ],
            windowOrder,
            (order: WindowOrder) => send({ type: 'orders/window-order', order }),
          ),
          h('span', { className: 'control-label' }, tr.t('orders.segments')),
          choice(
            [
              { value: 'image-first' as SegmentOrder, label: tr.t('orders.imageFirst') },
              { value: 'text-first' as SegmentOrder, label: tr.t('orders.textFirst') },
            ],
            orders.segmentOrder,
            (order: SegmentOrder) => send({ type: 'orders/segment-order', order }),
          ),
          h('span', { className: 'control-label' }, tr.t('orders.pixels')),
          choice(
            [
              { value: 'raster' as PixelOrder, label: tr.t('orders.raster') },
              { value: 'snake' as PixelOrder, label: tr.t('orders.snake') },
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
          rowLabels: Array.from({ length: ROWS }, (_, r) => tr.format('orders.row', String(r))),
          colLabels: Array.from({ length: COLS }, (_, c) => tr.format('orders.col', String(c))),
          showValues: true,
          format: (v) => String(v),
          textColor: (v) => (v === visit ? '#0c1015' : COLOR.ink),
          title: tr.t('orders.visitOrder'),
        }),
      );
      windowTableSlot.replaceChildren(
        h(
          'table',
          { className: 'grid' },
          h(
            'thead',
            null,
            h(
              'tr',
              null,
              h('th', null, tr.t('orders.colVisit')),
              h('th', null, tr.t('orders.colCell')),
              h('th', null, tr.t('orders.colRow')),
              h('th', null, tr.t('orders.colSummary')),
              h('th', null, tr.t('orders.colEntry')),
              h('th', null, tr.t('orders.colPixel')),
            ),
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
          rowLabels: windows.map((w) => tr.format('orders.visitLabel', String(w.visit))),
          colLabels: windows.map((w) => `${w.visit}`),
          onCell: (a) => send({ type: 'orders/visit', visit: a }),
          title: tr.t('orders.visibilityTitle'),
        }),
      );

      // Offsets from pixel (0, 0) of the selected window to every earlier summary.
      const earlier = windows.filter((w) => (w.visit ?? 0) < visit);
      offsetSlot.replaceChildren(
        earlier.length === 0
          ? p(...tr.rich('orders.firstVisit', String(originY)))
          : h(
              'table',
              { className: 'grid' },
              h(
                'thead',
                null,
                h(
                  'tr',
                  null,
                  h('th', null, tr.t('orders.colEarlier')),
                  h('th', null, tr.t('orders.colSummary')),
                  h('th', null, tex('\\Delta y')),
                  h('th', null, tex('\\Delta x')),
                ),
              ),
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
          title: tr.t('orders.pixelTitle'),
        }),
      );
      pixelTextSlot.replaceChildren(
        p(
          ...tr.rich(
            'orders.pixelText',
            String(cy),
            String(cx),
            String(pixelVisit),
            tex(`L + ${cy}`),
            tex(`L + ${cx}`),
            String(py),
            String(px),
            String(originY),
          ),
        ),
      );

      segmentSlot.replaceChildren(
        h(
          'table',
          { className: 'grid' },
          h('thead', null, h('tr', null, h('th', null, tr.t('orders.colRow')), h('th', null, tr.t('orders.colKind')), h('th', null, tex('(y, x)')))),
          h(
            'tbody',
            null,
            rows.map((r) =>
              h(
                'tr',
                null,
                h('td', null, String(r.index)),
                h('td', null, segmentRowName(r, tr)),
                h('td', null, `(${r.pos[0]}, ${r.pos[1]})`),
              ),
            ),
          ),
        ),
        p(tr.t('orders.segmentNote')),
      );
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
