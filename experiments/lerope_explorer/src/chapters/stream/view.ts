// Chapter 7 view: a typed stream of text and images. Where each row sits on the plane.

import type { Kernel } from '../../kernel/kernel';
import { layoutStream, type Segment, type StreamRow } from '../../math/stream';
import { button, choice, COLOR, controls, h, p, panel, quiz, slider, svg, tex } from '../../ui/dom';
import { MAX_SEGMENTS } from './state';
import type { WindowOrder } from '../../math/stream';

const PLANE = 460;
const PAD = 36;

function kindColor(row: StreamRow): string {
  if (row.kind === 'text') return COLOR.text;
  if (row.kind === 'window') return COLOR.window;
  return COLOR.control;
}

function kindName(row: StreamRow): string {
  switch (row.kind) {
    case 'text': return 'text (1D)';
    case 'imageBegin': return 'IMAGE (1D)';
    case 'imageEnd': return 'END_IMAGE (1D)';
    case 'window': return 'window summary (2D)';
  }
}

function plane(rows: StreamRow[], selected: number): SVGSVGElement {
  const maxPos = Math.max(1, ...rows.flatMap((r) => r.pos));
  const n = maxPos + 1;
  const scale = (v: number) => PAD + (v / n) * (PLANE - 2 * PAD);
  const sx = (x: number) => scale(x);
  const sy = (y: number) => PLANE - scale(y);
  const children: (SVGElement | string)[] = [
    svg('rect', { x: PAD, y: PAD, width: PLANE - 2 * PAD, height: PLANE - 2 * PAD, fill: 'none', stroke: COLOR.grid }),
    svg('line', { x1: sx(0), y1: sy(0), x2: sx(n), y2: sy(n), stroke: COLOR.muted, 'stroke-dasharray': '4 4' }),
    svg('text', { x: sx(n * 0.5) + 12, y: sy(n * 0.5) + 18, fill: COLOR.muted, 'font-size': 11 }, 'diagonal: text and controls'),
    svg('text', { x: PLANE / 2, y: PLANE - 6, fill: COLOR.x, 'font-size': 12, 'text-anchor': 'middle' }, 'x position'),
    svg('text', { x: 10, y: PLANE / 2, fill: COLOR.y, 'font-size': 12, transform: `rotate(-90 10 ${PLANE / 2})`, 'text-anchor': 'middle' }, 'y position'),
  ];
  // The sequence as a path, so the jumps from the diagonal into a grid and back are visible.
  const path = rows.map((r, i) => `${i === 0 ? 'M' : 'L'} ${sx(r.pos[1]).toFixed(1)} ${sy(r.pos[0]).toFixed(1)}`).join(' ');
  children.push(svg('path', { d: path, fill: 'none', stroke: COLOR.muted, 'stroke-width': 1, opacity: 0.6 }));
  const sel = rows[selected];
  if (sel) {
    for (const r of rows) {
      if (r.index > sel.index) continue; // causal: only rows at or before the selected one are visible
      if (r.index === sel.index) continue;
      children.push(svg('line', { x1: sx(sel.pos[1]), y1: sy(sel.pos[0]), x2: sx(r.pos[1]), y2: sy(r.pos[0]), stroke: COLOR.key, 'stroke-width': 1, opacity: 0.25 }));
    }
  }
  for (const r of rows) {
    const cx = sx(r.pos[1]);
    const cy = sy(r.pos[0]);
    children.push(svg('circle', { cx, cy, r: r.index === selected ? 7 : 5, fill: kindColor(r), stroke: r.index === selected ? COLOR.query : 'none', 'stroke-width': 2.5 }));
    if (r.kind === 'window' && r.visit !== undefined) {
      children.push(svg('text', { x: cx + 8, y: cy - 6, fill: COLOR.ink, 'font-size': 11 }, `${r.visit}`));
    }
  }
  return svg('svg', { viewBox: `0 0 ${PLANE} ${PLANE}`, width: PLANE, height: PLANE, class: 'figure', role: 'img', 'aria-label': 'Rotary positions of the stream on the plane' }, ...children);
}

function rowTable(rows: StreamRow[], selected: number, onSelect: (row: number) => void): HTMLElement {
  return h(
    'div',
    { className: 'scroll' },
    h(
      'table',
      { className: 'grid' },
      h('thead', null, h('tr', null, h('th', null, 'row'), h('th', null, 'kind'), h('th', null, tex('(y, x)')), h('th', null, 'cell'), h('th', null, 'prefix length'))),
      h(
        'tbody',
        null,
        rows.map((r) =>
          h(
            'tr',
            { className: r.index === selected ? 'selected click' : 'click', on: { click: () => onSelect(r.index) } },
            h('td', null, String(r.index)),
            h('td', null, kindName(r)),
            h('td', null, `(${r.pos[0]}, ${r.pos[1]})`),
            h('td', null, r.grid ? `(${r.grid[0]}, ${r.grid[1]})` : ''),
            h('td', null, r.entryLength !== undefined ? String(r.entryLength) : ''),
          ),
        ),
      ),
    ),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const segmentSlot = h('div');
  const planeSlot = h('div', { className: 'plot' });
  const tableSlot = h('div');
  const orderSlot = h('div');

  const builder = panel(
    'Build a stream',
    segmentSlot,
    orderSlot,
  );
  const figure = panel(
    'Where each row sits',
    h('div', { className: 'figure-row' }, planeSlot, h('div', { className: 'stack' }, p('Each dot is a row, placed at its (y, x) position. The thin path follows the sequence. Click a row in the table to trace which earlier rows it can see.'))),
    tableSlot,
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 7'),
    h('h2', null, 'From a line to a plane, and back'),
    p('The stream mixes two shapes. Text is a line: one token after another. An image is a grid: its windows cover a plane. One rotary scheme must serve both. How does a text token after an image know where it is?'),
    p('The rule is short. Text and control rows put their causal index on both axes, so they sit on the diagonal. An IMAGE opener at row ', tex('r'), ' sets an origin ', tex('N = r + 1'), '. Window ', tex('(g_y, g_x)'), ' then sits at ', tex('(N + g_y,\\; N + g_x)'), '. After the window summaries, END_IMAGE takes the next index and goes back onto the diagonal.'),
    builder,
    figure,
    p('In the README example, IMAGE is row 99 and the origin is 100. A 2 × 3 grid puts its six summaries at (100, 100), (100, 102), (101, 101), (100, 101), (101, 100) and (101, 102), in checkerboard order. END_IMAGE is row 106 at (106, 106).'),
    quiz(
      p('A text token follows END_IMAGE at row 106. Where is it?'),
      p('At (107, 107), on the diagonal again. Its distance to window (0, 0) at (100, 100) is 7 on each axis, and its distance to window (1, 2) at (101, 102) is (6, 5). The same text token sees each window at a different two-axis offset, so the 2D layout shows through the diagonal.'),
    ),
    h('h3', null, 'A note on the text frequencies'),
    p('The first two chapters used the paper\'s one-dimensional grid, 1, 0.1, 0.01, 0.001 for ', tex('d_h = 8'), '. The typed stream uses the two-axis grid, and text uses it too: a text row sits at ', tex('(k, k)'), ', so the two bands of each pair turn by the same amount. The frequencies that text sees are 1, 1, 0.01, 0.01. The paper\'s grid survives in the code only for four-column positions, which the archived isolated encoder used. The test suite pins the two-axis grid.'),
    h('p', { className: 'note' }, 'Sources: src/Transformer/CapriCenti/Stream.lean (globalPoint, tilePoint, openImage) and README.md, "One typed stream".'),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.stream] as const,
    ([stream]) => {
      const rows = layoutStream(stream.segments, stream.order);
      const selected = Math.min(rows.length - 1, stream.row);
      segmentSlot.replaceChildren(
        ...stream.segments.map((seg, i) => segmentEditor(seg, i, send, stream.segments.length)),
        controls(
          button('+ text', () => send({ type: 'stream/add', kind: 'text' }), 'ghost'),
          button('+ image', () => send({ type: 'stream/add', kind: 'image' }), 'ghost'),
          h('span', { className: 'note' }, `${stream.segments.length} of ${MAX_SEGMENTS} segments, ${rows.length} rows`),
        ),
      );
      orderSlot.replaceChildren(
        controls(
          h('span', { className: 'control-label' }, 'window order '),
          choice(
            [
              { value: 'checkerboard' as WindowOrder, label: 'Checkerboard' },
              { value: 'raster' as WindowOrder, label: 'Raster' },
            ],
            stream.order,
            (order: WindowOrder) => send({ type: 'stream/order', order }),
          ),
        ),
      );
      planeSlot.replaceChildren(plane(rows, selected));
      tableSlot.replaceChildren(rowTable(rows, selected, (row) => send({ type: 'stream/row', row })));
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}

function segmentEditor(seg: Segment, index: number, send: (m: Parameters<Kernel['send']>[0]) => void, count: number): HTMLElement {
  const remove = count > 1 ? button('remove', () => send({ type: 'stream/remove', segment: index }), 'ghost') : null;
  if (seg.kind === 'text') {
    return h(
      'div',
      { className: 'controls' },
      h('span', { className: 'control-label', style: { color: COLOR.text } }, `${index + 1}. text`),
      slider({ label: 'tokens', min: 1, max: 8, step: 1, value: seg.tokens, format: (v) => String(v), onInput: (tokens) => send({ type: 'stream/text', segment: index, tokens }) }),
      remove,
    );
  }
  return h(
    'div',
    { className: 'controls' },
    h('span', { className: 'control-label', style: { color: COLOR.window } }, `${index + 1}. image`),
    slider({ label: 'rows', min: 1, max: 4, step: 1, value: seg.gridRows, format: (v) => String(v), onInput: (rows) => send({ type: 'stream/grid', segment: index, rows, cols: seg.gridCols }) }),
    slider({ label: 'cols', min: 1, max: 4, step: 1, value: seg.gridCols, format: (v) => String(v), onInput: (cols) => send({ type: 'stream/grid', segment: index, rows: seg.gridRows, cols }) }),
    remove,
  );
}
