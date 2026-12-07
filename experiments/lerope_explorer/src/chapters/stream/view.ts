// Chapter 7 view: a typed stream of text and images. Where each row sits on the plane.

import type { Kernel } from '../../kernel/kernel';
import { layoutStream, type Segment, type StreamRow, type WindowOrder } from '../../math/stream';
import { translator, type Key, type Translator } from '../../i18n';
import { button, choice, COLOR, controls, h, p, panel, quiz, slider, svg, tex } from '../../ui/dom';
import { MAX_SEGMENTS } from './state';

const PLANE = 460;
const PAD = 36;

function kindColor(row: StreamRow): string {
  if (row.kind === 'text') return COLOR.text;
  if (row.kind === 'window') return COLOR.window;
  return COLOR.control;
}

const KIND_KEYS: Record<StreamRow['kind'], Key> = {
  text: 'stream.kindText',
  imageBegin: 'stream.kindImage',
  imageEnd: 'stream.kindEnd',
  window: 'stream.kindWindow',
};

function plane(rows: StreamRow[], selected: number, tr: Translator): SVGSVGElement {
  const maxPos = Math.max(1, ...rows.flatMap((r) => r.pos));
  const n = maxPos + 1;
  const scale = (v: number) => PAD + (v / n) * (PLANE - 2 * PAD);
  const sx = (x: number) => scale(x);
  const sy = (y: number) => PLANE - scale(y);
  const children: (SVGElement | string)[] = [
    svg('rect', { x: PAD, y: PAD, width: PLANE - 2 * PAD, height: PLANE - 2 * PAD, fill: 'none', stroke: COLOR.grid }),
    svg('line', { x1: sx(0), y1: sy(0), x2: sx(n), y2: sy(n), stroke: COLOR.muted, 'stroke-dasharray': '4 4' }),
    svg('text', { x: sx(n * 0.5) + 12, y: sy(n * 0.5) + 18, fill: COLOR.muted, 'font-size': 11 }, tr.t('stream.diagonal')),
    svg('text', { x: PLANE / 2, y: PLANE - 6, fill: COLOR.x, 'font-size': 12, 'text-anchor': 'middle' }, tr.t('stream.xPos')),
    svg('text', { x: 10, y: PLANE / 2, fill: COLOR.y, 'font-size': 12, transform: `rotate(-90 10 ${PLANE / 2})`, 'text-anchor': 'middle' }, tr.t('stream.yPos')),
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
  return svg('svg', { viewBox: `0 0 ${PLANE} ${PLANE}`, width: PLANE, height: PLANE, class: 'figure', role: 'img', 'aria-label': tr.t('stream.aria') }, ...children);
}

function rowTable(rows: StreamRow[], selected: number, onSelect: (row: number) => void, tr: Translator): HTMLElement {
  return h(
    'div',
    { className: 'scroll' },
    h(
      'table',
      { className: 'grid' },
      h(
        'thead',
        null,
        h('tr', null, h('th', null, tr.t('stream.colRow')), h('th', null, tr.t('stream.colKind')), h('th', null, tex('(y, x)')), h('th', null, tr.t('stream.colCell')), h('th', null, tr.t('stream.colPrefix'))),
      ),
      h(
        'tbody',
        null,
        rows.map((r) =>
          h(
            'tr',
            { className: r.index === selected ? 'selected click' : 'click', on: { click: () => onSelect(r.index) } },
            h('td', null, String(r.index)),
            h('td', null, tr.t(KIND_KEYS[r.kind])),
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
  const tr = translator(kernel.getState().locale);
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const segmentSlot = h('div');
  const planeSlot = h('div', { className: 'plot' });
  const tableSlot = h('div');
  const orderSlot = h('div');

  const builder = panel(tr.t('stream.buildPanel'), segmentSlot, orderSlot);
  const figure = panel(
    tr.t('stream.figurePanel'),
    h('div', { className: 'figure-row' }, planeSlot, h('div', { className: 'stack' }, p(tr.t('stream.figNote')))),
    tableSlot,
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 7)),
    h('h2', null, tr.t('stream.h2')),
    p(tr.t('stream.p1')),
    p(...tr.rich('stream.p2', tex('r'), tex('N = r + 1'), tex('(g_y, g_x)'), tex('(N + g_y,\\; N + g_x)'))),
    builder,
    figure,
    p(tr.t('stream.readme')),
    quiz(
      p(tr.t('stream.quizQ')),
      p(tr.t('stream.quizA')),
      tr.t('ui.quiz'),
    ),
    h('h3', null, tr.t('stream.freqH')),
    p(...tr.rich('stream.freq', tex('d_h = 8'), tex('(k, k)'))),
    h('p', { className: 'note' }, tr.t('stream.source')),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.stream] as const,
    ([stream]) => {
      const rows = layoutStream(stream.segments, stream.order);
      const selected = Math.min(rows.length - 1, stream.row);
      segmentSlot.replaceChildren(
        ...stream.segments.map((seg, i) => segmentEditor(seg, i, send, stream.segments.length, tr)),
        controls(
          button(tr.t('stream.addText'), () => send({ type: 'stream/add', kind: 'text' }), 'ghost'),
          button(tr.t('stream.addImage'), () => send({ type: 'stream/add', kind: 'image' }), 'ghost'),
          h('span', { className: 'note' }, ...tr.rich('stream.status', String(stream.segments.length), String(MAX_SEGMENTS), String(rows.length))),
        ),
      );
      orderSlot.replaceChildren(
        controls(
          h('span', { className: 'control-label' }, tr.t('stream.windowOrder')),
          choice(
            [
              { value: 'checkerboard' as WindowOrder, label: tr.t('stream.checkerboard') },
              { value: 'raster' as WindowOrder, label: tr.t('stream.raster') },
            ],
            stream.order,
            (order: WindowOrder) => send({ type: 'stream/order', order }),
          ),
        ),
      );
      planeSlot.replaceChildren(plane(rows, selected, tr));
      tableSlot.replaceChildren(rowTable(rows, selected, (row) => send({ type: 'stream/row', row }), tr));
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}

function segmentEditor(seg: Segment, index: number, send: (m: Parameters<Kernel['send']>[0]) => void, count: number, tr: Translator): HTMLElement {
  const remove = count > 1 ? button(tr.t('stream.remove'), () => send({ type: 'stream/remove', segment: index }), 'ghost') : null;
  if (seg.kind === 'text') {
    return h(
      'div',
      { className: 'controls' },
      h('span', { className: 'control-label', style: { color: COLOR.text } }, `${index + 1}. ${tr.t('stream.text')}`),
      slider({ label: tr.t('stream.tokens'), min: 1, max: 8, step: 1, value: seg.tokens, format: (v) => String(v), onInput: (tokens) => send({ type: 'stream/text', segment: index, tokens }) }),
      remove,
    );
  }
  return h(
    'div',
    { className: 'controls' },
    h('span', { className: 'control-label', style: { color: COLOR.window } }, `${index + 1}. ${tr.t('stream.image')}`),
    slider({ label: tr.t('stream.rows'), min: 1, max: 4, step: 1, value: seg.gridRows, format: (v) => String(v), onInput: (rows) => send({ type: 'stream/grid', segment: index, rows, cols: seg.gridCols }) }),
    slider({ label: tr.t('stream.cols'), min: 1, max: 4, step: 1, value: seg.gridCols, format: (v) => String(v), onInput: (cols) => send({ type: 'stream/grid', segment: index, rows: seg.gridRows, cols }) }),
    remove,
  );
}
