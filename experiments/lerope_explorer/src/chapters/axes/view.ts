// Chapter 6 view: two axes. Even bands follow y, odd bands follow x, and the score is additive.

import type { Kernel } from '../../kernel/kernel';
import type { ParamsState } from '../../kernel/params';
import { axialAngles, axialFrequencies, bandAxis } from '../../math/rope';
import { translator, type Translator } from '../../i18n';
import { bandColor, button, choice, COLOR, controls, h, p, panel, quiz, signedColor, slider, svg, tex } from '../../ui/dom';
import { heatMap } from '../../ui/plot';
import type { AxesView } from './state';

const HALF = 10; // offsets from −10 to 10 on each axis

function axisColor(j: number): string {
  return bandAxis(j) === 0 ? COLOR.y : COLOR.x;
}

/** Score of two identical unit chunks at offset (dy, dx), summed over bands and divided by B. */
function scoreAt(freqs: number[], dy: number, dx: number): number {
  const angles = axialAngles([dy, dx], freqs);
  return angles.reduce((acc, a) => acc + Math.cos(a), 0) / freqs.length;
}

function yPart(freqs: number[], dy: number): number {
  return freqs.reduce((acc, omega, j) => (bandAxis(j) === 0 ? acc + Math.cos(omega * dy) : acc), 0) / freqs.length;
}

function xPart(freqs: number[], dx: number): number {
  return freqs.reduce((acc, omega, j) => (bandAxis(j) === 1 ? acc + Math.cos(omega * dx) : acc), 0) / freqs.length;
}

function dial(angle: number, color: string): SVGSVGElement {
  const r = 17;
  const c = 20;
  const x = c + r * Math.cos(angle);
  const y = c - r * Math.sin(angle);
  return svg(
    'svg',
    { viewBox: '0 0 40 40', width: 40, height: 40, class: 'dial' },
    svg('circle', { cx: c, cy: c, r, fill: 'none', stroke: COLOR.grid, 'stroke-width': 1.5 }),
    svg('line', { x1: c, y1: c, x2: x, y2: y, stroke: color, 'stroke-width': 2.5, 'stroke-linecap': 'round' }),
  );
}

function offsetMap(title: string, value: (dy: number, dx: number) => number, color: (v: number) => string): HTMLElement {
  const n = 2 * HALF + 1;
  return h(
    'div',
    { className: 'mini' },
    h('div', { className: 'note' }, title),
    heatMap({
      rows: n,
      cols: n,
      cell: 12,
      value: (r, c) => value(r - HALF, c - HALF),
      color,
      title,
    }),
  );
}

function scoreViews(params: ParamsState, view: AxesView, band: number, tr: Translator): HTMLElement {
  const freqs = axialFrequencies(params.dh, params.scales.slice(0, params.dh / 2));
  const B = freqs.length;
  if (view === 'sum') {
    return h(
      'div',
      { className: 'maps' },
      offsetMap(tr.t('axes.mapFull'), (dy, dx) => scoreAt(freqs, dy, dx), (v) => signedColor(v)),
    );
  }
  if (view === 'split') {
    return h(
      'div',
      { className: 'maps' },
      offsetMap(tr.t('axes.mapF'), (dy) => yPart(freqs, dy), (v) => signedColor(v)),
      h('div', { className: 'op' }, '+'),
      offsetMap(tr.t('axes.mapG'), (_dy, dx) => xPart(freqs, dx), (v) => signedColor(v)),
      h('div', { className: 'op' }, '='),
      offsetMap(tr.t('axes.mapS'), (dy, dx) => yPart(freqs, dy) + xPart(freqs, dx), (v) => signedColor(v)),
    );
  }
  const omega = freqs[band];
  const axis = bandAxis(band);
  return h(
    'div',
    { className: 'maps' },
    offsetMap(
      tr.format('axes.mapBand', String(band), axis === 0 ? 'y' : 'x'),
      (dy, dx) => Math.cos(omega * (axis === 0 ? dy : dx)) / B,
      (v) => signedColor(v * B),
    ),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const bandSlot = h('div', { className: 'choice' });
  const tableSlot = h('div');
  const mapSlot = h('div');
  const viewSlot = h('div');
  const dialSlot = h('div', { className: 'dials' });
  const posSlot = h('div');

  const maps = panel(
    tr.t('axes.mapsPanel'),
    viewSlot,
    mapSlot,
    h('p', { className: 'note' }, tr.t('axes.mapsNote')),
  );
  const dials = panel(
    tr.t('axes.dialsPanel'),
    posSlot,
    dialSlot,
    h('p', { className: 'note' }, tr.t('axes.dialsNote')),
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 6)),
    h('h2', null, tr.t('axes.h2')),
    p(...tr.rich('axes.p1', tex('y'), tex('x'), tex('y'), tex('x'), tex('2k'), tex('2k+1'), tex('10000^{-4k/d_h}'))),
    p(...tr.rich('axes.p2', tex('d_h = 8'), tex('\\delta_j'), tex('d_h/2'))),
    bandSlot,
    tableSlot,
    quiz(
      p(tr.t('axes.quizQ')),
      p(...tr.rich('axes.quizA', tex('x\\,\\hat\\theta_j'))),
      tr.t('ui.quiz'),
    ),
    p(tr.t('axes.p3')),
    maps,
    quiz(
      p(tr.t('axes.quiz2Q')),
      p(...tr.rich('axes.quiz2A', tex('S(\\Delta y,\\Delta x) = F(\\Delta y) + G(\\Delta x)'))),
      tr.t('ui.quiz'),
    ),
    dials,
    h('h3', null, tr.t('axes.notH')),
    p(tr.t('axes.notP')),
    h('p', { className: 'note' }, tr.t('axes.source')),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.params, s.axes] as const,
    ([params, axes]) => {
      const freqs = axialFrequencies(params.dh, params.scales.slice(0, params.dh / 2));
      const B = freqs.length;
      bandSlot.replaceChildren(
        h('span', { className: 'control-label' }, tr.t('axes.band')),
        ...Array.from({ length: B }, (_, j) =>
          button(String(j), () => send({ type: 'axes/band', band: j }), j === axes.band ? 'active' : ''),
        ),
      );
      tableSlot.replaceChildren(
        h(
          'table',
          { className: 'grid' },
          h(
            'thead',
            null,
            h(
              'tr',
              null,
              h('th', null, tr.t('axes.colBand')),
              h('th', null, tr.t('axes.colFollows')),
              h('th', null, tr.t('axes.colBase')),
              h('th', null, tex('\\hat\\theta_j')),
              h('th', null, tr.t('axes.colWavelength')),
            ),
          ),
          h(
            'tbody',
            null,
            freqs.map((omega, j) =>
              h(
                'tr',
                { style: { color: j === axes.band ? bandColor(j) : undefined } },
                h('td', null, String(j)),
                h('td', { style: { color: axisColor(j) } }, bandAxis(j) === 0 ? 'y' : 'x'),
                h('td', null, (omega / Math.exp(params.scales[j] ?? 0)).toExponential(2)),
                h('td', null, omega.toExponential(2)),
                h('td', null, (2 * Math.PI / omega).toFixed(1)),
              ),
            ),
          ),
        ),
      );
      viewSlot.replaceChildren(
        choice(
          [
            { value: 'sum' as AxesView, label: tr.t('axes.viewSum') },
            { value: 'split' as AxesView, label: tr.t('axes.viewSplit') },
            { value: 'band' as AxesView, label: tr.t('axes.viewBand') },
          ],
          axes.view,
          (view: AxesView) => send({ type: 'axes/view', view }),
        ),
      );
      mapSlot.replaceChildren(scoreViews(params, axes.view, axes.band, tr));
      posSlot.replaceChildren(
        controls(
          slider({ label: tex('y'), min: 0, max: 40, step: 1, value: axes.y, format: (v) => String(v), onInput: (y) => send({ type: 'axes/pos', y, x: kernel.getState().axes.x }) }),
          slider({ label: tex('x'), min: 0, max: 40, step: 1, value: axes.x, format: (v) => String(v), onInput: (x) => send({ type: 'axes/pos', y: kernel.getState().axes.y, x }) }),
        ),
      );
      const angles = axialAngles([axes.y, axes.x], freqs);
      dialSlot.replaceChildren(...angles.map((a, j) => h('div', { className: 'dial-cell' }, dial(a, axisColor(j)), h('div', { className: 'note' }, String(j)))));
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
