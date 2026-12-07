// Chapter 6 view: two axes. Even bands follow y, odd bands follow x, and the score is additive.

import type { Kernel } from '../../kernel/kernel';
import type { ParamsState } from '../../kernel/params';
import { axialAngles, axialFrequencies, bandAxis } from '../../math/rope';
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

function scoreViews(params: ParamsState, view: AxesView, band: number): HTMLElement {
  const freqs = axialFrequencies(params.dh, params.scales.slice(0, params.dh / 2));
  const B = freqs.length;
  if (view === 'sum') {
    return h(
      'div',
      { className: 'maps' },
      offsetMap('S(Δy, Δx), the full score', (dy, dx) => scoreAt(freqs, dy, dx), (v) => signedColor(v)),
    );
  }
  if (view === 'split') {
    return h(
      'div',
      { className: 'maps' },
      offsetMap('F(Δy): even bands, one axis', (dy) => yPart(freqs, dy), (v) => signedColor(v)),
      h('div', { className: 'op' }, '+'),
      offsetMap('G(Δx): odd bands, the other axis', (_dy, dx) => xPart(freqs, dx), (v) => signedColor(v)),
      h('div', { className: 'op' }, '='),
      offsetMap('S = F + G', (dy, dx) => yPart(freqs, dy) + xPart(freqs, dx), (v) => signedColor(v)),
    );
  }
  const omega = freqs[band];
  const axis = bandAxis(band);
  return h(
    'div',
    { className: 'maps' },
    offsetMap(
      `band ${band}: cos(θ̂ · Δ${axis === 0 ? 'y' : 'x'}) / B`,
      (dy, dx) => Math.cos(omega * (axis === 0 ? dy : dx)) / B,
      (v) => signedColor(v * B),
    ),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const bandSlot = h('div', { className: 'choice' });
  const tableSlot = h('div');
  const mapSlot = h('div');
  const viewSlot = h('div');
  const dialSlot = h('div', { className: 'dials' });
  const posSlot = h('div');

  const maps = panel(
    'Which offsets the score rewards',
    viewSlot,
    mapSlot,
    h('p', { className: 'note' }, 'Each map is a grid of offsets (Δy down, Δx across) from −10 to 10. Identical unit content, so only the position acts. Blue bands follow y, green bands follow x.'),
  );
  const dials = panel(
    'Where the query sits: one dial per band',
    posSlot,
    dialSlot,
    h('p', { className: 'note' }, 'Each dial shows the angle of one band at the query position. Moving y turns the blue (even) dials. Moving x turns the green (odd) ones.'),
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 6'),
    h('h2', null, 'Two axes: a patch grid'),
    p('A picture is a grid of patches, not a line. A patch needs two coordinates, row ', tex('y'), ' and column ', tex('x'), '. The simplest extension is to give each band one axis. Here the even bands turn with ', tex('y'), ', and the odd bands turn with ', tex('x'), '. Bands ', tex('2k'), ' and ', tex('2k+1'), ' share one base frequency, ', tex('10000^{-4k/d_h}'), ', so each frequency appears once for each axis.'),
    p('For ', tex('d_h = 8'), ' the four bands are: band 0 follows y at frequency 1, band 1 follows x at frequency 1, band 2 follows y at 0.01, and band 3 follows x at 0.01. Each band has its own learned log-scale ', tex('\\delta_j'), '. The model keeps one vector of them, of length ', tex('d_h/2'), ', and every block and head reads the same one.'),
    bandSlot,
    tableSlot,
    quiz(
      p('Move a patch one column to the right. Which bands turn?'),
      p('The odd bands only. Their angle is ', tex('x\\,\\hat\\theta_j'), ', so a change in x moves them, and the even bands follow y, which did not change.'),
    ),
    p('Now look at the score. Each band sees one axis, so the logit map is a sum of two parts: a function of the row offset and a function of the column offset. No term mixes the two.'),
    maps,
    quiz(
      p('Can the score prefer a diagonal neighbour, offset (1, 1), more than the sum of its row and column preferences?'),
      p('No. Within a head, ', tex('S(\\Delta y,\\Delta x) = F(\\Delta y) + G(\\Delta x)'), ' exactly, so the diagonal value is the sum of the two separate ones. Capri-Centi then scales the whole row by one factor that does not depend on the offset, so the additive structure survives. The softmax that follows is not additive.'),
    ),
    dials,
    h('h3', null, 'What 2D LeRoPE is not'),
    p('It is not a rotation in the plane of the two coordinates at once. Each band is still a pair of numbers turned by one angle, chosen by the axis of that band. The score therefore has no cross term, and a band never mixes the row with the column.'),
    h('p', { className: 'note' }, 'Source: experiments/capri_centi_image_recognize/model.cpp, rotary_angles with the two-axis pairing and the delta parameter.'),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.params, s.axes] as const,
    ([params, axes]) => {
      const freqs = axialFrequencies(params.dh, params.scales.slice(0, params.dh / 2));
      const B = freqs.length;
      bandSlot.replaceChildren(
        h('span', { className: 'control-label' }, 'band '),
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
            h('tr', null, h('th', null, 'band'), h('th', null, 'follows'), h('th', null, 'base'), h('th', null, tex('\\hat\\theta_j')), h('th', null, 'wavelength')),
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
            { value: 'sum' as AxesView, label: 'Full score' },
            { value: 'split' as AxesView, label: 'Y part + X part' },
            { value: 'band' as AxesView, label: 'One band' },
          ],
          axes.view,
          (view: AxesView) => send({ type: 'axes/view', view }),
        ),
      );
      mapSlot.replaceChildren(scoreViews(params, axes.view, axes.band));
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
