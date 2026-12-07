// Chapter 1 view: a query and a key, each one 2D chunk, turned by their own positions.

import type { Kernel } from '../../kernel/kernel';
import { translator } from '../../i18n';
import { button, COLOR, controls, h, p, panel, quiz, slider, svg, tex } from '../../ui/dom';
import { targetAngles, type RotateState } from './state';

const SIZE = 340;
const C = SIZE / 2;
const R = 124;
const ARC_RADIUS = 64;

/** The point at an angle, counter-clockwise from the right, on a circle of the given radius. */
function point(angle: number, radius = R): [number, number] {
  return [C + radius * Math.cos(angle), C - radius * Math.sin(angle)];
}

function arrow(color: string, dashed = false): SVGLineElement {
  return svg('line', {
    x1: C,
    y1: C,
    x2: C,
    y2: C,
    stroke: color,
    'stroke-width': 3.5,
    'stroke-linecap': 'round',
    'stroke-dasharray': dashed ? '5 5' : undefined,
    opacity: dashed ? 0.45 : 1,
  });
}

interface Figure {
  node: SVGSVGElement;
  q: SVGLineElement;
  k: SVGLineElement;
  qStart: SVGLineElement;
  kStart: SVGLineElement;
  arc: SVGPathElement;
  arcLabel: SVGTextElement;
}

function buildFigure(label: string): Figure {
  const q = arrow(COLOR.query);
  const k = arrow(COLOR.key);
  const qStart = arrow(COLOR.query, true);
  const kStart = arrow(COLOR.key, true);
  const arc = svg('path', { fill: 'none', stroke: COLOR.ink, 'stroke-width': 1.5, opacity: 0.8 });
  const arcLabel = svg('text', { fill: COLOR.ink, 'font-size': 13, 'text-anchor': 'middle' });
  const node = svg(
    'svg',
    { viewBox: `0 0 ${SIZE} ${SIZE}`, width: SIZE, height: SIZE, class: 'figure', role: 'img', 'aria-label': label },
    svg('circle', { cx: C, cy: C, r: R, fill: 'none', stroke: COLOR.grid, 'stroke-width': 1.5 }),
    svg('line', { x1: C - R - 10, y1: C, x2: C + R + 10, y2: C, stroke: COLOR.grid }),
    svg('line', { x1: C, y1: C - R - 10, x2: C, y2: C + R + 10, stroke: COLOR.grid }),
    qStart,
    kStart,
    arc,
    arcLabel,
    q,
    k,
    svg('circle', { cx: C, cy: C, r: 4, fill: COLOR.ink }),
  );
  return { node, q, k, qStart, kStart, arc, arcLabel };
}

/** Write the arrows and the arc for the displayed angles. */
function draw(fig: Figure, state: RotateState): number {
  const [qx, qy] = point(state.qAngle);
  const [kx, ky] = point(state.kAngle);
  fig.q.setAttribute('x2', String(qx));
  fig.q.setAttribute('y2', String(qy));
  fig.k.setAttribute('x2', String(kx));
  fig.k.setAttribute('y2', String(ky));

  const [gx, gy] = point(0);
  const [hx, hy] = point(state.gap);
  fig.qStart.setAttribute('x2', String(gx));
  fig.qStart.setAttribute('y2', String(gy));
  fig.kStart.setAttribute('x2', String(hx));
  fig.kStart.setAttribute('y2', String(hy));

  // The arc runs counter-clockwise from the query to the key, so SVG's sweep flag is 0.
  const full = 2 * Math.PI;
  const span = (((state.kAngle - state.qAngle) % full) + full) % full;
  const [ax, ay] = point(state.qAngle, ARC_RADIUS);
  const [bx, by] = point(state.qAngle + span, ARC_RADIUS);
  const large = span > Math.PI ? 1 : 0;
  fig.arc.setAttribute('d', span < 1e-3 ? '' : `M ${ax} ${ay} A ${ARC_RADIUS} ${ARC_RADIUS} 0 ${large} 0 ${bx} ${by}`);
  fig.arcLabel.setAttribute('x', String(C + (ARC_RADIUS + 14) * Math.cos(state.qAngle + span / 2)));
  fig.arcLabel.setAttribute('y', String(C - (ARC_RADIUS + 14) * Math.sin(state.qAngle + span / 2) + 4));
  fig.arcLabel.textContent = `${((span * 180) / Math.PI).toFixed(0)}°`;
  return span;
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
  const fig = buildFigure(tr.t('rotate.aria'));
  const angleText = h('span', { className: 'readout' }, '');
  const dotText = h('span', { className: 'readout big' }, '');
  const barFill = h('div', { className: 'bar-fill' });
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);

  const figurePanel = panel(
    tr.t('rotate.panel'),
    h(
      'div',
      { className: 'figure-row' },
      fig.node,
      h(
        'div',
        { className: 'stack' },
        p(tr.t('rotate.explain')),
        h('div', { className: 'stat' }, h('span', null, tr.t('rotate.angle'), ' '), angleText),
        h('div', { className: 'stat' }, h('span', null, tr.t('rotate.dot'), ' '), dotText),
        h('div', { className: 'bar-label' }, h('span', null, '−1'), h('div', { className: 'bar' }, barFill), h('span', null, '+1')),
      ),
    ),
    controls(
      slider({ label: tex('s'), min: 0, max: 20, step: 1, value: 2, format: (v) => String(v), onInput: (v) => send({ type: 'rotate/set', field: 's', value: v }) }),
      slider({ label: tex('t'), min: 0, max: 20, step: 1, value: 9, format: (v) => String(v), onInput: (v) => send({ type: 'rotate/set', field: 't', value: v }) }),
      slider({ label: tex('\\theta'), min: 0.05, max: 1.2, step: 0.01, value: 0.5, onInput: (v) => send({ type: 'rotate/set', field: 'theta', value: v }) }),
      slider({ label: tex('\\varphi'), min: 0, max: Math.PI, step: 0.01, value: 0.9, onInput: (v) => send({ type: 'rotate/set', field: 'gap', value: v }) }),
    ),
    controls(
      button(tex('s, t \\leftarrow s, t - 3'), () => send({ type: 'rotate/shift', by: -3 })),
      button(tex('s, t \\leftarrow s, t + 3'), () => send({ type: 'rotate/shift', by: 3 })),
      button(tr.t('rotate.reset'), () => send({ type: 'rotate/reset' }), 'ghost'),
    ),
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 1)),
    h('h2', null, tr.t('rotate.h2')),
    p(tr.t('rotate.intro1')),
    p(...tr.rich('rotate.intro2', tex('s\\theta'), tex('t\\theta'))),
    figurePanel,
    p(tr.t('rotate.surprise')),
    tex('\\tilde q_s^{\\top}\\tilde k_t \\;=\\; q^{\\top}R_{t-s}\\,k \\;=\\; \\cos\\bigl(\\varphi + (t-s)\\,\\theta\\bigr)', true),
    p(...tr.rich('rotate.after', tex('\\varphi'), tex('R_{t-s}'), tex('(t-s)\\theta'), tex('t-s'))),
    quiz(p(tr.t('rotate.quizQ')), p(tr.t('rotate.quizA')), tr.t('ui.quiz')),
    h('h3', null, tr.t('rotate.pairingH')),
    p(...tr.rich('rotate.pairing', tex('2m'), tex('2m+1'), tex('m'), tex('m + d_h/2'))),
    h('h3', null, tr.t('rotate.nextH')),
    p(tr.t('rotate.next')),
  );
  root.append(content);

  const unsubscribe = kernel.select(
    (s) => s.rotate,
    (state) => {
      const span = draw(fig, state);
      const target = targetAngles(state);
      const dot = Math.cos(target.k - target.q);
      angleText.textContent = `${((span * 180) / Math.PI).toFixed(1)}°`;
      dotText.textContent = dot.toFixed(3);
      barFill.style.width = `${((dot + 1) / 2) * 100}%`;
      barFill.style.background = dot >= 0 ? COLOR.positive : COLOR.negative;
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
