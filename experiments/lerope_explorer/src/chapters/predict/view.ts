// Chapter 5 view: the readout. A hidden row against a table of candidates, then a softmax.

import type { Kernel } from '../../kernel/kernel';
import { CANDIDATES, hiddenRow, readout, TABLE } from '../../math/candidates';
import { rmsNormRow, sampleIndex } from '../../math/readout';
import { translator } from '../../i18n';
import { button, choice, COLOR, controls, h, p, panel, quiz, slider, svg, tex } from '../../ui/dom';
import { columns } from '../../ui/plot';
import type { PredictState } from './state';

const SIZE = 320;
const C = SIZE / 2;
const SCALE = 44; // pixels per unit length; the longest stored row (length 3) reaches 132 px
const UNIT_RADIUS = SCALE * Math.SQRT2; // an RMS-normalized 2-vector has length √2

function norm2(v: readonly number[]): number {
  return Math.sqrt(v[0] * v[0] + v[1] * v[1]);
}

function pointAt(angleDeg: number, length: number): [number, number] {
  const a = (angleDeg * Math.PI) / 180;
  return [C + length * Math.cos(a), C - length * Math.sin(a)];
}

function angleOf(v: readonly number[]): number {
  return (Math.atan2(v[1], v[0]) * 180) / Math.PI;
}

function arrowTo(color: string, x: number, y: number, width: number, opacity = 1, dashed = false): SVGLineElement {
  return svg('line', {
    x1: C,
    y1: C,
    x2: x,
    y2: y,
    stroke: color,
    'stroke-width': width,
    opacity,
    'stroke-linecap': 'round',
    'stroke-dasharray': dashed ? '4 4' : undefined,
  });
}

function figure(state: PredictState, label: string): SVGSVGElement {
  const [hx, hy] = pointAt(state.angle, state.magnitude * SCALE);
  const nodes: SVGElement[] = [svg('circle', { cx: C, cy: C, r: UNIT_RADIUS, fill: 'none', stroke: COLOR.grid, 'stroke-width': 1.5 })];
  TABLE.forEach((raw, i) => {
    const [rx, ry] = pointAt(angleOf(raw), norm2(raw) * SCALE);
    nodes.push(arrowTo(COLOR.muted, rx, ry, 1.2, 0.5, true));
    nodes.push(svg('text', { x: rx + 6, y: ry - 4, fill: COLOR.muted, 'font-size': 12 }, CANDIDATES[i]));
  });
  TABLE.map((row) => rmsNormRow(row)).forEach((row) => {
    const [nx, ny] = pointAt(angleOf(row), norm2(row) * SCALE);
    nodes.push(arrowTo(COLOR.key, nx, ny, 2.2));
    nodes.push(svg('circle', { cx: nx, cy: ny, r: 3, fill: COLOR.key }));
  });
  nodes.push(arrowTo(COLOR.query, hx, hy, 3.5));
  nodes.push(svg('circle', { cx: hx, cy: hy, r: 4, fill: COLOR.query }));
  return svg(
    'svg',
    { viewBox: `0 0 ${SIZE} ${SIZE}`, width: SIZE, height: SIZE, class: 'figure', role: 'img', 'aria-label': label },
    ...nodes,
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const figureSlot = h('div');
  const logitSlot = h('div');
  const probSlot = h('div');
  const drawSlot = h('div');
  const controlSlot = h('div');

  const picture = panel(
    tr.t('predict.panel'),
    h(
      'div',
      { className: 'figure-row' },
      figureSlot,
      h('div', { className: 'stack' }, p(tr.t('predict.figNote'))),
    ),
    controlSlot,
  );
  const scores = panel(tr.t('predict.logits'), logitSlot, probSlot, drawSlot);

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 5)),
    h('h2', null, tr.t('predict.h2')),
    p(...tr.rich('predict.p1', tex('h'))),
    p(...tr.rich('predict.p2', tex('\\mathrm{logit}_v = h \\cdot \\mathrm{RMSNorm}(E_v)'))),
    picture,
    scores,
    quiz(p(tr.t('predict.quizQ')), p(tr.t('predict.quizA')), tr.t('ui.quiz')),
    h('h3', null, tr.t('predict.softmaxH')),
    p(...tr.rich('predict.softmax', tex('T'), tex('T'), tex('T'))),
    h('p', { className: 'note' }, tr.t('predict.source')),
  );
  root.append(content);

  const unsubscribe = kernel.select(
    (s) => s.predict,
    (state) => {
      figureSlot.replaceChildren(figure(state, tr.t('predict.aria')));
      const { logits: raw, probs } = readout(hiddenRow(state.angle, state.magnitude), TABLE, state.normalize, state.temperature);
      const bound = Math.max(1e-6, ...raw.map((x) => Math.abs(x)));

      controlSlot.replaceChildren(
        controls(
          slider({ label: tex('\\phi'), min: 0, max: 359, step: 1, value: state.angle, format: (v) => `${v}°`, onInput: (angle) => send({ type: 'predict/angle', angle }) }),
          slider({ label: tex('|h|'), min: 0.2, max: 3, step: 0.05, value: state.magnitude, format: (v) => v.toFixed(2), onInput: (magnitude) => send({ type: 'predict/magnitude', magnitude }) }),
          slider({ label: tex('T'), min: 0.05, max: 3, step: 0.05, value: state.temperature, format: (v) => v.toFixed(2), onInput: (temperature) => send({ type: 'predict/temperature', temperature }) }),
        ),
        controls(
          choice(
            [
              { value: true, label: tr.t('predict.normalized') },
              { value: false, label: tr.t('predict.raw') },
            ],
            state.normalize,
            (normalize: boolean) => send({ type: 'predict/normalize', normalize }),
          ),
        ),
      );
      logitSlot.replaceChildren(
        columns({
          values: raw,
          labels: [...CANDIDATES],
          width: 620,
          height: 170,
          min: -bound,
          max: bound,
          colors: raw.map((x) => (x >= 0 ? COLOR.positive : COLOR.negative)),
          format: (x) => x.toFixed(2),
        }),
      );
      probSlot.replaceChildren(
        columns({
          values: probs,
          labels: [...CANDIDATES],
          width: 620,
          height: 170,
          min: 0,
          max: 1,
          colors: probs.map(() => COLOR.query),
          format: (x) => x.toFixed(2),
        }),
      );
      const chosen = sampleIndex(probs, state.u);
      drawSlot.replaceChildren(
        controls(
          button(tr.t('predict.draw'), () => send({ type: 'predict/draw', u: Math.random() }), 'primary'),
          h('span', { className: 'readout' }, ...tr.rich('predict.lastDraw', CANDIDATES[chosen], String(state.draws))),
        ),
      );
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
