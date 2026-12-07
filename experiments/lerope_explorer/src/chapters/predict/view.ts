// Chapter 5 view: the readout. A hidden row against a table of candidates, then a softmax.

import type { Kernel } from '../../kernel/kernel';
import { CANDIDATES, hiddenRow, readout, TABLE } from '../../math/candidates';
import { rmsNormRow, sampleIndex } from '../../math/readout';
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

function figure(state: PredictState): SVGSVGElement {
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
    { viewBox: `0 0 ${SIZE} ${SIZE}`, width: SIZE, height: SIZE, class: 'figure', role: 'img', 'aria-label': 'Hidden row against table rows' },
    ...nodes,
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const figureSlot = h('div');
  const logitSlot = h('div');
  const probSlot = h('div');
  const drawSlot = h('div');
  const controlSlot = h('div');

  const picture = panel(
    'A hidden row against five table rows',
    h(
      'div',
      { className: 'figure-row' },
      figureSlot,
      h(
        'div',
        { className: 'stack' },
        p('Grey dashed arrows are the table rows as stored, each with its own length. Cyan arrows are the same rows after RMSNorm: they all end on the grey circle. The amber arrow is the hidden row h, whose length you set.'),
      ),
    ),
    controlSlot,
  );
  const scores = panel('Logits, then probabilities', logitSlot, probSlot, drawSlot);

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 5'),
    h('h2', null, 'Prediction: a dot product with the table'),
    p('After the last token is processed, the model holds one hidden row ', tex('h'), '. It has to pick the next token from a vocabulary. The table has one row per candidate. The rule is simple: score each candidate by a dot product, then turn the scores into probabilities.'),
    p(
      'The digit classifier of Capri-Centi adds one step: each table row is RMS-normalized before the dot product, ',
      tex('\\mathrm{logit}_v = h \\cdot \\mathrm{RMSNorm}(E_v)'),
      '. Its raw final row scores the ten normalized digit rows. This page uses the same rule, and a switch lets you turn it off. Each pixel intensity is another choice, from a table of 256 rows.',
    ),
    picture,
    scores,
    quiz(
      p('Double the stored length of the "mat" row. Does its probability change?'),
      p(
        'With normalized rows, no. RMSNorm gives every row the same length, so only its direction counts. With raw rows, yes. The dot product with h is linear in the length, so at the default settings its logit goes from about −0.83 to −1.67, and the probability of "mat" falls from about 0.02 to under 0.01. Switch the panel between the two to see it.',
      ),
    ),
    h('h3', null, 'What the softmax does'),
    p('The probabilities are a softmax of the logits, divided by a temperature ', tex('T'), '. Small ', tex('T'), ' makes the largest logit take almost all of the mass. Large ', tex('T'), ' flattens the distribution. Drawing a token means picking one candidate with those probabilities.'),
    h('p', { className: 'note' }, 'Sources: README.md, "Historical isolated encoder" (mask 675: the raw final row scores RMS-normalized rows); src/math/candidates.ts.'),
  );
  root.append(content);

  const unsubscribe = kernel.select(
    (s) => s.predict,
    (state) => {
      figureSlot.replaceChildren(figure(state));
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
              { value: true, label: 'RMS-normalized rows' },
              { value: false, label: 'Raw rows' },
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
          button('Draw a token', () => send({ type: 'predict/draw', u: Math.random() }), 'primary'),
          h('span', { className: 'readout' }, `last draw: "${CANDIDATES[chosen]}" (${state.draws} draws so far)`),
        ),
      );
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
