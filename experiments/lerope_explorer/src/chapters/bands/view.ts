// Chapter 2 view: the bands of one head, their frequencies, and the learned log-scale of each.

import type { Kernel } from '../../kernel/kernel';
import type { ParamsState } from '../../kernel/params';
import { HEAD_DIMS, type HeadDim } from '../../kernel/params';
import { learnedFrequencies, ropeFrequencies } from '../../math/rope';
import { bandColor, button, choice, COLOR, controls, h, p, panel, quiz, slider, tex } from '../../ui/dom';
import { linePlot, type Series } from '../../ui/plot';
import type { BandsState } from './state';

const SAMPLES = 240;

function frequencies(params: ParamsState) {
  const base = ropeFrequencies(params.dh);
  return { base, learned: learnedFrequencies(base, params.scales) };
}

function plot(params: ParamsState, bands: BandsState): SVGSVGElement {
  const { learned } = frequencies(params);
  const xs = Array.from({ length: SAMPLES + 1 }, (_, i) => (i * bands.range) / SAMPLES);
  const curves = learned.map((omega) => xs.map((x) => Math.cos(omega * x)));
  const average = xs.map((_, i) => curves.reduce((acc, c) => acc + c[i], 0) / curves.length);
  const series: Series[] = curves.map((ys, m) => ({
    ys,
    color: bandColor(m),
    width: m === bands.selected ? 2.6 : 1.1,
    opacity: m === bands.selected ? 1 : 0.55,
  }));
  series.push({ ys: average, color: COLOR.ink, width: 2.2 });
  const quarter = bands.range / 4;
  return linePlot({
    xs,
    series,
    width: 680,
    height: 300,
    yMin: -1,
    yMax: 1,
    xLabel: 'offset Δ (tokens)',
    xTicks: [0, quarter, 2 * quarter, 3 * quarter, bands.range].map((x) => Math.round(x)),
    yTicks: [-1, 0, 1],
  });
}

function table(params: ParamsState, bands: BandsState): HTMLElement {
  const { base, learned } = frequencies(params);
  const rows = base.map((theta, m) => {
    const wavelength = (2 * Math.PI) / learned[m];
    return h(
      'tr',
      { className: m === bands.selected ? 'selected' : '' },
      h('td', null, String(m)),
      h('td', null, theta.toExponential(2)),
      h('td', null, params.scales[m].toFixed(2)),
      h('td', null, learned[m].toExponential(2)),
      h('td', null, wavelength < 1e4 ? wavelength.toFixed(1) : wavelength.toExponential(1)),
    );
  });
  return h(
    'div',
    { className: 'scroll' },
    h(
      'table',
      { className: 'grid' },
      h(
        'thead',
        null,
        h(
          'tr',
          null,
          h('th', null, 'band'),
          h('th', null, tex('\\theta_m')),
          h('th', null, tex('\\alpha_m')),
          h('th', null, tex('\\hat\\theta_m')),
          h('th', null, 'wavelength, tokens'),
        ),
      ),
      h('tbody', null, rows),
    ),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const dhSlot = h('div');
  const bandSlot = h('div', { className: 'choice' });
  const alphaSlot = h('div');
  const plotSlot = h('div', { className: 'plot' });
  const tableSlot = h('div');

  const figure = panel(
    'Each band turns at its own speed',
    plotSlot,
    h('p', { className: 'note' }, 'Thin lines: cos(θ̂ₘΔ) for each band. Bold line: their average, the score of two identical unit chunks at distance Δ.'),
    h('div', { className: 'controls' }, h('span', { className: 'control-label' }, 'head dimension '), dhSlot),
    h('div', { className: 'controls' }, h('span', { className: 'control-label' }, 'band '), bandSlot),
    alphaSlot,
    tableSlot,
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 2'),
    h('h2', null, 'Many bands, one learned scale each'),
    p('A head has many pairs of numbers, and each pair is a band with its own frequency. Take ', tex('d_h = 8'), '. The paper\'s grid gives four bands:'),
    tex('\\theta_0,\\ \\theta_1,\\ \\theta_2,\\ \\theta_3 \\;=\\; 1,\\ 0.1,\\ 0.01,\\ 0.001 \\quad\\text{for}\\quad \\theta_m = 10000^{-2m/d_h}', true),
    p('Band 0 completes a full turn every ', tex('2\\pi \\approx 6.3'), ' tokens. Band 3 needs about 6,300 tokens for one turn. Between them the bands cover a range of about 1,000-fold in wavelength. That spread is why one head can tell a neighbour from a paragraph away.'),
    p('LeRoPE keeps this grid and adds one learned number per band, ', tex('\\alpha_m'), '. The frequency becomes ', tex('\\hat\\theta_m = e^{\\alpha_m}\\,\\theta_m'), '. At initialization every ', tex('\\alpha_m = 0'), ', so the model starts exactly where RoPE starts. The exponential makes each step multiplicative: adding ', tex('\\ln 2'), ' to ', tex('\\alpha'), ' doubles a band\'s speed, whatever its current frequency.'),
    figure,
    p('Try it. Select a band and move its ', tex('\\alpha'), '. The bold average shows what a learned change does to the score curve as a whole. The first band controls fine offsets, and the last one controls long ones.'),
    quiz(
      p('Band 3 has ', tex('\\theta = 0.001'), '. You set its ', tex('\\alpha = \\ln 10'), '. What is its wavelength now?'),
      p(tex('\\hat\\theta = 10 \\cdot 0.001 = 0.01'), ', so the wavelength falls from about 6,283 to 628 tokens. The change is exactly a factor of ten, because the parametrization is logarithmic.'),
    ),
    h('h3', null, 'What the scales cost'),
    p('For ', tex('d_h = 64'), ' there are 32 bands, so LeRoPE adds 32 numbers to the whole model. The paper shares one set across all layers and heads, and finds that this performs best. A separate set per layer and head adds parameters but no benefit. Because the set is shared, the learned scales move the score curve of every head together.'),
    h('p', { className: 'note' }, 'Source: Karypis et al., LeRoPE, arXiv:2607.10134, §3.1, Eq. (1) and (5). Code: src/math/rope.ts.'),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.params, s.bands] as const,
    ([params, bands]) => {
      dhSlot.replaceChildren(
        choice(
          HEAD_DIMS.map((d) => ({ value: d, label: String(d) })),
          params.dh,
          (dh: HeadDim) => send({ type: 'params/dh', dh }),
        ),
      );
      bandSlot.replaceChildren(
        ...Array.from({ length: params.dh / 2 }, (_, m) =>
          button(String(m), () => send({ type: 'bands/select', band: m }), m === bands.selected ? 'active' : ''),
        ),
      );
      const band = bands.selected;
      alphaSlot.replaceChildren(
        controls(
          slider({
            label: tex(`\\alpha_{${band}}`),
            min: -2.5,
            max: 2.5,
            step: 0.01,
            value: params.scales[band],
            format: (v) => `${v.toFixed(2)}  (×${Math.exp(v).toFixed(2)})`,
            onInput: (value) => send({ type: 'params/scale', band, value }),
          }),
          button('Reset all α to 0', () => send({ type: 'params/reset' }), 'ghost'),
        ),
      );
      plotSlot.replaceChildren(plot(params, bands));
      tableSlot.replaceChildren(table(params, bands));
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
