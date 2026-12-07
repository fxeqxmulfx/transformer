// Chapter 2 view: the bands of one head, their frequencies, and the learned log-scale of each.

import type { Kernel } from '../../kernel/kernel';
import type { ParamsState } from '../../kernel/params';
import { HEAD_DIMS, type HeadDim } from '../../kernel/params';
import { translator, type Translator } from '../../i18n';
import { learnedFrequencies, ropeFrequencies } from '../../math/rope';
import { bandColor, button, choice, COLOR, controls, h, p, panel, quiz, slider, tex } from '../../ui/dom';
import { linePlot, type Series } from '../../ui/plot';
import type { BandsState } from './state';

const SAMPLES = 240;

function frequencies(params: ParamsState) {
  const base = ropeFrequencies(params.dh);
  return { base, learned: learnedFrequencies(base, params.scales) };
}

function plot(params: ParamsState, bands: BandsState, tr: Translator): SVGSVGElement {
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
    xLabel: tr.t('bands.xLabel'),
    xTicks: [0, quarter, 2 * quarter, 3 * quarter, bands.range].map((x) => Math.round(x)),
    yTicks: [-1, 0, 1],
  });
}

function table(params: ParamsState, bands: BandsState, tr: Translator): HTMLElement {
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
          h('th', null, tr.t('bands.band')),
          h('th', null, tex('\\theta_m')),
          h('th', null, tex('\\alpha_m')),
          h('th', null, tex('\\hat\\theta_m')),
          h('th', null, tr.t('bands.wavelength')),
        ),
      ),
      h('tbody', null, rows),
    ),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const dhSlot = h('div');
  const bandSlot = h('div', { className: 'choice' });
  const alphaSlot = h('div');
  const plotSlot = h('div', { className: 'plot' });
  const tableSlot = h('div');

  const figure = panel(
    tr.t('bands.figure'),
    plotSlot,
    h('p', { className: 'note' }, tr.t('bands.note')),
    h('div', { className: 'controls' }, h('span', { className: 'control-label' }, tr.t('bands.dh'), ' '), dhSlot),
    h('div', { className: 'controls' }, h('span', { className: 'control-label' }, tr.t('bands.band'), ' '), bandSlot),
    alphaSlot,
    tableSlot,
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 2)),
    h('h2', null, tr.t('bands.h2')),
    p(...tr.rich('bands.intro1', tex('d_h = 8'))),
    tex('\\theta_0,\\ \\theta_1,\\ \\theta_2,\\ \\theta_3 \\;=\\; 1,\\ 0.1,\\ 0.01,\\ 0.001 \\quad\\text{for}\\quad \\theta_m = 10000^{-2m/d_h}', true),
    p(...tr.rich('bands.intro2', tex('2\\pi \\approx 6.3'))),
    p(...tr.rich('bands.intro3', tex('\\alpha_m'), tex('\\hat\\theta_m = e^{\\alpha_m}\\,\\theta_m'), tex('\\alpha_m = 0'), tex('\\ln 2'), tex('\\alpha'))),
    figure,
    p(...tr.rich('bands.try', tex('\\alpha'))),
    quiz(
      p(...tr.rich('bands.quizQ', tex('\\theta = 0.001'), tex('\\alpha = \\ln 10'))),
      p(...tr.rich('bands.quizA', tex('\\hat\\theta = 10 \\cdot 0.001 = 0.01'))),
      tr.t('ui.quiz'),
    ),
    h('h3', null, tr.t('bands.costH')),
    p(...tr.rich('bands.cost', tex('d_h = 64'))),
    h('p', { className: 'note' }, tr.t('bands.source')),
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
          button(tr.t('bands.resetAlpha'), () => send({ type: 'params/reset' }), 'ghost'),
        ),
      );
      plotSlot.replaceChildren(plot(params, bands, tr));
      tableSlot.replaceChildren(table(params, bands, tr));
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
