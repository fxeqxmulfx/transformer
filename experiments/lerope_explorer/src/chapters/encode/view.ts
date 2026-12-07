// Chapter 3 view: one head over a six-token sentence, traced for one query at a time.

import type { Kernel } from '../../kernel/kernel';
import type { Scoring } from '../../math/attention';
import { bandContributions, computeToy, memoize, type ToyComputation } from '../../math/pipeline';
import { dot } from '../../math/rope';
import { translator, type Translator } from '../../i18n';
import { button, choice, COLOR, controls, h, p, panel, quiz, signedColor, tex, weightColor } from '../../ui/dom';
import { columns, heatMap } from '../../ui/plot';
import { STAGES, TOKENS } from './state';

const T = TOKENS.length;
const SHOWN = 4; // coordinates shown per vector; the rest are noted in the text.

const computeMemo = memoize(computeToy);

function fmt(x: number): string {
  return Math.abs(x) < 0.005 ? '0.00' : x.toFixed(2);
}

function vectorChips(v: readonly number[], color: string): HTMLElement {
  return h(
    'span',
    { className: 'vec' },
    '[',
    v.slice(0, SHOWN).map((x, idx) => h('span', { className: 'chip', style: { color } }, fmt(x), idx < Math.min(SHOWN, v.length) - 1 ? ' ' : '')),
    v.length > SHOWN ? ' …' : '',
    ']',
  );
}

function stageContent(stage: number, toy: ToyComputation, query: number, scoring: Scoring, tr: Translator): HTMLElement {
  const { head, freqs, result, opts } = toy;
  const visible = Array.from({ length: query + 1 }, (_, j) => j);
  const dh = head.q[0].length;
  const rq = head.q[query];

  if (stage === 0) {
    return h(
      'div',
      { className: 'stage' },
      p(...tr.rich('encode.s0', tex('q'), tex('k'), tex('v'), String(SHOWN), String(dh))),
      h('div', { className: 'row' }, h('span', { className: 'label' }, tex(`q_{${query}}`)), vectorChips(rq, COLOR.query)),
      h(
        'table',
        { className: 'grid' },
        h('thead', null, h('tr', null, h('th', null, tr.t('encode.token')), h('th', null, tr.t('encode.position')), h('th', null, tex('k_j')), h('th', null, tex('v_j')))),
        h(
          'tbody',
          null,
          visible.map((j) =>
            h(
              'tr',
              null,
              h('td', null, TOKENS[j]),
              h('td', null, String(j)),
              h('td', null, vectorChips(head.k[j], COLOR.key)),
              h('td', null, vectorChips(head.v[j], COLOR.value)),
            ),
          ),
        ),
      ),
    );
  }

  if (stage === 1) {
    if (scoring === 'plain') {
      return h('div', { className: 'stage' }, p(tr.t('encode.s1plain')));
    }
    const rows = visible.map((j) => {
      const q2 = dot(head.q[j], head.q[j]);
      const k2 = dot(head.k[j], head.k[j]);
      const scale = 1 / Math.sqrt((q2 + k2) / (2 * dh) + opts.qkEps);
      return h('tr', null, h('td', null, TOKENS[j]), h('td', null, q2.toFixed(2)), h('td', null, k2.toFixed(2)), h('td', null, scale.toFixed(3)));
    });
    return h(
      'div',
      { className: 'stage' },
      p(...tr.rich('encode.s1capri', tex('\\bigl((\\lVert q\\rVert^2 + \\lVert k\\rVert^2)/2d_h + \\varepsilon\\bigr)^{-1/2}'))),
      h(
        'table',
        { className: 'grid' },
        h('thead', null, h('tr', null, h('th', null, tr.t('encode.token')), h('th', null, '|q|²'), h('th', null, '|k|²'), h('th', null, tr.t('encode.sharedScale')))),
        h('tbody', null, rows),
      ),
    );
  }

  if (stage === 2) {
    const angleRows = freqs.map((omega, m) =>
      h('tr', null, h('td', null, String(m)), h('td', null, omega.toExponential(2)), h('td', null, (query * omega).toFixed(3))),
    );
    return h(
      'div',
      { className: 'stage' },
      p(...tr.rich('encode.s2', tex('m'), tex('i\\,\\hat\\theta_m'), tex('i'))),
      h(
        'table',
        { className: 'grid' },
        h('thead', null, h('tr', null, h('th', null, tr.t('encode.band')), h('th', null, tex('\\hat\\theta_m')), h('th', null, tr.rich('encode.angleAt', String(query))))),
        h('tbody', null, angleRows),
      ),
      h('div', { className: 'row' }, h('span', { className: 'label' }, tex(`\\tilde q_{${query}}`)), vectorChips(result.rotated[query].q, COLOR.query)),
    );
  }

  if (stage === 3) {
    const contributions = visible.map((j) => bandContributions(result, query, j));
    const peak = Math.max(1e-9, ...contributions.flat().map((x) => Math.abs(x)));
    return h(
      'div',
      { className: 'stage' },
      p(...tr.rich('encode.s3', tex('\\tilde q_i\\cdot\\tilde k_j'))),
      columns({
        values: result.raw[query].slice(0, query + 1),
        labels: visible.map((j) => TOKENS[j]),
        width: 620,
        height: 200,
        min: -Math.max(1, ...result.raw[query].slice(0, query + 1).map((x) => Math.abs(x))),
        max: Math.max(1, ...result.raw[query].slice(0, query + 1).map((x) => Math.abs(x))),
        colors: visible.map((j) => (result.raw[query][j] >= 0 ? COLOR.positive : COLOR.negative)),
      }),
      heatMap({
        rows: head.q[0].length / 2,
        cols: visible.length,
        cell: 34,
        value: (m, j) => contributions[j][m] / peak,
        color: signedColor,
        rowLabels: freqs.map((_, m) => `m=${m}`),
        colLabels: visible.map((j) => TOKENS[j]),
        title: tr.t('encode.perBand'),
        showValues: true,
        format: (v) => (v * peak).toFixed(2),
      }),
    );
  }

  if (stage === 4) {
    const raw = result.raw[query].slice(0, query + 1);
    const rms = Math.sqrt(raw.reduce((a, r) => a + r * r, 0) / (query + 1) + opts.scoreEps);
    const ssmax = Math.log(query + Math.E);
    const formula =
      scoring === 'plain'
        ? tex('s_{ij} = \\frac{\\tilde q_i\\cdot\\tilde k_j}{\\sqrt{d_h}}', true)
        : tex('s_{ij} = \\frac{\\tilde q_i\\cdot\\tilde k_j}{\\mathrm{RMS}_{\\le i}}\\; g\\,\\ln(i+e)', true);
    const detail =
      scoring === 'plain'
        ? p(...tr.rich('encode.s4plain', tex('\\sqrt{d_h} = ' + Math.sqrt(dh).toFixed(3))))
        : p(...tr.rich('encode.s4capri', tex(rms.toFixed(3)), tex(`g = ${opts.gain}`), tex(`\\ln(${query} + e) = ${ssmax.toFixed(3)}`), tex('i')));
    const scores = result.scores[query].slice(0, query + 1);
    const bound = Math.max(1, ...scores.map((x) => Math.abs(x)));
    return h(
      'div',
      { className: 'stage' },
      p(tr.t('encode.s4')),
      formula,
      detail,
      columns({
        values: scores,
        labels: visible.map((j) => TOKENS[j]),
        width: 620,
        height: 200,
        min: -bound,
        max: bound,
        colors: scores.map((s) => (s >= 0 ? COLOR.positive : COLOR.negative)),
      }),
    );
  }

  if (stage === 5) {
    const weights = result.weights[query].slice(0, query + 1);
    return h(
      'div',
      { className: 'stage' },
      p(tr.t('encode.s5')),
      columns({
        values: weights,
        labels: visible.map((j) => TOKENS[j]),
        width: 620,
        height: 200,
        min: 0,
        max: 1,
        colors: weights.map(() => COLOR.query),
        format: (x) => x.toFixed(2),
      }),
    );
  }

  // Stage 6: the output is the weighted sum of values.
  const weights = result.weights[query];
  const out = result.out[query];
  return h(
    'div',
    { className: 'stage' },
    p(...tr.rich('encode.s6', tex('o_i = \\sum_j w_{ij}\\, v_j'), String(SHOWN), tex(`o_{${query}}`))),
    h(
      'table',
      { className: 'grid' },
      h('thead', null, h('tr', null, h('th', null, tr.t('encode.token')), h('th', null, tex('w_{ij}')), h('th', null, tex('w_{ij}\\,v_j')))),
      h(
        'tbody',
        null,
        visible.map((j) =>
          h('tr', null, h('td', null, TOKENS[j]), h('td', null, weights[j].toFixed(3)), h('td', null, vectorChips(head.v[j].map((x) => x * weights[j]), COLOR.value))),
        ),
      ),
    ),
    h('div', { className: 'row' }, h('span', { className: 'label' }, tex(`o_{${query}}`)), vectorChips(out, COLOR.value)),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const tokenSlot = h('div', { className: 'tokens' });
  const stageSlot = h('div');
  const stageTabs = h('div', { className: 'choice' });
  const heatSlot = h('div');
  const modeSlot = h('div');
  const stageNames = [
    tr.t('stage.content'),
    tr.t('stage.normalize'),
    tr.t('stage.rotate'),
    tr.t('stage.dot'),
    tr.t('stage.scale'),
    tr.t('stage.softmax'),
    tr.t('stage.output'),
  ];

  const pipeline = panel(
    tr.t('encode.pipeline'),
    tokenSlot,
    stageTabs,
    stageSlot,
    controls(
      button(tr.t('encode.play'), () => send({ type: 'encode/play' }), 'primary'),
      button(tr.t('encode.next'), () => send({ type: 'encode/stage', stage: (kernel.getState().encode.stage + 1) % STAGES.length }), 'ghost'),
    ),
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 3)),
    h('h2', null, tr.t('encode.h2')),
    p(...tr.rich('encode.intro1', h('em', null, tr.t('encode.sentence')))),
    p(tr.t('encode.intro2')),
    pipeline,
    panel(
      tr.t('encode.weightsPanel'),
      p(tr.t('encode.weightsNote')),
      heatSlot,
      modeSlot,
    ),
    quiz(p(tr.t('encode.quizQ')), p(...tr.rich('encode.quizA', tex('i - j'), tex('\\ln(i+e)'))), tr.t('ui.quiz')),
    h('h3', null, tr.t('encode.toyH')),
    p(tr.t('encode.toy')),
    h('p', { className: 'note' }, tr.t('encode.source')),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.params, s.encode] as const,
    ([params, encode]) => {
      const toy = computeMemo(T, params.dh, params.scales, params.seed, encode.identical, encode.scoring);
      tokenSlot.replaceChildren(
        ...TOKENS.map((word, j) =>
          h(
            'button',
            { className: `token${j === encode.query ? ' active' : ''}`, on: { click: () => send({ type: 'encode/query', query: j }) } },
            h('span', null, word),
            h('span', { className: 'note' }, ` ${j}`),
          ),
        ),
      );
      stageTabs.replaceChildren(
        choice(
          STAGES.map((_, i) => ({ value: i, label: `${i + 1}. ${stageNames[i]}` })),
          encode.stage,
          (stage: number) => send({ type: 'encode/stage', stage }),
        ),
      );
      stageSlot.replaceChildren(stageContent(encode.stage, toy, encode.query, encode.scoring, tr));
      heatSlot.replaceChildren(
        heatMap({
          rows: T,
          cols: T,
          cell: 46,
          value: (r, c) => (c <= r ? toy.result.weights[r][c] : null),
          color: weightColor,
          highlightRow: encode.query,
          rowLabels: TOKENS.map((w, j) => `${j} ${w}`),
          colLabels: TOKENS.map((w) => w),
          onCell: (r) => send({ type: 'encode/query', query: r }),
          title: tr.t('encode.attention'),
          showValues: true,
          format: (v) => v.toFixed(2),
          textColor: (v) => (v > 0.5 ? '#0c1015' : COLOR.ink),
        }),
      );
      modeSlot.replaceChildren(
        controls(
          choice(
            [
              { value: 'plain' as Scoring, label: tr.t('encode.modePlain') },
              { value: 'capri' as Scoring, label: tr.t('encode.modeCapri') },
            ],
            encode.scoring,
            (scoring: Scoring) => send({ type: 'encode/scoring', scoring }),
          ),
          choice(
            [
              { value: false, label: tr.t('encode.modeDifferent') },
              { value: true, label: tr.t('encode.modeIdentical') },
            ],
            encode.identical,
            (identical: boolean) => send({ type: 'encode/identical', identical }),
          ),
        ),
      );
    },
  );
  return () => {
    unsubscribe();
    content.remove();
  };
}
