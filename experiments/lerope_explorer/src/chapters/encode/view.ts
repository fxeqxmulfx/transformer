// Chapter 3 view: one head over a six-token sentence, traced for one query at a time.

import type { Kernel } from '../../kernel/kernel';
import type { Scoring } from '../../math/attention';
import { bandContributions, computeToy, memoize, type ToyComputation } from '../../math/pipeline';
import { dot } from '../../math/rope';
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

function stageContent(stage: number, toy: ToyComputation, query: number, scoring: Scoring): HTMLElement {
  const { head, freqs, result, opts } = toy;
  const visible = Array.from({ length: query + 1 }, (_, j) => j);
  const dh = head.q[0].length;
  const rq = head.q[query];

  if (stage === 0) {
    return h(
      'div',
      { className: 'stage' },
      p('Each token starts as a row of numbers. The head makes three vectors from it with three matrices: a query ', tex('q'), ' that asks, a key ', tex('k'), ' that announces, and a value ', tex('v'), ' that carries the content. Only the first ', String(SHOWN), ' of the ', String(dh), ' coordinates are printed.'),
      h('div', { className: 'row' }, h('span', { className: 'label' }, tex(`q_{${query}}`)), vectorChips(rq, COLOR.query)),
      h(
        'table',
        { className: 'grid' },
        h('thead', null, h('tr', null, h('th', null, 'token'), h('th', null, 'position'), h('th', null, tex('k_j')), h('th', null, tex('v_j')))),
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
      return h('div', { className: 'stage' }, p('The plain head has no normalization step. Its scores come straight from the rotated dot products in the next stages. Switch to Capri-Centi scoring to see the joint RMS scale of q and k.'));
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
      p('Capri-Centi scales q and k of the same row by one shared number, ', tex('\\bigl((\\lVert q\\rVert^2 + \\lVert k\\rVert^2)/2d_h + \\varepsilon\\bigr)^{-1/2}'), '. Then it rotates them. This keeps the score scale stable as the norms drift during training.'),
      h('table', { className: 'grid' }, h('thead', null, h('tr', null, h('th', null, 'token'), h('th', null, '|q|²'), h('th', null, '|k|²'), h('th', null, 'shared scale'))), h('tbody', null, rows)),
    );
  }

  if (stage === 2) {
    const angleRows = freqs.map((omega, m) =>
      h('tr', null, h('td', null, String(m)), h('td', null, omega.toExponential(2)), h('td', null, (query * omega).toFixed(3))),
    );
    return h(
      'div',
      { className: 'stage' },
      p('Band ', tex('m'), ' turns the pair of coordinates by ', tex('i\\,\\hat\\theta_m'), ', where ', tex('i'), ' is the query position. The keys turn by their own positions, and the dot product then sees only the difference.'),
      h('table', { className: 'grid' }, h('thead', null, h('tr', null, h('th', null, 'band'), h('th', null, tex('\\hat\\theta_m')), h('th', null, `angle at ${query}`))), h('tbody', null, angleRows)),
      h('div', { className: 'row' }, h('span', { className: 'label' }, tex(`\\tilde q_{${query}}`)), vectorChips(result.rotated[query].q, COLOR.query)),
    );
  }

  if (stage === 3) {
    const contributions = visible.map((j) => bandContributions(result, query, j));
    const peak = Math.max(1e-9, ...contributions.flat().map((x) => Math.abs(x)));
    return h(
      'div',
      { className: 'stage' },
      p('Each visible key gets a raw score, ', tex('\\tilde q_i\\cdot\\tilde k_j'), '. Below, the same score split by band. Every band contributes a signed wave, and the column sums are the raw scores.'),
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
        title: 'per-band contributions',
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
        ? p('Here ', tex('\\sqrt{d_h} = ' + Math.sqrt(dh).toFixed(3)), '.')
        : p('Here the RMS over the visible raw scores is ', tex(rms.toFixed(3)), ', the gain ', tex(`g = ${opts.gain}`), ', and the SSMax factor ', tex(`\\ln(${query} + e) = ${ssmax.toFixed(3)}`), '. The last factor depends on the absolute index ', tex('i'), ', which is the one place a row\'s index enters a score beyond the rotation.');
    const scores = result.scores[query].slice(0, query + 1);
    const bound = Math.max(1, ...scores.map((x) => Math.abs(x)));
    return h(
      'div',
      { className: 'stage' },
      p('The raw products are scaled before the softmax. The scale is what separates the two heads.'),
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
      p('A softmax turns the scores into weights that sum to one over the visible tokens. Future tokens are not in the row at all, so they get no weight.'),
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
    p(tex('o_i = \\sum_j w_{ij}\\, v_j'), ': each value is scaled by its weight and the results are added. The first ', String(SHOWN), ' coordinates of ', tex(`o_{${query}}`), ' are shown.'),
    h(
      'table',
      { className: 'grid' },
      h('thead', null, h('tr', null, h('th', null, 'token'), h('th', null, tex('w_{ij}')), h('th', null, tex('w_{ij}\\,v_j')))),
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
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const tokenSlot = h('div', { className: 'tokens' });
  const stageSlot = h('div');
  const stageTabs = h('div', { className: 'choice' });
  const heatSlot = h('div');
  const modeSlot = h('div');

  const pipeline = panel(
    'One query, seven stages',
    tokenSlot,
    stageTabs,
    stageSlot,
    controls(
      button('Play', () => send({ type: 'encode/play' }), 'primary'),
      button('Next stage', () => send({ type: 'encode/stage', stage: (kernel.getState().encode.stage + 1) % STAGES.length }), 'ghost'),
    ),
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 3'),
    h('h2', null, 'Encoding: one head over a sequence'),
    p('Take the sentence ', h('em', null, 'the cat sat on the mat'), '. Each token needs a mix of the tokens before it. Which ones, and how much of each? Pick a token above and watch one head decide.'),
    p('The head has to answer that for every row at once. Rows are processed in parallel, so the causal mask is what keeps the future out. The stages below are the same for every row, and the query you pick is the only thing that changes.'),
    pipeline,
    panel(
      'Weights for every query',
      p('Each row is one query. The outlined row is the one traced above. Click any cell to trace that query. Hidden cells are the future.'),
      heatSlot,
      modeSlot,
    ),
    quiz(
      p('With identical content for every token, which entries of the score matrix can differ?'),
      p('In the plain head only the offset ', tex('i - j'), ' matters, so the score matrix is constant along each diagonal. Only the softmax normalization changes from row to row. Capri-Centi scoring breaks this: its gain ', tex('\\ln(i+e)'), ' and its RMS depend on the row index, so its diagonals are not constant. Turn on identical content and compare the two heads.'),
    ),
    h('h3', null, 'What the toy does and does not show'),
    p('The vectors here are random, seeded so that every reload is the same. The head is not trained. The point is the mechanics, and every number is computed by the same functions the tests check against the code.'),
    h('p', { className: 'note' }, 'Sources: model.cpp, rotated_qkv and attention_reference; src/math/attention.ts.'),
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
          STAGES.map((name, i) => ({ value: i, label: `${i + 1}. ${name}` })),
          encode.stage,
          (stage: number) => send({ type: 'encode/stage', stage }),
        ),
      );
      stageSlot.replaceChildren(stageContent(encode.stage, toy, encode.query, encode.scoring));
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
          title: 'attention weights',
          showValues: true,
          format: (v) => v.toFixed(2),
          textColor: (v) => (v > 0.5 ? '#0c1015' : COLOR.ink),
        }),
      );
      modeSlot.replaceChildren(
        controls(
          choice(
            [
              { value: 'plain' as Scoring, label: 'Plain head' },
              { value: 'capri' as Scoring, label: 'Capri-Centi scoring' },
            ],
            encode.scoring,
            (scoring: Scoring) => send({ type: 'encode/scoring', scoring }),
          ),
          choice(
            [
              { value: false, label: 'Different content per token' },
              { value: true, label: 'Identical content' },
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
