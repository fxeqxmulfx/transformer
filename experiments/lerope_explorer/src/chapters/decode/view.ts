// Chapter 4 view: generation one token at a time, with a cache of rotated keys.

import type { Kernel } from '../../kernel/kernel';
import type { Scoring } from '../../math/attention';
import { computeDecode, memoize } from '../../math/pipeline';
import { TOKENS } from '../encode/state';
import { translator, type Translator } from '../../i18n';
import { button, choice, COLOR, controls, h, p, panel, quiz, slider, tex } from '../../ui/dom';
import { columns } from '../../ui/plot';

const T = TOKENS.length;
const SHOWN = 4;

const computeMemo = memoize(computeDecode);

function chips(v: readonly number[], color: string): HTMLElement {
  return h(
    'span',
    { className: 'vec' },
    '[',
    v.slice(0, SHOWN).map((x, i) => h('span', { className: 'chip', style: { color } }, (Math.abs(x) < 0.005 ? 0 : x).toFixed(2), i < SHOWN - 1 ? ' ' : '')),
    v.length > SHOWN ? ' …' : '',
    ']',
  );
}

function cacheCard(j: number, key: number[], value: number[], isNew: boolean, tr: Translator): HTMLElement {
  return h(
    'div',
    { className: `cache-card${isNew ? ' new' : ''}` },
    h('div', { className: 'cache-head' }, h('span', null, TOKENS[j]), h('span', { className: 'note' }, tr.rich('decode.position', String(j)))),
    h('div', { className: 'cache-line' }, h('span', { className: 'note' }, 'k̃ '), chips(key, COLOR.key)),
    h('div', { className: 'cache-line' }, h('span', { className: 'note' }, 'v '), chips(value, COLOR.value)),
    h('div', { className: 'note' }, tr.t(isNew ? 'decode.written' : 'decode.stored')),
  );
}

export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const tr = translator(kernel.getState().locale);
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const tokenSlot = h('div', { className: 'tokens' });
  const cacheSlot = h('div', { className: 'cache' });
  const querySlot = h('div');
  const barSlot = h('div');
  const checkSlot = h('div');
  const costSlot = h('div');
  const modeSlot = h('div');
  const transportSlot = h('div');

  const cachePanel = panel(tr.t('decode.cachePanel'), cacheSlot, costSlot);
  const attentionPanel = panel(
    tr.t('decode.attentionPanel'),
    querySlot,
    barSlot,
    checkSlot,
    transportSlot,
    modeSlot,
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, tr.rich('chapter', 4)),
    h('h2', null, tr.t('decode.h2')),
    p(tr.t('decode.p1')),
    p(tr.t('decode.p2')),
    cachePanel,
    attentionPanel,
    p(...tr.rich('decode.p3', tex('t - j'))),
    quiz(
      p(tr.t('decode.quizQ')),
      p(...tr.rich('decode.quizA', tex('j'), tex('j\\hat\\theta'), tex('\\tilde q_t\\cdot\\tilde k_j'), tex('t-j'))),
      tr.t('ui.quiz'),
    ),
    h('h3', null, tr.t('decode.checkH')),
    p(tr.t('decode.checkP')),
    h('p', { className: 'note' }, tr.t('decode.source')),
  );
  root.append(content);

  const unsubscribe = kernel.watch(
    (s) => [s.params, s.decode] as const,
    ([params, decode]) => {
      const computed = computeMemo(T, params.dh, params.scales, params.seed, decode.scoring);
      const t = decode.step - 1;
      const step = computed.steps[t];
      const cacheKeys = computed.steps.slice(0, t + 1);

      tokenSlot.replaceChildren(
        ...TOKENS.map((word, j) =>
          h(
            'button',
            {
              className: `token${j === t ? ' active' : ''}`,
              on: { click: () => send({ type: 'decode/step', step: j + 1 }) },
            },
            h('span', null, word),
            h('span', { className: 'note' }, ` ${j}`),
          ),
        ),
      );
      cacheSlot.replaceChildren(
        ...cacheKeys.map((s, j) => cacheCard(j, s.rotated.k, computed.head.v[j], j === t, tr)),
      );
      costSlot.replaceChildren(
        h('p', { className: 'note' }, ...tr.rich('decode.cost', String(t + 1), String((T * (T + 1)) / 2))),
      );

      querySlot.replaceChildren(
        h(
          'div',
          { className: 'row' },
          h('span', { className: 'label' }, tex(`\\tilde q_{${t}}`)),
          chips(step.rotated.q, COLOR.query),
        ),
        h('p', { className: 'note' }, ...tr.rich('decode.queryNote', TOKENS[t], String(t), `${t}·θ̂`)),
      );
      barSlot.replaceChildren(
        columns({
          values: step.row.weights,
          labels: cacheKeys.map((_, j) => TOKENS[j]),
          width: 620,
          height: 190,
          min: 0,
          max: 1,
          colors: step.row.weights.map(() => COLOR.query),
          format: (x) => x.toFixed(2),
        }),
      );
      const diff = Math.max(...computed.full.out[t].map((x, c) => Math.abs(x - step.row.out[c])));
      const ok = diff < 1e-9;
      checkSlot.replaceChildren(
        h('p', { className: 'check' }, ok ? '✓ ' : '✗ ', ...tr.rich('decode.check', String(t), diff.toExponential(1))),
      );
      transportSlot.replaceChildren(
        controls(
          button(tr.t('decode.prev'), () => send({ type: 'decode/step', step: Math.max(1, decode.step - 1) }), 'ghost'),
          button(tr.t('decode.next'), () => send({ type: 'decode/step', step: Math.min(T, decode.step + 1) }), 'ghost'),
          button(tr.t(decode.playing ? 'decode.pause' : 'decode.play'), () => send({ type: 'decode/play' }), 'primary'),
          slider({
            label: 't',
            min: 1,
            max: T,
            step: 1,
            value: decode.step,
            format: (v) => String(v),
            onInput: (v) => send({ type: 'decode/step', step: v }),
          }),
        ),
      );
      modeSlot.replaceChildren(
        controls(
          choice(
            [
              { value: 'plain' as Scoring, label: tr.t('encode.modePlain') },
              { value: 'capri' as Scoring, label: tr.t('encode.modeCapri') },
            ],
            decode.scoring,
            (scoring: Scoring) => send({ type: 'decode/scoring', scoring }),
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
