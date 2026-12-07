// Chapter 4 view: generation one token at a time, with a cache of rotated keys.

import type { Kernel } from '../../kernel/kernel';
import type { Scoring } from '../../math/attention';
import { computeDecode, memoize } from '../../math/pipeline';
import { TOKENS } from '../encode/state';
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

function cacheCard(j: number, key: number[], value: number[], isNew: boolean): HTMLElement {
  return h(
    'div',
    { className: `cache-card${isNew ? ' new' : ''}` },
    h('div', { className: 'cache-head' }, h('span', null, TOKENS[j]), h('span', { className: 'note' }, `position ${j}`)),
    h('div', { className: 'cache-line' }, h('span', { className: 'note' }, 'k̃ '), chips(key, COLOR.key)),
    h('div', { className: 'cache-line' }, h('span', { className: 'note' }, 'v '), chips(value, COLOR.value)),
    isNew ? h('div', { className: 'note' }, 'written now') : h('div', { className: 'note' }, 'stored, not rotated again'),
  );
}


export function mount(root: HTMLElement, kernel: Kernel): () => void {
  const send = (msg: Parameters<Kernel['send']>[0]) => kernel.send(msg);
  const tokenSlot = h('div', { className: 'tokens' });
  const cacheSlot = h('div', { className: 'cache' });
  const querySlot = h('div');
  const barSlot = h('div');
  const checkSlot = h('div');
  const costSlot = h('div');
  const modeSlot = h('div');
  const transportSlot = h('div');

  const cachePanel = panel(
    'The cache after step t',
    cacheSlot,
    costSlot,
  );
  const attentionPanel = panel(
    'The new query attends over the whole cache',
    querySlot,
    barSlot,
    checkSlot,
    transportSlot,
    modeSlot,
  );

  const content = h(
    'div',
    { className: 'chapter' },
    h('p', { className: 'kicker' }, 'Chapter 4'),
    h('h2', null, 'Decoding: one token at a time'),
    p('A model that writes text cannot see the whole sentence. It writes one token, then the next. Step after step, it could recompute every row of the causal attention. That is wasteful, because most of the work is the same as before.'),
    p('The fix is a cache. Each token is turned into a key and a value once, when it arrives. The key is already rotated by its own position, so it is stored in its final form. A new token needs only its own query, key and value, then one row of attention over the cache.'),
    cachePanel,
    attentionPanel,
    p('The surprise is in the last line. The keys were rotated when they were written, and they never change. Yet the raw dot product between the new query and an old key still depends only on how far apart they are. The offset ', tex('t - j'), ' appears in the dot product, not in the stored numbers.'),
    quiz(
      p('When the sequence grows from 5 tokens to 6, which keys need to be rotated again?'),
      p('None. Key ', tex('j'), ' was rotated by ', tex('j\\hat\\theta'), ' when it was written, and nothing about it depends on later tokens. Only the new key and the new query are rotated. The score ', tex('\\tilde q_t\\cdot\\tilde k_j'), ' then depends on ', tex('t-j'), ' by the identity of chapter 1.'),
    ),
    h('h3', null, 'Why the check matters'),
    p('Every row computed from the cache is compared with the same row computed in full, from scratch. The difference is printed in the panel. If the cache were wrong, it would show here, and the test suite fails on the same comparison.'),
    h('p', { className: 'note' }, 'Sources: src/math/attention.ts decodeStep; README.md, the paragraph on the typed decoder and its global cursor, which stores the normalized, rotated keys and the projected values.'),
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
        ...cacheKeys.map((s, j) => cacheCard(j, s.rotated.k, computed.head.v[j], j === t)),
      );
      costSlot.replaceChildren(
        h('p', { className: 'note' }, `This step: ${t + 1} dot product${t === 0 ? '' : 's'}, one per cached key. Summed over the sentence: ${(T * (T + 1)) / 2}, which is why the cost grows with the square of the length.`),
      );

      querySlot.replaceChildren(
        h(
          'div',
          { className: 'row' },
          h('span', { className: 'label' }, tex(`\\tilde q_{${t}}`)),
          chips(step.rotated.q, COLOR.query),
        ),
        h('p', { className: 'note' }, `Token "${TOKENS[t]}" is at position ${t}, so its query and key turn by ${t}·θ̂ band by band.`),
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
        h(
          'p',
          { className: 'check' },
          ok ? '✓ ' : '✗ ',
          `Cached output of this step minus the full recomputation of row ${t}: largest difference ${diff.toExponential(1)}.`,
        ),
      );
      transportSlot.replaceChildren(
        controls(
          button('← Previous', () => send({ type: 'decode/step', step: Math.max(1, decode.step - 1) }), 'ghost'),
          button('Next →', () => send({ type: 'decode/step', step: Math.min(T, decode.step + 1) }), 'ghost'),
          button(decode.playing ? 'Pause' : 'Play', () => send({ type: 'decode/play' }), 'primary'),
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
              { value: 'plain' as Scoring, label: 'Plain head' },
              { value: 'capri' as Scoring, label: 'Capri-Centi scoring' },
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
