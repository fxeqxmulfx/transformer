import { describe, expect, it } from 'vitest';
import { CANDIDATES, hiddenRow, readout, TABLE } from '../math/candidates';

// Default settings of chapter 5: angle 40°, |h| = 1.6, temperature 1.
const h = hiddenRow(40, 1.6);

function prob(probs: number[], name: string): number {
  return probs[CANDIDATES.indexOf(name as (typeof CANDIDATES)[number])];
}

describe('chapter 5 readout at the default settings', () => {
  it('normalized rows give the probabilities quoted on the page', () => {
    const { logits, probs } = readout(h, TABLE, true, 1);
    expect(logits[0]).toBeCloseTo(1.45, 2); // "the"
    expect(logits[1]).toBeCloseTo(2.13, 2); // "cat"
    expect(logits[3]).toBeCloseTo(-0.39, 2); // "mat"
    expect(prob(probs, 'cat')).toBeCloseTo(0.6, 2);
    expect(prob(probs, 'the')).toBeCloseTo(0.31, 2);
    expect(prob(probs, 'mat')).toBeCloseTo(0.05, 2);
  });

  it('raw rows let the long "cat" row take almost all the mass', () => {
    const { probs } = readout(h, TABLE, false, 1);
    expect(prob(probs, 'cat')).toBeCloseTo(0.88, 2);
    expect(prob(probs, 'mat')).toBeCloseTo(0.02, 2);
  });

  it('doubling the stored "mat" row changes its probability only with raw rows', () => {
    const doubled = TABLE.map((row, i) => (i === 3 ? row.map((x) => 2 * x) : row));
    const rawBefore = prob(readout(h, TABLE, false, 1).probs, 'mat');
    const rawAfter = prob(readout(h, doubled, false, 1).probs, 'mat');
    expect(rawAfter).toBeLessThan(0.01);
    expect(rawAfter).toBeLessThan(rawBefore);

    const normBefore = prob(readout(h, TABLE, true, 1).probs, 'mat');
    const normAfter = prob(readout(h, doubled, true, 1).probs, 'mat');
    expect(normAfter).toBeCloseTo(normBefore, 4);
  });
});
