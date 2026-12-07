// Chapter 5's candidates: five table rows stored with different lengths, and their readout.

import { rmsNormRow, softmaxTemperature } from './readout';
import { dot } from './rope';

export const CANDIDATES = ['the', 'cat', 'sat', 'mat', 'on'] as const;

/** Stored table rows, as [x, y]. Their lengths are part of what the table holds. */
export const TABLE: number[][] = [
  [0.5 * Math.cos(Math.PI / 2), 0.5 * Math.sin(Math.PI / 2)],
  [2.0 * Math.cos((20 * Math.PI) / 180), 2.0 * Math.sin((20 * Math.PI) / 180)],
  [1.0 * Math.cos((200 * Math.PI) / 180), 1.0 * Math.sin((200 * Math.PI) / 180)],
  [3.0 * Math.cos((300 * Math.PI) / 180), 3.0 * Math.sin((300 * Math.PI) / 180)],
  [1.5 * Math.cos((150 * Math.PI) / 180), 1.5 * Math.sin((150 * Math.PI) / 180)],
];

/** The hidden row with the given direction in degrees and length. */
export function hiddenRow(angleDeg: number, magnitude: number): number[] {
  const a = (angleDeg * Math.PI) / 180;
  return [magnitude * Math.cos(a), magnitude * Math.sin(a)];
}

/**
 * Logits and probabilities of the candidates. With `normalize`, each row is RMS-normalized first,
 * as the paper's readout does: logit_v = h · RMSNorm(E_v). Without it, the stored row is used as is.
 */
export function readout(
  h: readonly number[],
  table: readonly (readonly number[])[],
  normalize: boolean,
  temperature: number,
): { logits: number[]; probs: number[] } {
  const rows = normalize ? table.map((row) => rmsNormRow(row)) : table;
  const z = rows.map((row) => dot(h, row));
  return { logits: z, probs: softmaxTemperature(z, temperature) };
}
