// The prediction step: a hidden row scores each row of the shared table, then a softmax.
//
// Reference: 598a48881:experiments/capri_centi_image_recognize/README.md, "What does the model learn first?"
// and "Historical typed reply": the logit of a candidate is h · RMSNorm(E_v), where the raw
// hidden row h is dotted with the normalized table row of that candidate.

import { dot } from './rope';

/** RMSNorm of one table row: e / √(mean(e²) + ε). */
export function rmsNormRow(e: readonly number[], eps = 1e-5): number[] {
  const meanSquare = e.reduce((acc, x) => acc + x * x, 0) / e.length;
  const scale = 1 / Math.sqrt(meanSquare + eps);
  return e.map((x) => x * scale);
}

/** logit_v = h · RMSNorm(E_v) for every candidate v. */
export function logits(h: readonly number[], table: readonly (readonly number[])[]): number[] {
  return table.map((row) => dot(h, rmsNormRow(row)));
}

/** Softmax with a temperature: the probabilities of softmax(logits / T). */
export function softmaxTemperature(values: readonly number[], temperature: number): number[] {
  const scaled = values.map((v) => v / temperature);
  const top = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - top));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

/** Draw one index from a discrete distribution, using a uniform sample u in [0, 1). */
export function sampleIndex(probs: readonly number[], u: number): number {
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (u < acc) return i;
  }
  return probs.length - 1;
}
