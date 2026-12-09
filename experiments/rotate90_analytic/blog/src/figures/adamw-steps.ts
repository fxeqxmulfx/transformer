// AdamW as Capri-Centi runs it (capri_centi_image_recognize/two_pass_main.cpp, Adam::step and
// rate; Lean: CapriCenti.Training.optimizerRate and CapriCenti.TwoPass.train). The gradients of
// the toy weight are made up: thirty with a steady sign, then thirty of pure noise.

import { normals } from "./init-draws.ts";

export const beta1 = 0.9;
export const beta2 = 0.98;
export const epsilon = 1e-8;
export const weightDecay = 0.1;

/** One-based AdamW/WSD rate: 1% warmup, hold, cosine to zero over the last 10%, both rounded down. */
export function rate(peak: number, budget: number, step: number): number {
  const warm = Math.max(1, Math.floor(budget / 100));
  const cooldown = Math.floor(budget / 10);
  const start = budget - cooldown;
  if (cooldown > 0 && step > start) return (peak / 2) * (1 + Math.cos((Math.PI * (Math.min(step, budget) - start)) / cooldown));
  return peak * Math.min(1, step / warm);
}

/** The run two-pass-w64-both: 1,650 updates at peak 0.003. */
export const budget = 1650;
export const peak = 0.003;

export interface AdamState {
  readonly step: number;
  readonly gradient: number;
  readonly mHat: number;
  readonly rootVHat: number;
  /** The update divided by the learning rate, before weight decay. */
  readonly stepOverRate: number;
}

/** Bias-corrected AdamW moments and step sizes for a sequence of gradients of one weight. */
export function adamTrace(gradients: readonly number[]): AdamState[] {
  let m = 0, v = 0;
  return gradients.map((gradient, index) => {
    const step = index + 1;
    m = beta1 * m + (1 - beta1) * gradient;
    v = beta2 * v + (1 - beta2) * gradient * gradient;
    const mHat = m / (1 - beta1 ** step);
    const rootVHat = Math.sqrt(v) / Math.sqrt(1 - beta2 ** step);
    return { step, gradient, mHat, rootVHat, stepOverRate: mHat / (rootVHat + epsilon) };
  });
}

export const toyLength = 60;
export const steadyUpdates = 30;
const noise = normals(toyLength, 3);
export const toyGradients: readonly number[] = noise.map((z, i) => (i < steadyUpdates ? 1 + 0.6 * z : 0.8 * z));
export const toyTrace: readonly AdamState[] = adamTrace(toyGradients);

/** The update count shown at each frame. */
export const adamFrames: readonly number[] = [1, 2, 5, 10, 30, 34, 38, 45, 60];

/** Learning rate of every update of the run, and the size of a weight that only decay touches. */
export const schedule = Array.from({ length: budget }, (_, i) => rate(peak, budget, i + 1));
export const decayOnly = schedule.reduce<number[]>((sizes, lr) => [...sizes, (sizes.at(-1) ?? 1) * (1 - lr * weightDecay)], []);
