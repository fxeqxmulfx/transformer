/// <reference types="vite/client" />

import snapshot from "./embedding-grid.csv?raw";

export const reportedSeeds = [11, 17, 23] as const;
export const sweepDepths = [32, 64, 128] as const;
export const heldOutCount = 4656;
export const sweepCap = 1_000;
export const embeddingNormBits = 1 | 2 | 128;
export const downOutputNorm = 512;
export const afterResidualGain = 8192;
export const noResidualGain = 16384;
export type SweepDepth = (typeof sweepDepths)[number];

export const residualNormOrders = [
  { bits: 0, label: "Neither" },
  { bits: downOutputNorm, label: "Before scale only" },
  { bits: afterResidualGain, label: "After scale only" },
  { bits: downOutputNorm | afterResidualGain, label: "Both" },
] as const;

interface MaskResult {
  readonly first99: number | undefined;
  readonly firstPerfect: number | undefined;
  readonly peakCorrect: number;
  readonly nonfiniteAt: number | undefined;
}

function numberFrom(value: string | undefined) {
  return value && /^\d+$/.test(value) ? Number(value) : undefined;
}

function collectResults() {
  const groups = new Map<string, Map<number, MaskResult>>();
  const [, ...rows] = snapshot.trimEnd().split(/\r?\n/);
  for (const row of rows) {
    const [seed, depth, mask, peak, first99, firstPerfect, nonfiniteAt] = row.split(",");
    const key = `${depth}/${seed}`;
    const group = groups.get(key) ?? new Map<number, MaskResult>();
    groups.set(key, group);
    group.set(Number(mask), {
      first99: numberFrom(first99),
      firstPerfect: numberFrom(firstPerfect),
      peakCorrect: Number(peak),
      nonfiniteAt: numberFrom(nonfiniteAt),
    });
  }
  return groups;
}

const results = collectResults();

export function maskResult(depth: SweepDepth, seed: number, mask: number) {
  return results.get(`${depth}/${seed}`)?.get(mask);
}

export function compareScale(depth: SweepDepth, seed: number, onlyNormAfterScale = false) {
  const group = results.get(`${depth}/${seed}`);
  const counts = { pairs: 0, onlyScaled: 0, onlyUnscaled: 0, both: 0 };
  if (!group) return counts;
  for (const [mask, result] of group) {
    if ((mask & noResidualGain) !== 0 || (onlyNormAfterScale && !(mask & afterResidualGain))) continue;
    const unscaled = group.get(mask | noResidualGain);
    if (!unscaled) continue;
    const scaledPerfect = result.firstPerfect !== undefined;
    const unscaledPerfect = unscaled.firstPerfect !== undefined;
    counts.pairs++;
    counts.onlyScaled += Number(scaledPerfect && !unscaledPerfect);
    counts.onlyUnscaled += Number(unscaledPerfect && !scaledPerfect);
    counts.both += Number(scaledPerfect && unscaledPerfect);
  }
  return counts;
}

export function summarizeResidualNormOrder() {
  const orders = residualNormOrders.map((order) => ({ ...order, runs: 0, reached100: 0 }));
  const scaleAndNormBits = noResidualGain | downOutputNorm | afterResidualGain;
  let onlyBefore = 0;
  let onlyNeither = 0;
  let onlyWithoutSecond = 0;
  let onlyWithSecond = 0;

  for (const group of results.values()) {
    for (const mask of group.keys()) {
      if (mask & scaleAndNormBits) continue;
      const runs = orders.map((order) => group.get(mask | order.bits));
      for (const [index, run] of runs.entries()) {
        if (!run) continue;
        orders[index].runs++;
        orders[index].reached100 += Number(run.firstPerfect !== undefined);
      }
      const [neither, before, , both] = runs;
      const beforePerfect = before?.firstPerfect !== undefined;
      if (neither && before) {
        const neitherPerfect = neither.firstPerfect !== undefined;
        onlyBefore += Number(beforePerfect && !neitherPerfect);
        onlyNeither += Number(neitherPerfect && !beforePerfect);
      }
      if (before && both) {
        const bothPerfect = both.firstPerfect !== undefined;
        onlyWithoutSecond += Number(beforePerfect && !bothPerfect);
        onlyWithSecond += Number(bothPerfect && !beforePerfect);
      }
    }
  }
  return { orders, onlyBefore, onlyNeither, onlyWithoutSecond, onlyWithSecond };
}

export function summarizeEmbeddingMode(depth: SweepDepth, seed: number, normalized: boolean) {
  const groups = results.get(`${depth}/${seed}`);
  let completed = 0;
  let reached99 = 0;
  let reached100 = 0;
  let fastest: { step: number; masks: number[] } | undefined;
  for (const [mask, result] of groups ?? []) {
    if (Boolean(mask & embeddingNormBits) !== normalized) continue;
    completed++;
    if (result.first99 !== undefined) reached99++;
    const step = result.firstPerfect;
    if (step === undefined) continue;
    reached100++;
    if (!fastest || step < fastest.step) fastest = { step, masks: [mask] };
    else if (step === fastest.step) fastest.masks.push(mask);
  }
  fastest?.masks.sort((a, b) => a - b);
  return { completed, reached99, reached100, fastest };
}
