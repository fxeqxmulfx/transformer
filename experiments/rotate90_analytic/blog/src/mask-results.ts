/// <reference types="vite/client" />

import snapshot from "./embedding-grid.csv?raw";

export const reportedSeeds = [11, 17, 23] as const;
export const sweepDepths = [32, 64, 128] as const;
export const heldOutCount = 4656;
export const sweepCap = 1_000;
export const embeddingNormBits = 1 | 2 | 128;
export const ffnInputNorm = 4;
export const skipNorm = 8;
export const preReluNorm = 16;
export const postReluNorm = 32;
export const finalStateNorm = 64;
export const logitsNorm = 256;
export const downOutputNorm = 512;
export const postAdditionNorm = 1024;
export const combinedInputNorm = 2048;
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
    const [seed, depth, mask, peak, , firstPerfect, nonfiniteAt] = row.split(",");
    const key = `${depth}/${seed}`;
    const group = groups.get(key) ?? new Map<number, MaskResult>();
    groups.set(key, group);
    group.set(Number(mask), {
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

export function compareMaskBit(bit: number, fixed: { on: number; off: number }) {
  const comparedBits = fixed.on | fixed.off | bit;
  return sweepDepths.flatMap((depth) => reportedSeeds.map((seed) => {
    const group = results.get(`${depth}/${seed}`);
    const counts = { depth, pairs: 0, onlyClear: 0, onlySet: 0, both: 0 };
    if (!group) return counts;
    for (const [mask, result] of group) {
      if ((mask & comparedBits) !== fixed.on) continue;
      const withBit = group.get(mask | bit);
      if (!withBit) continue;
      const clearPerfect = result.firstPerfect !== undefined;
      const setPerfect = withBit.firstPerfect !== undefined;
      counts.pairs++;
      counts.onlyClear += Number(clearPerfect && !setPerfect);
      counts.onlySet += Number(setPerfect && !clearPerfect);
      counts.both += Number(clearPerfect && setPerfect);
    }
    return counts;
  }));
}

export function summarizeResidualNormOrder() {
  const orders = residualNormOrders.map((order) => ({ ...order, runs: 0, reached100: 0 }));
  const normBits = downOutputNorm | afterResidualGain;
  let onlyBefore = 0;
  let onlyNeither = 0;
  let onlyWithoutSecond = 0;
  let onlyWithSecond = 0;

  for (const group of results.values()) {
    for (const mask of group.keys()) {
      if (mask & normBits) continue;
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
