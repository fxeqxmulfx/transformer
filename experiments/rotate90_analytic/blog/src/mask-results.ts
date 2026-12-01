/// <reference types="vite/client" />

export const reportedSeeds = [11, 17, 23] as const;
export const sweepDepths = [32, 64, 128] as const;
export const heldOutCount = 4656;
export const sweepCap = 1_000;
export const embeddingNormBits = 1 | 2 | 128;
export type SweepDepth = (typeof sweepDepths)[number];

interface MaskResult {
  readonly first99: number | undefined;
  readonly firstPerfect: number | undefined;
  readonly peakCorrect: number;
  readonly nonfiniteAt: number | undefined;
}

const summaries = import.meta.glob<string>([
  "../../runs/capri-projected-joint-input-grid-x1-s*-cap1000/d{32,64,128}-relu-h32/summary.csv",
  "../../runs/capri-projected-embedding-grid-x1-s*-cap1000/d{32,64,128}-relu-h32/summary.csv",
], { eager: true, import: "default", query: "?raw" });

function numberFrom(value: string | undefined) {
  return value && /^\d+$/.test(value) ? Number(value) : undefined;
}

function collectResults() {
  const groups = new Map<string, Map<number, MaskResult>>();
  for (const [path, text] of Object.entries(summaries)) {
    const location = /-s(\d+)-cap1000\/d(\d+)-relu-h32\/summary\.csv$/.exec(path);
    if (!location) continue;
    const [, seed, depth] = location;
    const key = `${depth}/${seed}`;
    const group = groups.get(key) ?? new Map<number, MaskResult>();
    groups.set(key, group);
    const [header, ...rows] = text.trim().split(/\r?\n/);
    const columns = header.split(",");
    const maskColumn = columns.indexOf("mask");
    const peakColumn = columns.indexOf("best_correct");
    const first99Column = columns.indexOf("first99");
    const perfectColumn = columns.indexOf("first100");
    const nonfiniteColumn = columns.indexOf("nonfinite_at");
    for (const row of rows) {
      const cells = row.split(",");
      const mask = numberFrom(cells[maskColumn]);
      const peakCorrect = numberFrom(cells[peakColumn]);
      if (mask === undefined || peakCorrect === undefined) continue;
      const embeddingBits = mask & embeddingNormBits;
      if (embeddingBits !== 0 && embeddingBits !== embeddingNormBits) continue;
      group.set(mask, {
        first99: numberFrom(cells[first99Column]),
        firstPerfect: numberFrom(cells[perfectColumn]),
        peakCorrect,
        nonfiniteAt: numberFrom(cells[nonfiniteColumn]),
      });
    }
  }
  return groups;
}

const results = collectResults();

export function maskResult(depth: SweepDepth, seed: number, mask: number) {
  return results.get(`${depth}/${seed}`)?.get(mask);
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
