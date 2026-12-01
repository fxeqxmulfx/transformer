/// <reference types="vite/client" />

import type { SweepDepth } from "./mask-results.ts";

const curveFiles = import.meta.glob<string>(
  "../../runs/capri-projected-joint-input-grid-x1-s*-cap1000/d{32,64,128}-relu-h32/case-{004,016,068,512,516,528,544,580,784,2832}/curve.csv",
  { import: "default", query: "?raw" },
);

export type CurveSample = { step: number; correct: number; loss: number | undefined };

export async function loadCurve(depth: SweepDepth, seed: number, mask: number): Promise<CurveSample[]> {
  const directory = `../../runs/capri-projected-joint-input-grid-x1-s${seed}-cap1000/d${depth}-relu-h32`;
  const loader = curveFiles[`${directory}/case-${String(mask).padStart(3, "0")}/curve.csv`];
  if (!loader) return [];
  const text = await loader();
  return text.trim().split(/\r?\n/).slice(1).map((row) => {
    const [step, correct, , loss] = row.split(",");
    const value = Number(loss);
    return { step: Number(step), correct: Number(correct), loss: loss && Number.isFinite(value) ? value : undefined };
  });
}
