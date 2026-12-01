/// <reference types="vite/client" />

const original = "../../runs/capri-projected-norms-1024-d256-h64-s11-cap10000";
const summaries = import.meta.glob<string>("../../runs/capri-projected-norms-1024-d256-h64-s11-cap10000/summary.csv", {
  eager: true, import: "default", query: "?raw",
});
const curveFiles = import.meta.glob<string>([
  "../../runs/capri-projected-norms-1024-d256-h64-s11-cap10000/case-{004,016,068,512,516,580,656,672}/curve.csv",
  "../../runs/projected-norms-74/d*-s*/case-{004,016,068,512,516,580,656,672}/curve.csv",
], { import: "default", query: "?raw" });

export type CurveSample = { step: number; correct: number; loss: number | undefined };

export async function loadCurve(depth: number, seed: number, mask: number): Promise<CurveSample[]> {
  const directory = depth === 256 && seed === 11 ? original : `../../runs/projected-norms-74/d${depth}-s${seed}`;
  const loader = curveFiles[`${directory}/case-${String(mask).padStart(3, "0")}/curve.csv`];
  if (!loader) return [];
  const text = await loader();
  return text.trim().split(/\r?\n/).slice(1).map((row) => {
    const [step, correct, , loss] = row.split(",");
    const value = Number(loss);
    return { step: Number(step), correct: Number(correct), loss: loss && Number.isFinite(value) ? value : undefined };
  });
}

export type LogitNorm = "all" | "off" | "on";
export const pairedOutcomes = ["Neither", "Only without", "Only with", "Both"] as const;

export function comparePostDownPairs(logitNorm: LogitNorm) {
  const summary = summaries[`${original}/summary.csv`];
  if (!summary) return undefined;
  const [header, ...rows] = summary.trim().split(/\r?\n/);
  const perfectColumn = header.split(",").indexOf("first100");
  const records = new Map(rows.map((row) => {
    const cells = row.split(",");
    return [Number(cells[0]), Boolean(cells[perfectColumn])];
  }));
  const count = { Neither: 0, "Only without": 0, "Only with": 0, Both: 0 };
  let missing = 0;
  for (let mask = 0; mask < 512; mask++) {
    if (logitNorm !== "all" && Boolean(mask & 256) !== (logitNorm === "on")) continue;
    const without = records.get(mask);
    const withNorm = records.get(mask | 512);
    if (without === undefined || withNorm === undefined) {
      missing++;
      continue;
    }
    const outcome = pairedOutcomes[Number(without) + 2 * Number(withNorm)];
    count[outcome]++;
  }
  return { count, missing };
}
