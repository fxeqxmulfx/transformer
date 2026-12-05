import { readFileSync } from "node:fs";
import { initialState } from "../core.ts";
import type { DivisionResults } from "../core.ts";
import { reportedSeeds, sweepDepths } from "../mask-settings.ts";

/** Only the nine records visible in the initial diagram belong in the static HTML. */
export function initialDivisionResults(): DivisionResults | null {
  let source: string;
  try {
    source = readFileSync("public/milli-division-results.json", "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
  const runs: DivisionResults = JSON.parse(source);
  const { mask } = initialState("").divisionAttention;
  return Object.fromEntries(sweepDepths.map(depth => [
    depth, Object.fromEntries(reportedSeeds.map(seed => {
      const run = runs[depth]?.[seed]?.[mask];
      return [seed, run ? { [mask]: run } : {}];
    })),
  ]));
}
