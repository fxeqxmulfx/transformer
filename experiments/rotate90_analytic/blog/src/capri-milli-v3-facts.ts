/** What the Capri-Milli v3 note says about its runs, computed from them. */
import { divisionRuns, lookupRuns, pairRuns, reach, testAt } from "./capri-milli-v3-runs.ts";
import type { LookupRun, PairRun } from "./capri-milli-v3-runs.ts";

/** The share from which a table counts as cleared. */
export const clearedShare = 0.9;

/** How many tables are cleared after each visit, counted from the options: a table counts when it and every later one is. */
export const clearedTables = (trace: readonly (readonly number[])[]) =>
  trace.map((shares) => {
    const tables = shares.slice(0, -1);
    const missed = tables.findIndex((share) => share < clearedShare);
    return missed < 0 ? tables.length : missed;
  });

/** The tables cleared after pass 1, 2, …, when the run is read at `passes` passes. */
export const clearedByPass = (run: LookupRun, passes: number) =>
  clearedTables(run.traces[String(passes)].solved).filter((_, visit) => visit > 0 && visit % run.layers === 0);

/** The chains a run follows at 1, 2, 3, 5 and 10 passes. */
export const chains = (run: LookupRun) => run.test.map((test) => reach(test));

/** The runs trained with the options first and questions from any table, for the whole 30,000 updates: every activation, rate and decay. */
export const fullRuns = lookupRuns.filter((run) => run.optionsFirst && run.startsAnywhere && run.updates === 30000);

/** Whether a run follows R − 1 lookups in R passes at each number of passes that training draws and the test asks. */
export const isOneShort = (run: LookupRun) => [1, 2, 3, 5].every((passes) => reach(testAt(run, passes)) === passes - 1);

/** The most attention that a head pays, at some visit of five passes, to the row `ahead` lookups on along a name's own chain, on average over the names. */
export const aim = (run: LookupRun, ahead = 1) => Math.max(...run.traces["5"].ahead.map((shares) => shares[ahead - 1]));
/** Between the runs with a head aimed at the next row and those without lies a wide gap; half is a cut inside it. */
export const isAimed = (run: LookupRun) => aim(run) > 0.5;

export const stopped = fullRuns.filter(isOneShort);
export const past = fullRuns.filter((run) => reach(testAt(run, 5)) > 4);
export const stoppedAimed = stopped.filter(isAimed);
export const stoppedBlind = stopped.filter((run) => !isAimed(run));

/** The update at which a run first answered 90% of the validation questions of `hops` hops, or undefined. */
export const learnedAt = (run: LookupRun, hops: number) => run.learned.find(([length]) => length === hops)?.[1];

/** The reports at which a run follows 0, 1, 2 and 4 hops at 1, 2, 3 and 5 passes. */
export const slowReports = (run: LookupRun) => run.climb.filter(([, one, two, three, five]) => one === 0 && two === 1 && three === 2 && five === 4);

/** The least and the greatest of `values`. */
export const bounds = (values: readonly number[]): readonly [number, number] => [Math.min(...values), Math.max(...values)];

/** The division runs of one activation and rate, by seed. */
export const divisions = (activation: string, rate: number) =>
  divisionRuns.filter((run) => run.activation === activation && run.rate === rate).sort((one, other) => one.seed - other.seed);

/** The run with hidden pairs of one seed and length. */
export function pairRun(seed: number, updates: number): PairRun {
  const run = pairRuns.find((candidate) => candidate.seed === seed && candidate.updates === updates);
  if (!run) throw new Error(`no run hides pairs on seed ${seed} for ${updates} updates`);
  return run;
}

/** The first report of a run with hidden pairs to answer `share` of their sample. */
export function pairsPass(run: PairRun, share: number): number {
  const report = run.path.find(([, , hidden]) => hidden >= share);
  if (!report) throw new Error(`${run.label} never answers ${share} of the hidden pairs`);
  return report[0];
}

/** The root mean square that the stream would have after pass `pass` of `passes` if its writes were unrelated: each of the 2 L R writes adds 1 / (2 L R) to the mean square. */
export const unrelatedRms = (pass: number, passes: number) => Math.sqrt(1 + pass / passes);

/** Whether the classifier reads one more table after each of five passes, and no more. */
export const clearsOneAPass = (run: LookupRun) => clearedByPass(run, 5).join() === "1,2,3,4,5";
/** The runs that the classifier reads as slow and that answer more than four hops all the same. */
export const hidden = past.filter(clearsOneAPass);
