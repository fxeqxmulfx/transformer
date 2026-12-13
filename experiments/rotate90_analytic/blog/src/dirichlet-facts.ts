import { runs } from "./dirichlet-runs.ts";
import type { RowZero, SeedRun } from "./dirichlet-runs.ts";
import { lapses } from "./figures/dirichlet-loss.ts";
import { seenWithAnswer } from "./figures/dirichlet-table.ts";

/**
 * The numbers the Dirichlet-clocks note reads off the runs, shared by the original and its
 * translations, which write them each in their own language.
 */

/** The smallest and largest of `values`. */
export const span = (values: readonly number[]) => [Math.min(...values), Math.max(...values)] as const;
/** The frequencies carrying at least 5% of a seed's unit strength. */
export const main = (frequencies: readonly (readonly [number, number])[]) => frequencies.filter(([, share]) => share >= 0.05).map(([k]) => k);
export const [start, early, , stop] = runs.traced.summaries;
/** Seed 11, whose units, table and clock the figures trace. */
export const traced = runs.seeds[0];
export const weakest = traced.weakest;
/** How many main frequencies each seed has. */
export const mains = runs.seeds.map((run) => main(run.units.frequencies).length);
/** How many of the 96 cells with answer 61 seed 11 trained on. */
export const answer61 = seenWithAnswer(runs.held, 61);
/** The fewest and most training cells over the 96 nonzero answers. */
export const answerSpan = span(Array.from({ length: 96 }, (_, i) => seenWithAnswer(runs.held, i + 1)));
/** One part of the weakest hidden margin over the seeds. */
export const partSpan = (part: number) => span(runs.seeds.map((run) => run.weakest.parts[part]));
/** How much one part takes from the weakest hidden margin over the seeds, as positive numbers. */
export const takeSpan = (part: number) => span(runs.seeds.map((run) => -run.weakest.parts[part]));
/** The largest mean lift of a part on the hidden cells of any seed. */
export const heldLift = Math.max(...runs.seeds.flatMap((run) => run.lift.held.map(Math.abs)));
/** The seed whose weakest hidden margin `pick` chooses. */
export const seedOf = (pick: (values: number[]) => number) => {
  const margins = runs.seeds.map((run) => run.weakest.margin);
  return runs.seeds[margins.indexOf(pick(margins))].seed;
};
export const marginSpan = span(runs.seeds.map((run) => run.weakest.margin));
export const trainMarginSpan = span(runs.seeds.map((run) => run.minMargin.train));
export const seed23 = runs.seeds.find((run) => run.seed === 23)!;
export const late23 = lapses(seed23).after;
/** A seed's held-out loss at the last epoch it ran. */
export const end = (run: SeedRun) => run.curve.heldLoss.at(-1)!;
/** The seeds whose held-out loss stayed below the certificate's line, in the order they got there. */
export const crossed = runs.seeds.filter((run) => run.curve.belowFrom !== null).sort((p, q) => p.curve.belowFrom! - q.curve.belowFrom!);
/** The held-out losses at the end of the seeds that ended above the line. */
export const aboveSpan = span(runs.seeds.filter((run) => run.curve.belowFrom === null).map(end));
/** The most cells wrong at once after a seed first had every answer right. */
export const mostWrong = Math.max(...runs.seeds.flatMap((run) => [lapses(run).before.most, lapses(run).after.most]));
/** All median concentrations of u, v and w over the seeds. */
export const concSpan = span(runs.seeds.flatMap((run) => run.units.conc));
export const alignSpan = span(runs.seeds.map((run) => run.units.alignMedian));
/** One number of row 0 and candidate 0 over the seeds, at epoch 0 or at the stop. */
const rowZeroSpan = (at: "start" | "stop", pick: (row: RowZero) => number) => span(runs.seeds.map((run) => pick(run.rowZero[at])));
/** Row 0 and candidate 0 over the seeds; spans are [smallest, largest], terms ordered a, b, block. */
export const rowZero = {
  marginStart: rowZeroSpan("start", (r) => r.margin),
  margin: rowZeroSpan("stop", (r) => r.margin),
  /** Candidate 0's mean lead on row 0 from the a term, the b term, and what the block takes back. */
  lead: rowZeroSpan("stop", (r) => r.lead[0]),
  leadB: rowZeroSpan("stop", (r) => r.lead[1]),
  takeBack: rowZeroSpan("stop", (r) => -r.lead[2]),
  voteStart: rowZeroSpan("start", (r) => r.vote[0]),
  vote: rowZeroSpan("stop", (r) => r.vote[0]),
  /** How much the block writes against q = a. */
  against: rowZeroSpan("stop", (r) => -r.vote[2]),
  axisStart: rowZeroSpan("start", (r) => r.axis),
  axis: rowZeroSpan("stop", (r) => r.axis),
  /** The mean overlap ⟨r_p, r_q⟩ of two nonzero rows, 128 times their mean cosine. */
  overlap: rowZeroSpan("stop", (r) => 128 * r.cosine),
  zeroCos: Math.max(...runs.seeds.map((run) => Math.abs(run.rowZero.stop.zeroCos))),
  share: rowZeroSpan("stop", (r) => r.share),
  /** A random direction's expected share of the same span. */
  random: rowZeroSpan("stop", (r) => r.dimension / 128),
  below: rowZeroSpan("stop", (r) => r.below),
  zeroRival: Math.max(...runs.seeds.map((run) => run.rowZero.stop.zeroRival)),
};
