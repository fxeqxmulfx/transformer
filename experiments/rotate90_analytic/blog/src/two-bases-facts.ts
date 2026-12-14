import { runs } from "./two-bases-runs.ts";
import type { Reading, SeedRun } from "./two-bases-runs.ts";

/**
 * The numbers the two-bases note reads off the runs. Each is computed from the exported data, so
 * the text cannot drift from it.
 */

export const span = (values: readonly number[]) => [Math.min(...values), Math.max(...values)] as const;
const sum = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);

/** The seeds that stopped after 100 epochs above 99%, and those that ran out of epochs. */
export const held = runs.seeds.filter((run) => run.log.hold !== null);
export const missed = runs.seeds.filter((run) => run.log.hold === null);
export const seedOf = (seed: number) => runs.seeds.find((run) => run.seed === seed)!;

export const streakStart = span(held.map((run) => run.log.hold!.fromEpoch));
export const stopEpoch = span(held.map((run) => run.log.hold!.toEpoch));
export const endHeld = span(held.map((run) => run.log.end.held.accuracy));
export const endLoss = span(held.map((run) => run.log.end.held.loss));
/** The share of hidden triples a held seed still gets wrong at its stop. */
export const endWrong = span(held.map((run) => 1 - run.log.end.held.accuracy));
export const zeroHeld = span(runs.seeds.map((run) => run.final.quotientZero.held));

/** The sum of the `n` largest of `shares`. */
export const largestSum = (shares: readonly number[], n: number) => sum([...shares].sort((p, q) => q - p).slice(0, n));
/** The frequencies of the `n` largest of `shares`, which run from frequency 1. */
export const largestFrequencies = (shares: readonly number[], n: number) =>
  shares.map((share, i) => ({ k: i + 1, share })).sort((p, q) => q.share - p.share).slice(0, n).map(({ k }) => k);

/** The road a seed takes: the quotient reaches the scores mostly through waves, or through characters. */
export function road(reading: Reading): "waves" | "characters" | "both" {
  const waves = largestSum(reading.through.waves, 4);
  const characters = largestSum(reading.through.characters, 6);
  if (waves > 0.75) return "waves";
  if (waves < 0.25) return "characters";
  return characters > 0.2 ? "both" : "waves";
}
export const byWaves = runs.seeds.filter((run) => road(run.final) === "waves");
export const byBoth = runs.seeds.filter((run) => road(run.final) === "both");
export const byCharacters = runs.seeds.filter((run) => road(run.final) === "characters");

/** The mirror of a character frequency: k and 96 − k carry the same real power. */
const fold = (k: number) => {
  const r = ((k % 96) + 96) % 96;
  return r > 48 ? 96 - r : r;
};
/** Whether a seed's six largest characters are the first six multiples of its largest one. */
export function harmonics(run: SeedRun) {
  const top = largestFrequencies(run.final.through.characters, 6);
  const multiples = new Set(Array.from({ length: 6 }, (_, j) => fold((j + 1) * top[0])));
  return top.every((k) => multiples.has(k));
}
export const harmonicSeeds = byCharacters.filter(harmonics);

/** For the character seeds: shares of the scores. */
const characterFinals = byCharacters.map((run) => run.final);
export const characterShares = {
  waves: span(characterFinals.map((r) => largestSum(r.through.waves, 4))),
  characters: span(characterFinals.map((r) => largestSum(r.through.characters, 6))),
  allCharacters: span(characterFinals.map((r) => sum(r.through.characters))),
  clockShape: span(characterFinals.map((r) => r.clock.shapeShare)),
  dirichletShape: span(characterFinals.map((r) => r.dirichlet.shapeShare)),
  quotient: span(characterFinals.map((r) => r.profiles.quotient)),
  quotientShift: span(characterFinals.map((r) => r.profiles.quotientShift)),
  scaled: span(characterFinals.map((r) => r.profiles.scaled)),
  /** Of each seed's largest character, the share of its table of (c, q) that is a function of q − c. */
  shifted: span(characterFinals.map((r) => r.through.shifted[largestFrequencies(r.through.characters, 1)[0] - 1])),
  rest: span(characterFinals.map((r) => r.partShares[8])),
};
export const clockMargins = span(runs.seeds.map((run) => run.final.clock.margin));

/** At the position of b after the last block: the share of the stream that is a function of x, and its best character and wave. */
export const lastAtB = (run: SeedRun) => run.final.positionB[run.final.positionB.length - 1];
const others = runs.seeds.filter((run) => run.seed !== 1);
export const bestCharacterAtB = span(others.map((run) => lastAtB(run).character![1]));
export const bestWaveAtB = span(others.map((run) => lastAtB(run).wave![1]));

/** Seed 1's snapshots before and after it changed basis, and seed 3's first one after epoch 0. */
export const seed1 = seedOf(1);
export const seed1Before = seed1.snapshots!.find((r) => r.update === 20000)!;
export const seed1After = seed1.snapshots!.find((r) => r.update === 30000)!;
export const seed3 = seedOf(3);
export const seed3Early = seed3.snapshots!.find((r) => r.update === 40000)!;

/** The weakest hidden triple of each seed, and the spans of its clock lead and its rest. */
export const weakestClock = span(runs.seeds.map((run) => run.final.weakest.parts[0]));
export const weakestRest = span(runs.seeds.map((run) => run.final.weakest.parts[8]));
export const weakestMargin = span(runs.seeds.map((run) => run.final.weakest.margin));

/** The largest |seen lift + held lift| of the a, b, c and x parts over the seeds: the halves are equal, so the two lifts cancel. */
export const liftImbalance = Math.max(
  ...runs.seeds.flatMap((run) => [3, 4, 5, 6].map((i) => Math.abs(run.final.seen.lift[i] + run.final.held.lift[i]))),
);
export const liftLargest = Math.max(...runs.seeds.flatMap((run) => [3, 4, 5, 6].map((i) => Math.abs(run.final.held.lift[i]))));
