/** Seed 200, in order of the mean spectral entropy.
 * See capri_milli_convergence/tracks/composition.md for the counts and extraction command.
 * Entropy is computed from the task before training. Times are sampled every 250 updates.
 */
export const entropyReadings = [
  { name: "Logarithm", entropy: 0.8438693326740198, first: 11250, sustained: 29500 },
  { name: "Shuffle 24", entropy: 2.8060309680881037, first: 84500, sustained: 84500 },
  { name: "Shuffle 48", entropy: 3.745424455960912, first: 88250, sustained: 88250 },
  { name: "Shuffle 72", entropy: 4.0957367788685675, first: 52500, sustained: 52500 },
  { name: "Original", entropy: 4.5544817923422825, first: 115000, sustained: 115000 },
] as const;

export const crossingChoices = [
  { criterion: "first", label: "First 90%" },
  { criterion: "sustained", label: "Stay at 90% through 120,000" },
] as const;
export type CrossingCriterion = (typeof crossingChoices)[number]["criterion"];

/** Empirical squared discrepancy at the median widths, from composition_dependence.rs. */
export const medianDiscrepancy = {
  first: { score: "0.04866", count: "28 of 120" },
  sustained: { score: "0.03943", count: "44 of 120" },
} as const;

const horizontal = (entropy: number) => 44 + 336 * entropy / Math.log(96);
const vertical = (update: number) => 204 - 180 * update / 120000;

export const entropyTicks = [0, 1, 2, 3, 4].map(value => ({ value, position: horizontal(value) }));
export const updateTicks = [0, 30000, 60000, 90000, 120000].map(value => ({ value, position: vertical(value) }));

export function entropyView(criterion: CrossingCriterion) {
  const points = entropyReadings.map(reading => {
    const update = reading[criterion];
    const position = horizontal(reading.entropy);
    const height = vertical(update);
    const below = reading.name === "Shuffle 48";
    const left = reading.name !== "Logarithm";
    return {
      ...reading, update, position, height,
      labelPosition: position + (below ? 0 : left ? -9 : 9),
      labelHeight: height + (below ? 19 : 4),
      anchor: below ? "middle" : left ? "end" : "start",
    } as const;
  });
  const logarithm = points[0].update;
  const original = points[points.length - 1].update;
  const ratio = (original / logarithm).toFixed(1);
  const description = criterion === "first"
    ? "Count the first check with at least 2,160 correct out of 2,400."
    : "Count the first check from which every check through update 120,000 reached at least 2,160 correct.";
  return { points, ratio, description, discrepancy: medianDiscrepancy[criterion] };
}
