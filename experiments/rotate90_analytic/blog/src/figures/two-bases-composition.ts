/** Full evaluations of seed 200 at update 40,000. The split and counts are
 * documented in capri_milli_convergence/tracks/composition.md. Each column
 * contains the same (name, denominator, shift) triples across all six tasks.
 */
export const compositionGroups = ["ordinary", "division", "addition", "both"] as const;
export type CompositionGroup = (typeof compositionGroups)[number];

const groups = {
  ordinary: { label: "Neither", total: 357281, description: "Both pairs occurred in training, separately." },
  division: { label: "Division only", total: 96 * 5 * 92, description: "The network has seen the sum with other divisions." },
  addition: { label: "Addition only", total: 96 * 91 * 5, description: "The network has seen the division with other shifts." },
  both: { label: "Both", total: 96 * 5 * 5, description: "Training contained neither pair." },
} as const;

const measurements = [
  { label: "Original", ordinary: 341088, division: 37328, addition: 56, both: 3 },
  { label: "Logarithm", ordinary: 356273, division: 44043, addition: 43438, both: 2386 },
  { label: "Shuffle 24", ordinary: 348451, division: 11769, addition: 40299, both: 542 },
  { label: "Shuffle 48", ordinary: 89035, division: 11148, addition: 0, both: 0 },
  { label: "Shuffle 72", ordinary: 340503, division: 41149, addition: 76, both: 2 },
  { label: "Shuffle 96", ordinary: 352904, division: 32541, addition: 109, both: 5 },
] as const;

export const compositionChoices = compositionGroups.map(group => ({ group, label: groups[group].label }));

export function compositionView(group: CompositionGroup) {
  const { description, total } = groups[group];
  const rows = measurements.map(measurement => {
    const correct = measurement[group];
    return { label: measurement.label, correct, percent: 100 * correct / total };
  });
  return { description, total, rows };
}
