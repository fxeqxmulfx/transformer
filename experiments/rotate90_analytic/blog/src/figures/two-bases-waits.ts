/** Matched waits in updates. Each triple gives seed, reference wait and intervention wait.
 * The experiments use different starting weights and two different accuracy thresholds.
 * See small-model.md, table-ripening.md and basis-change.md in capri_milli_convergence/tracks.
 */
const experiments = {
  decay: {
    label: "Weight decay",
    description: "Raise weight decay from 0.01 to 0.04. The reference is the original training run.",
    threshold: 50,
    waits: [
      [106, 21750, 6000], [107, 17750, 5250], [111, 19000, 5500],
      [112, 22000, 5750], [119, 19750, 5750], [123, 23500, 5250],
    ],
  },
  transplant: {
    label: "Transplant layers",
    description: "Replace feed-forward layers 1–3 with their own weights from 20,000 updates later.",
    threshold: 10,
    waits: [
      [103, 30250, 14250], [107, 25750, 9000], [112, 31500, 12750], [123, 30250, 10000],
      [128, 28500, 11500], [129, 26250, 8750], [131, 32750, 15250],
    ],
  },
  interaction: {
    label: "Remove the table",
    description: "Subtract the interaction of quotient and shift before block 4. Score with that change in place.",
    threshold: 50,
    waits: [
      [0, 12000, 1500], [100, 14500, 1500], [106, 22500, 1500],
      [107, 18500, 1000], [108, 16250, 1500], [8, 28000, 1750],
    ],
  },
} as const;

export type WaitExperiment = keyof typeof experiments;
export const waitChoices = (["decay", "transplant", "interaction"] as const)
  .map(experiment => ({ experiment, label: experiments[experiment].label }));

export function waitView(experiment: WaitExperiment) {
  const { description, threshold, waits } = experiments[experiment];
  const rows = waits.map(([seed, reference, changed]) => ({ seed, reference, changed }));
  const ratios = rows.map(row => row.changed / row.reference).sort((left, right) => left - right);
  const middle = Math.floor(ratios.length / 2);
  const median = (ratios[middle] + ratios[ratios.length - 1 - middle]) / 2;
  return { description, threshold, rows, median };
}
