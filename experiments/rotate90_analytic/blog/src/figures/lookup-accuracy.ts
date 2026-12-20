import { accuracy, lookupRun, reach, testAt, v3Runs } from "../capri-milli-v3-runs.ts";

/** How dark a cell is: 0 at the guess of one letter in five, 1 when every answer is right. */
export const shade = (share: number) => Math.max(0, Math.min(1, (share - 0.2) / 0.8));
/** A share in whole percent, and 100 only when nothing was missed. */
export const percent = (share: number) => (share < 1 && share >= 0.995 ? ">99" : String(Math.round(100 * share)));
export const passesText = (passes: number) => `${passes} ${passes === 1 ? "pass" : "passes"}`;

/** The models the figures offer, by seed. */
export const seedLabels = v3Runs.map((run) => run.label);
export const seedChoices = v3Runs.map((run) => ({ value: run.label, name: String(run.seed) }));
/** The label asked for, or the first seed when there is no such run. */
export const knownLabel = (label: string) => (seedLabels.includes(label) ? label : seedLabels[0]);

const left = 14;
const top = 7;
const cell = { width: 8.6, height: 7 };

/** Figure 1: the share of right answers by hops across and by passes down, for one seed. */
export function accuracyView(label: string) {
  const run = lookupRun(knownLabel(label));
  const rows = run.test.map((test, row) => ({
    name: passesText(test.passes),
    y: top + row * cell.height,
    cells: test.right.map((right, column) => {
      const share = right / test.asked;
      return {
        x: left + column * cell.width,
        shade: shade(share),
        text: percent(share),
        title: `${column + 1} ${column ? "hops" : "hop"}, ${passesText(test.passes)}: ${right} of ${test.asked} right`,
      };
    }),
  }));
  const chains = run.test.map((test) => `${reach(test)} at ${passesText(test.passes)}`);
  return {
    label: run.label,
    models: seedChoices,
    cell,
    height: top + rows.length * cell.height + 1,
    columns: Array.from({ length: 10 }, (_, column) => ({ x: left + (column + 0.5) * cell.width, name: String(column + 1) })),
    rows,
    description: `Seed ${run.seed}: right answers in percent, by hops across and by passes down`,
    readout: `Seed ${run.seed}. The longest chain answered at least 90% of the time, with every shorter one: ${chains.join(", ")}. Over all ten lengths at 5 passes: ${(100 * accuracy(testAt(run, 5))).toFixed(2)}% right.`,
  };
}
