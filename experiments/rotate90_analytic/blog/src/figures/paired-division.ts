export const divisionSeeds = [100, 101, 102] as const;
export const divisionPasses = [1, 3, 5, 7, 10] as const;
export type DivisionSeed = (typeof divisionSeeds)[number];
export type DivisionPasses = (typeof divisionPasses)[number];

// Correct answers on the full hidden split at update 160,000. Each pair
// is [B3, Norm-E] in the pass sweep of the Capri-Milli v7 README.
const hiddenCounts: Record<DivisionSeed, Record<DivisionPasses, readonly [number, number]>> = {
  100: { 1: [47971, 47913], 3: [47999, 47967], 5: [48000, 47971], 7: [48000, 47970], 10: [48000, 47970] },
  101: { 1: [47417, 541], 3: [47668, 562], 5: [47666, 561], 7: [47666, 561], 10: [47665, 561] },
  102: { 1: [5013, 44990], 3: [21419, 47173], 5: [22108, 47174], 7: [22278, 47179], 10: [22252, 47180] },
};

function compare(controller: number, normalized: number, total: number) {
  const bars = [
    { label: "B3", correct: controller, percent: 100 * controller / total },
    { label: "Norm-E", correct: normalized, percent: 100 * normalized / total },
  ];
  const difference = controller - normalized;
  const lead = Math.abs(difference).toLocaleString("en-US");
  const winner = difference > 0 ? "B3" : "Norm-E";
  return { bars, total, difference, description: difference === 0 ? "Tie" : `${winner} leads by ${lead} answers` };
}

export function compareDivision(seeds: readonly DivisionSeed[], passes: DivisionPasses) {
  const rows = divisionSeeds.map(seed => ({
    seed, selected: seeds.includes(seed), ...compare(...hiddenCounts[seed][passes], 48000),
  }));
  const selected = rows.filter(row => row.selected);
  const sum = (index: number) => selected.reduce((total, row) => total + row.bars[index].correct, 0);
  return { rows, combined: compare(sum(0), sum(1), 48000 * selected.length) };
}
