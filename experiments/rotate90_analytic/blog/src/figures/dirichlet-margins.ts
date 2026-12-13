import { runs } from "../dirichlet-runs.ts";
import type { SeedRun } from "../dirichlet-runs.ts";
import type { Lang } from "../i18n.ts";
import { dirichletText } from "./dirichlet-text.ts";

/** One step of a waterfall: part `part` moves the running total from `from` to `to`. */
export interface Step {
  readonly part: number;
  readonly from: number;
  readonly to: number;
}

/** The parts of a margin as steps from 0, so that the last step ends at the margin. */
export function waterfall(parts: readonly number[]): Step[] {
  let total = 0;
  return parts.map((value, part) => {
    const from = total;
    total += value;
    return { part, from, to: total };
  });
}

/** Figure 7's layout, in view-box units: labels on the left, the plot, then the margin column. */
const plot = { left: 19, right: 88, band: 9, pitch: 1.6, bar: 1.25, top: 2 } as const;

/** Figure 7: for each seed, the weakest held-out cell's margin built up part by part. */
export function marginsView(seeds: readonly SeedRun[] = runs.seeds, lang: Lang = "en") {
  const { numbers, margins: text } = dirichletText[lang];
  const steps = seeds.map((run) => waterfall(run.weakest.parts));
  const high = Math.ceil(Math.max(...steps.flat().flatMap(({ from, to }) => [from, to])) / 10) * 10;
  const x = (value: number) => plot.left + ((plot.right - plot.left) * value) / high;
  const bottom = plot.top + seeds.length * plot.band;
  return {
    width: 100,
    height: bottom + 7,
    zero: { x: x(0), top: plot.top - 0.5, bottom },
    ticks: Array.from({ length: high / 10 + 1 }, (_, i) => ({ x: x(10 * i), label: String(10 * i) })),
    axis: { y: bottom, label: bottom + 6, left: plot.left, right: plot.right, middle: (plot.left + plot.right) / 2 },
    marginColumn: plot.right + 6,
    rows: seeds.map((run, row) => {
      const y = plot.top + row * plot.band;
      const { a, b, label, rival, margin } = run.weakest;
      return {
        seed: run.seed,
        name: { y: y + 3.4, cell: y + 6.6, text: text.seed(run.seed), detail: `(${a}, ${b})` },
        bars: steps[row].map(({ part, from, to }) => ({
          part,
          x: x(Math.min(from, to)),
          y: y + part * plot.pitch,
          width: x(Math.max(from, to)) - x(Math.min(from, to)),
          title: text.bar(run.seed, `(${a}, ${b})`, label, rival, text.partNames[part], numbers.fixed(to - from)),
        })),
        links: steps[row].slice(1).map(({ part, from }) => ({ x: x(from), y1: y + (part - 1) * plot.pitch + plot.bar, y2: y + part * plot.pitch })),
        margin: { x: x(margin), y: y + 4 * plot.pitch + plot.bar / 2, text: numbers.fixed(margin) },
      };
    }),
  };
}
