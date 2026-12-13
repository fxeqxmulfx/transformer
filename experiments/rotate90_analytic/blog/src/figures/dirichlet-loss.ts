import { runs } from "../dirichlet-runs.ts";
import type { SeedRun } from "../dirichlet-runs.ts";

/** x · 10^e written with Unicode superscripts, to two significant digits: 5.6 × 10⁻⁴. */
export function scientific(x: number): string {
  const [mantissa, exponent] = x.toExponential(1).split("e");
  return `${mantissa} × 10${power(Number(exponent))}`;
}

/** An exponent in superscript, with a true minus. */
export function power(e: number): string {
  return String(e).replace(/-/g, "⁻").replace(/\d/g, (digit) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(digit)]);
}

const count = (list: readonly { from: number; to: number }[]) => list.reduce((n, m) => n + m.to - m.from + 1, 0);

/**
 * A seed's lapses: the runs of epochs with a wrong answer after the first epoch with every answer
 * right, up to the stop and after it, with how many epochs they cover and the most cells wrong at once.
 */
export function lapses(run: SeedRun) {
  const later = run.curve.misses
    .map(([from, to], i) => ({ from, to, wrong: run.curve.missWrong[i] }))
    .filter(({ from }) => from > run.firstFull);
  const summary = (list: typeof later) => ({
    runs: list.length,
    epochs: count(list),
    most: Math.max(0, ...list.map((m) => m.wrong)),
    first: list[0]?.from ?? null,
    last: list.at(-1)?.to ?? null,
  });
  return { before: summary(later.filter(({ from }) => from <= run.stop)), after: summary(later.filter(({ from }) => from > run.stop)) };
}

/** Figure 8's plot area in view-box units, and the strip of wrong answers beneath it. */
const plot = { left: 13, right: 95, top: 4, bottom: 56, strip: 61, stripHeight: 2.4 } as const;
export const lossBox = { width: 100, height: 72 } as const;

/** Figure 8: every seed's held-out loss against the epoch, both on log scales, with `seed` in front. */
export function lossView(seed: number, seeds: readonly SeedRun[] = runs.seeds) {
  const losses = seeds.flatMap((run) => run.curve.heldLoss);
  const low = Math.floor(Math.log10(Math.min(...losses)));
  const high = Math.ceil(Math.log10(Math.max(...losses)));
  const right = 4;
  const x = (epoch: number) => plot.left + ((plot.right - plot.left) * Math.log10(epoch)) / right;
  const y = (loss: number) => plot.bottom - ((plot.bottom - plot.top) * (Math.log10(loss) - low)) / (high - low);
  const path = (run: SeedRun) =>
    run.curve.epochs.map((epoch, i) => `${i ? "L" : "M"}${x(epoch).toFixed(3)} ${y(run.curve.heldLoss[i]).toFixed(3)}`).join("");
  const run = seeds.find((r) => r.seed === seed) ?? seeds[0];
  const { before, after } = lapses(run);
  const last = run.curve.heldLoss.at(-1)!;
  const threshold = runs.certificate;
  const lines = [
    `Seed ${run.seed}: every answer right for the first time at epoch ${run.firstFull.toLocaleString("en")}. After that, wrong answers in ${before.epochs} epochs, never more than ${before.most} ${before.most === 1 ? "cell" : "cells"} at once, the last at epoch ${run.lastMiss.toLocaleString("en")}; then 1,000 epochs with every answer right, and the stop at epoch ${run.stop.toLocaleString("en")}.`,
  ];
  if (run.continued > run.stop) {
    lines.push(
      after.epochs
        ? `Continued to epoch ${run.continued.toLocaleString("en")}: wrong again in ${after.epochs} epochs from ${after.first!.toLocaleString("en")} to ${after.last!.toLocaleString("en")}, never more than ${after.most} hidden ${after.most === 1 ? "cell" : "cells"} at once.`
        : `Continued to epoch ${run.continued.toLocaleString("en")} with every answer right.`,
    );
  }
  lines.push(
    run.curve.belowFrom !== null
      ? `Held-out loss below ln 2 / 4,656 first at epoch ${run.curve.firstBelow!.toLocaleString("en")}, and at every epoch from ${run.curve.belowFrom.toLocaleString("en")} to the end, ${scientific(last)}.`
      : `Held-out loss at the end ${scientific(last)}, ${last < threshold ? "below" : "above"} ln 2 / 4,656${run.curve.firstBelow !== null ? `, which it first dipped under at epoch ${run.curve.firstBelow.toLocaleString("en")}` : ""}.`,
  );
  return {
    box: lossBox,
    plot,
    others: seeds.filter((r) => r !== run).map(path),
    chosen: path(run),
    threshold: { y: y(threshold), label: "ln 2 / 4,656" },
    stop: { x: x(run.stop) },
    misses: run.curve.misses.map(([from, to]) => ({ x: x(from), width: Math.max(0.35, x(to + 1) - x(from)) })),
    xTicks: Array.from({ length: right + 1 }, (_, e) => ({ x: x(10 ** e), label: (10 ** e).toLocaleString("en") })),
    yTicks: Array.from({ length: high - low + 1 }, (_, i) => ({ y: y(10 ** (low + i)), label: low + i === 0 ? "1" : `10${power(low + i)}` })),
    readout: lines,
  };
}
