import { foldedPower, fourier, order } from "../dirichlet.ts";
import { runs } from "../dirichlet-runs.ts";
import type { Lang } from "../i18n.ts";
import { dirichletText } from "./dirichlet-text.ts";

export const tracedEpochs = runs.traced.epochs;
export const tracedUnits = runs.traced.units.map((unit) => ({ unit: unit.unit, k: unit.readings[unit.readings.length - 1].k[0] }));

/** A curve through the 96 values, scaled so its largest magnitude reaches ±1. */
function line(x: readonly number[]) {
  const top = Math.max(...x.map(Math.abs), 1e-12);
  return x.map((value, t) => `${t ? "L" : "M"}${t} ${(-value / top).toFixed(4)}`).join(" ");
}

/** Figure 5 for traced unit `index` at traced epoch `step`. */
export function neuronView(index: number, step: number, lang: Lang = "en") {
  const text = dirichletText[lang].neurons;
  const unit = runs.traced.units[index];
  const reading = unit.readings[step];
  const signals = unit.signals[step];
  const phase = (x: readonly number[]) => {
    const { x: re, y: im } = fourier(x, reading.k[0]);
    return Math.atan2(im, re);
  };
  const [pu, pv, pw] = signals.map(phase);
  const turn = pu - pv - pw;
  const summary = runs.traced.summaries[step];
  return {
    epoch: tracedEpochs[step],
    panels: signals.map((x, i) => ({
      name: text.panels[i],
      line: line(x),
      bars: foldedPower(x).map((share, k) => ({ k: k + 1, share, dominant: k + 1 === reading.k[i] })),
    })),
    hand: { x: Math.cos(turn), y: -Math.sin(turn) },
    readout: text.readout(unit.unit, tracedEpochs[step], reading.k, reading.conc, reading.k[0], reading.align),
    cohort: text.cohort(summary.conc, Math.round(100 * summary.sameK), summary.alignMedian),
  };
}

export const notches = order;
