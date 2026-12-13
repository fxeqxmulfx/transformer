import { foldedPower, fourier, order } from "../dirichlet.ts";
import { runs } from "../dirichlet-runs.ts";
import { signed } from "./dirichlet-draw.ts";

export const tracedEpochs = runs.traced.epochs;
export const tracedUnits = runs.traced.units.map((unit) => ({ unit: unit.unit, k: unit.readings[unit.readings.length - 1].k[0] }));

const names = ["u(a) against log a", "v(b) against log b", "w(q) against log q"] as const;

/** A curve through the 96 values, scaled so its largest magnitude reaches ±1. */
function line(x: readonly number[]) {
  const top = Math.max(...x.map(Math.abs), 1e-12);
  return x.map((value, t) => `${t ? "L" : "M"}${t} ${(-value / top).toFixed(4)}`).join(" ");
}

/** Figure 5 for traced unit `index` at traced epoch `step`. */
export function neuronView(index: number, step: number) {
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
      name: names[i],
      line: line(x),
      bars: foldedPower(x).map((share, k) => ({ k: k + 1, share, dominant: k + 1 === reading.k[i] })),
    })),
    hand: { x: Math.cos(turn), y: -Math.sin(turn) },
    readout: `Unit ${unit.unit} at epoch ${tracedEpochs[step].toLocaleString("en")}: dominant frequency of u, v, w ${reading.k.join(", ")} · concentration ${reading.conc.map((c) => signed(c)).join(", ")} · alignment cos(φu − φv − φw) at k = ${reading.k[0]}: ${signed(reading.align)}`,
    cohort: `All 128 units at this epoch: median concentration ${summary.conc.map((c) => signed(c)).join(", ")} · ${Math.round(100 * summary.sameK)}% of the strength in units whose u, v, w share a frequency · median alignment ${signed(summary.alignMedian)}`,
  };
}

export const notches = order;
