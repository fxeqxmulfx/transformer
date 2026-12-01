import { useState } from "react";
import { compareMaskBit, noResidualGain, sweepDepths } from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

const number = new Intl.NumberFormat("en");

function UpdateSize() {
  const [rms, setRms] = useState(2);
  const [depth, setDepth] = useState<SweepDepth>(128);
  const gain = 1 / Math.sqrt(2 * depth);
  const rows = [["With scale", gain * rms], ["Without scale", rms]] as const;
  const maximum = 4;

  return (
    <figure className="analysis-figure">
      <figcaption>How much does the multiplier shrink the update?</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS entering scale · {rms.toFixed(2)}
          <input type="range" min="0" max={maximum} step=".01" value={rms}
            onChange={(event) => setRms(Number(event.target.value))} />
        </label>
        <label>Depth
          <select value={depth} onChange={(event) => setDepth(sweepDepths[event.target.selectedIndex])}>
            {sweepDepths.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
      </div>
      <table className="article-table residual-rms-table" aria-label="RMS before and after the multiplier">
        <thead>
          <tr><th scope="col">Setting</th><th scope="col">Before multiplier</th><th scope="col">After multiplier</th></tr>
        </thead>
        <tbody>
          {rows.map(([label, output]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {[rms, output].map((value, column) => (
                <td key={column} className={column === 1 ? "residual-rms-highlighted" : undefined}>
                  <strong>{value.toFixed(4)}</strong>
                  <div className="analysis-bar-track" aria-hidden="true">
                    <div style={{ width: `${100 * value / maximum}%` }} />
                  </div>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="analysis-note">All bars use the same RMS range, from 0 to {maximum}.</p>
    </figure>
  );
}

type Cell = ReturnType<typeof compareMaskBit>[number];

function count(cells: readonly Cell[]) {
  const totals = { pairs: 0, onlyScaled: 0, onlyUnscaled: 0, both: 0 };
  for (const cell of cells) {
    totals.pairs += cell.pairs;
    totals.onlyScaled += cell.onlyClear;
    totals.onlyUnscaled += cell.onlySet;
    totals.both += cell.both;
  }
  return totals;
}

const compared = compareMaskBit(noResidualGain, { on: 0, off: 0 });
const totals = count(compared);
const byDepth = sweepDepths.map((depth) => ({
  label: depth,
  ...count(compared.filter((cell) => cell.depth === depth)),
}));
function PerfectRuns() {
  return (
    <div className="table-scroll" role="region" aria-label="Residual scaling results by depth" tabIndex={0}>
      <table className="article-table">
        <caption>Runs reaching 100% held-out accuracy within 1,000 updates</caption>
        <thead>
          <tr>
            <th scope="col">Depth</th><th scope="col">Pairs</th>
            <th scope="col">With scale</th><th scope="col">Without scale</th>
          </tr>
        </thead>
        <tbody>
          {byDepth.map(({ label, pairs, onlyScaled, onlyUnscaled, both }) => (
            <tr key={label}>
              <th scope="row">{label}</th><td>{number.format(pairs)}</td>
              <td>{number.format(onlyScaled + both)}</td><td>{number.format(onlyUnscaled + both)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ResidualScale() {
  return (
    <>
      <UpdateSize />
      <p>
        In the full width-32 ReLU sweep, <strong>{number.format(totals.onlyScaled + totals.both)}</strong> scaled
        runs reached 100%, compared with <strong>{number.format(totals.onlyUnscaled + totals.both)}</strong> unscaled
        runs across {number.format(totals.pairs)} pairs. That is {number.format(totals.onlyScaled - totals.onlyUnscaled)} more
        perfect runs, the largest gap among the switches.
      </p>
      <PerfectRuns />
      <p>
        Only the scaled run reached 100% in {number.format(totals.onlyScaled)} pairs, only the unscaled run
        reached it in {number.format(totals.onlyUnscaled)}, and both did in {number.format(totals.both)}.
      </p>
    </>
  );
}
