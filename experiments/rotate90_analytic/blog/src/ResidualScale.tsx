import { useState } from "react";
import {
  afterResidualGain, compareMaskBit, downOutputNorm, noResidualGain, postAdditionNorm, skipNorm, sweepDepths,
} from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

const number = new Intl.NumberFormat("en");
const maximumRms = 4;

function normalizedRms(rms: number) {
  return rms / Math.sqrt(rms ** 2 + 1e-5);
}

function DepthControl({ depth, onChange }: { depth: SweepDepth; onChange: (depth: SweepDepth) => void }) {
  return (
    <label>Depth
      <select value={depth} onChange={(event) => onChange(sweepDepths[event.target.selectedIndex])}>
        {sweepDepths.map((value) => <option key={value} value={value}>{value}</option>)}
      </select>
    </label>
  );
}

function UpdateSizeTable({ input, rows, outputLabel }: {
  input: number;
  rows: readonly (readonly [string, number])[];
  outputLabel: string;
}) {
  return (
    <>
      <table className="article-table residual-rms-table" aria-label={outputLabel}>
        <thead>
          <tr><th scope="col">Setting</th><th scope="col">Input RMS</th><th scope="col">{outputLabel}</th></tr>
        </thead>
        <tbody>
          {rows.map(([label, output]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {[input, output].map((value, column) => (
                <td key={column} className={column === 1 ? "residual-rms-highlighted" : undefined}>
                  <strong>{value.toFixed(4)}</strong>
                  <div className="analysis-bar-track" aria-hidden="true">
                    <div style={{ width: `${100 * value / maximumRms}%` }} />
                  </div>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="analysis-note">All bars use the same RMS range, from 0 to {maximumRms}.</p>
    </>
  );
}

function ScaledUpdate() {
  const [rms, setRms] = useState(2);
  const [depth, setDepth] = useState<SweepDepth>(128);
  const gain = 1 / Math.sqrt(2 * depth);

  return (
    <figure className="analysis-figure">
      <figcaption>How much does the multiplier shrink the update?</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS entering scale · {rms.toFixed(2)}
          <input type="range" min="0" max={maximumRms} step=".01" value={rms}
            onChange={(event) => setRms(Number(event.target.value))} />
        </label>
        <DepthControl depth={depth} onChange={setDepth} />
      </div>
      <UpdateSizeTable input={rms} rows={[["With scale", gain * rms], ["Without scale", rms]]}
        outputLabel="RMS after multiplier" />
    </figure>
  );
}

const additionOperands = {
  write: {
    inputRms: 0.125,
    caption: "How large is the update at the addition?",
    input: "RMS entering post-scale RMSNorm",
    output: "RMS at addition",
  },
  skip: {
    inputRms: 2,
    caption: "How large is the skip at the addition?",
    input: "Incoming state RMS",
    output: "Skip RMS at addition",
  },
  sum: {
    inputRms: 2,
    caption: "What RMS does the next block receive?",
    input: "Residual sum RMS",
    output: "State RMS after addition",
  },
};

function NormalizedAdditionOperand({ operand }: { operand: keyof typeof additionOperands }) {
  const { inputRms, caption, input, output } = additionOperands[operand];
  const [rms, setRms] = useState(inputRms);
  return (
    <figure className="analysis-figure">
      <figcaption>{caption}</figcaption>
      <label className="analysis-slider">{input} · {rms.toFixed(3)}
        <input type="range" min="0" max={maximumRms} step=".001" value={rms}
          onChange={(event) => setRms(Number(event.target.value))} />
      </label>
      <UpdateSizeTable input={rms} rows={[["RMSNorm off", rms], ["RMSNorm on", normalizedRms(rms)]]}
        outputLabel={output} />
      {operand === "skip" && <p className="analysis-note">The FFN write has RMS 0.25 in both cases.</p>}
    </figure>
  );
}

function NormalizedDownOutput() {
  const [rms, setRms] = useState(2);
  const [depth, setDepth] = useState<SweepDepth>(128);
  const gain = 1 / Math.sqrt(2 * depth);
  return (
    <figure className="analysis-figure">
      <figcaption>How large is the update just after scale?</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS leaving Down · {rms.toFixed(2)}
          <input type="range" min="0" max={maximumRms} step=".01" value={rms}
            onChange={(event) => setRms(Number(event.target.value))} />
        </label>
        <DepthControl depth={depth} onChange={setDepth} />
      </div>
      <UpdateSizeTable input={rms} rows={[["RMSNorm off", gain * rms], ["RMSNorm on", gain * normalizedRms(rms)]]}
        outputLabel="RMS after scale" />
    </figure>
  );
}

type Cell = ReturnType<typeof compareMaskBit>[number];

function count(cells: readonly Cell[]) {
  const totals = { pairs: 0, onlyClear: 0, onlySet: 0, both: 0 };
  for (const cell of cells) {
    totals.pairs += cell.pairs;
    totals.onlyClear += cell.onlyClear;
    totals.onlySet += cell.onlySet;
    totals.both += cell.both;
  }
  return totals;
}

function fullSweep(bit: number) {
  const cells = compareMaskBit(bit, { on: 0, off: 0 });
  return {
    totals: count(cells),
    byDepth: sweepDepths.map((depth) => ({ depth, ...count(cells.filter((cell) => cell.depth === depth)) })),
  };
}

const comparisons = {
  scale: {
    ...fullSweep(noResidualGain),
    Figure: ScaledUpdate,
    heading: "Residual scaling results by depth",
    clear: "With scale",
    set: "Without scale",
    clearText: "with scale",
    setText: "without scale",
    rank: "the largest gap among the switches",
  },
  afterScale: {
    ...fullSweep(afterResidualGain),
    Figure: () => <NormalizedAdditionOperand operand="write" />,
    heading: "Post-scale RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the second-largest gap among the switches",
  },
  beforeScale: {
    ...fullSweep(downOutputNorm),
    Figure: NormalizedDownOutput,
    heading: "Down output RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the third-largest gap among the switches",
  },
  skip: {
    ...fullSweep(skipNorm),
    Figure: () => <NormalizedAdditionOperand operand="skip" />,
    heading: "Skip RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the fourth-largest gap among the switches",
  },
  afterAddition: {
    ...fullSweep(postAdditionNorm),
    Figure: () => <NormalizedAdditionOperand operand="sum" />,
    heading: "Post-addition RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the fifth-largest gap among the switches",
  },
};

export type ResidualComparisonKind = keyof typeof comparisons;

export function ResidualComparison({ kind }: { kind: ResidualComparisonKind }) {
  const { Figure, heading, byDepth, totals, clear, set, clearText, setText, rank } = comparisons[kind];

  return (
    <>
      <Figure />
      <p>
        Across {number.format(totals.pairs)} pairs in the full width-32 ReLU sweep,{" "}
        <strong>{number.format(totals.onlyClear + totals.both)}</strong> runs {clearText} reached 100%, compared with{" "}
        <strong>{number.format(totals.onlySet + totals.both)}</strong> {setText}.
        The difference is {number.format(Math.abs(totals.onlyClear - totals.onlySet))} perfect runs, {rank}.
      </p>
      <div className="table-scroll" role="region" aria-label={heading} tabIndex={0}>
        <table className="article-table">
          <caption>Runs reaching 100% held-out accuracy within 1,000 updates</caption>
          <thead>
            <tr>
              <th scope="col">Depth</th><th scope="col">Pairs</th>
              <th scope="col">{clear}</th><th scope="col">{set}</th>
            </tr>
          </thead>
          <tbody>
            {byDepth.map(({ depth, pairs, onlyClear, onlySet, both }) => (
              <tr key={depth}>
                <th scope="row">{depth}</th><td>{number.format(pairs)}</td>
                <td>{number.format(onlyClear + both)}</td><td>{number.format(onlySet + both)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Only the run {clearText} reached 100% in {number.format(totals.onlyClear)} pairs, only the run{" "}
        {setText} reached it in {number.format(totals.onlySet)} pairs, and both did in {number.format(totals.both)}.
      </p>
    </>
  );
}
