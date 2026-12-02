import { useStore } from "zustand";
import type { ResidualComparisonKind } from "./core.ts";
import type { Store } from "./store.ts";
import {
  afterResidualGain, combinedInputNorm, compareMaskBit, downOutputNorm, embeddingNormBits, ffnInputNorm,
  finalStateNorm, logitsNorm, noResidualGain, postAdditionNorm, postReluNorm, skipNorm, sweepDepths,
} from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

const number = new Intl.NumberFormat("en");
const maximumRms = 4;
const epsilon = 1e-5;

interface ValueControl {
  value: number;
  onChange: (value: number) => void;
}

function normalizedRms(rms: number) {
  return rms / Math.sqrt(rms ** 2 + epsilon);
}

function normalizeCoordinate(value: number) {
  return value / Math.sqrt(epsilon + value ** 2 / 32);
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
              {[input, output].map((value, column) => {
                const rounded = value.toFixed(4);
                return (
                  <td key={column} className={column === 1 ? "residual-rms-highlighted" : undefined}>
                    <strong>{Number(rounded) === value ? rounded : `≈ ${rounded}`}</strong>
                    <div className="analysis-bar-track" aria-hidden="true">
                      <div style={{ width: `${100 * value / maximumRms}%` }} />
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="analysis-note">All bars use the same RMS range, from 0 to {maximumRms}.</p>
    </>
  );
}

function ScaledUpdate({ value: rms, onChange, store }: ValueControl & { store: Store }) {
  const depth = useStore(store, (state) => state.comparisonDepths.scale);
  const gain = 1 / Math.sqrt(2 * depth);

  return (
    <figure className="analysis-figure">
      <figcaption>How much does the multiplier shrink the update?</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS entering scale · {rms.toFixed(2)}
          <input type="range" min="0" max={maximumRms} step=".01" value={rms}
            onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
        </label>
        <DepthControl depth={depth}
          onChange={(depth) => store.send({ type: "set-comparison-depth", kind: "scale", depth })} />
      </div>
      <UpdateSizeTable input={rms} rows={[["With scale", gain * rms], ["Without scale", rms]]}
        outputLabel="RMS after multiplier" />
    </figure>
  );
}

const additionOperands = {
  write: {
    caption: "How large is the update at the addition?",
    input: "RMS entering post-scale RMSNorm",
    output: "RMS at addition",
  },
  skip: {
    caption: "How large is the skip at the addition?",
    input: "Incoming state RMS",
    output: "Skip RMS at addition",
  },
  sum: {
    caption: "What RMS does the next block receive?",
    input: "Residual sum RMS",
    output: "State RMS after addition",
  },
};

function NormalizedAdditionOperand({ operand, value: rms, onChange }: ValueControl & {
  operand: keyof typeof additionOperands;
}) {
  const { caption, input, output } = additionOperands[operand];
  return (
    <figure className="analysis-figure">
      <figcaption>{caption}</figcaption>
      <label className="analysis-slider">{input} · {rms.toFixed(3)}
        <input type="range" min="0" max={maximumRms} step=".001" value={rms}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <UpdateSizeTable input={rms} rows={[["RMSNorm off", rms], ["RMSNorm on", normalizedRms(rms)]]}
        outputLabel={output} />
      {operand === "skip" && <p className="analysis-note">The FFN write has RMS 0.25 in both cases.</p>}
    </figure>
  );
}

function NormalizedDownOutput({ value: rms, onChange, store }: ValueControl & { store: Store }) {
  const depth = useStore(store, (state) => state.comparisonDepths.beforeScale);
  const gain = 1 / Math.sqrt(2 * depth);
  return (
    <figure className="analysis-figure">
      <figcaption>How large is the update just after scale?</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS leaving Down · {rms.toFixed(2)}
          <input type="range" min="0" max={maximumRms} step=".01" value={rms}
            onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
        </label>
        <DepthControl depth={depth}
          onChange={(depth) => store.send({ type: "set-comparison-depth", kind: "beforeScale", depth })} />
      </div>
      <UpdateSizeTable input={rms} rows={[["RMSNorm off", gain * rms], ["RMSNorm on", gain * normalizedRms(rms)]]}
        outputLabel="RMS after scale" />
    </figure>
  );
}

function classProbabilities(scores: readonly number[]) {
  const peak = Math.max(...scores);
  const weights = scores.map((score) => Math.exp(score - peak));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return weights.map((weight) => weight / total);
}

function LogitComparisonTable({ raw, normalized, label, visibleClasses = raw.length }: {
  raw: readonly number[];
  normalized: readonly number[];
  label: string;
  visibleClasses?: number;
}) {
  const probability = classProbabilities(raw);
  const normalizedProbability = classProbabilities(normalized);
  const topScores = [raw, normalized].map((scores) => {
    const max = Math.max(...scores);
    const tied = scores.filter((score) => score === max).length > 1;
    return { max, label: tied ? "Tied for first" : "Winner" };
  });

  return (
    <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
      <table className="article-table">
        <caption>Winner labels use unrounded logits</caption>
        <thead>
          <tr>
            <th scope="col">Answer</th><th scope="col">Raw logit</th><th scope="col">Normalized logit</th>
            <th scope="col">Probability off</th><th scope="col">Probability on</th>
          </tr>
        </thead>
        <tbody>
          {raw.slice(0, visibleClasses).map((score, i) => (
            <tr key={i}>
              <th scope="row">{i === 0 ? "0 (target)" : i}</th>
              {[score, normalized[i]].map((value, column) => (
                <td key={column}>
                  {value.toFixed(3)}
                  {value === topScores[column].max && <small className="logit-winner">{topScores[column].label}</small>}
                </td>
              ))}
              <td>{(100 * probability[i]).toFixed(2)}%</td>
              <td>{(100 * normalizedProbability[i]).toFixed(2)}%</td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row" colSpan={3}>Target cross-entropy</th>
            <td>{(-Math.log(probability[0])).toFixed(4)}</td>
            <td>{(-Math.log(normalizedProbability[0])).toFixed(4)}</td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

function NormalizedLogits({ value: multiplier, onChange }: ValueControl) {
  const raw = [2 * multiplier, multiplier, 0];
  const meanSquare = raw.reduce((sum, score) => sum + score ** 2, 0) / raw.length;
  const divisor = Math.sqrt(meanSquare + epsilon);

  return (
    <figure className="analysis-figure">
      <figcaption>How does logit RMSNorm change three answer probabilities?</figcaption>
      <label className="analysis-slider">Raw score multiplier · {multiplier.toFixed(2)}
        <input type="range" min="0" max="4" step=".05" value={multiplier}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <p className="analysis-note">RMSNorm divisor · {divisor.toFixed(4)}</p>
      <LogitComparisonTable raw={raw} normalized={raw.map((score) => score / divisor)}
        label="Three-class softmax comparison" />
    </figure>
  );
}

function NormalizedFinalState({ value: second, onChange }: ValueControl) {
  const raw = [2, 1, 0];
  const divisor = Math.sqrt((4 + second ** 2) / 2 + epsilon);

  return (
    <figure className="analysis-figure">
      <figcaption>Can a hidden coordinate change the logits without entering a class dot product?</figcaption>
      <label className="analysis-slider">Final state (2, {second.toFixed(2)})
        <input type="range" min="0" max="4" step=".05" value={second}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <p className="analysis-note">
        Final-state RMSNorm divisor · {divisor.toFixed(4)}. Logit RMSNorm is off in this example.
      </p>
      <LogitComparisonTable raw={raw} normalized={raw.map((score) => score / divisor)}
        label="Final-state RMSNorm readout comparison" />
    </figure>
  );
}

function NormalizedEmbeddingRows({ value: second, onChange }: ValueControl) {
  const numeratorDivisor = Math.sqrt(2 + epsilon);
  const candidateDivisor = Math.sqrt((9 + second ** 2) / 2 + epsilon);
  const hiddenFirst = 2 / numeratorDivisor;
  const otherLogits = Array<number>(94).fill(0);
  const raw = [4, 0, 6, ...otherLogits];
  const normalized = [hiddenFirst ** 2, 0, hiddenFirst * 3 / candidateDivisor, ...otherLogits];

  return (
    <figure className="analysis-figure">
      <figcaption>Can normalizing the rows change the winner?</figcaption>
      <label className="analysis-slider">Candidate row E[2] · (3, {second.toFixed(2)})
        <input type="range" min="0" max="5" step=".05" value={second}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <p className="analysis-note">The operand rows are E[0] = (2, 0) and E[1] = (0, 0). Softmax includes all 97 classes. Classes 3–96 have zero logits and each has the same probability as class 1.</p>
      <LogitComparisonTable raw={raw} normalized={normalized} visibleClasses={3}
        label="Embedding-row RMSNorm with 97-class softmax" />
    </figure>
  );
}

function TwoClassLogits({ off, on, label }: {
  off: readonly [number, number];
  on: readonly [number, number];
  label: string;
}) {
  return (
    <table className="article-table" aria-label={label}>
      <thead>
        <tr><th scope="col">Class</th><th scope="col">Logit with RMSNorm off</th><th scope="col">Logit with RMSNorm on</th></tr>
      </thead>
      <tbody>
        {[0, 2].map((answer, index) => (
          <tr key={answer}>
            <th scope="row">{answer}</th><td>{off[index].toFixed(3)}</td><td>{on[index].toFixed(3)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function NormalizedFfnInput({ value: downWeight, onChange }: ValueControl) {
  const divisor = Math.sqrt(4 / 32 + epsilon);
  const secondScore = 4 * downWeight;

  return (
    <figure className="analysis-figure">
      <figcaption>Can moving the second coordinate change the winner?</figcaption>
      <label className="analysis-slider">Down weight to the second coordinate · {downWeight.toFixed(2)}
        <input type="range" min="0" max="1.5" step=".05" value={downWeight}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <TwoClassLogits off={[4, secondScore]} on={[4, secondScore / divisor]}
        label="FFN-input RMSNorm readout comparison" />
    </figure>
  );
}

function NormalizedOperandSum({ value: amplitude, onChange }: ValueControl) {
  const scores = (input: number): readonly [number, number] =>
    [amplitude * input, amplitude * normalizeCoordinate(input) / 8];

  return (
    <figure className="analysis-figure">
      <figcaption>Which class wins when the starting state is normalized?</figcaption>
      <label className="analysis-slider">Amplitude of rows 0 and 2 · {amplitude.toFixed(2)}
        <input type="range" min="0.05" max="1.5" step=".05" value={amplitude}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <TwoClassLogits off={scores(amplitude)} on={scores(normalizeCoordinate(amplitude))}
        label="Operand-sum RMSNorm readout comparison" />
    </figure>
  );
}

function NormalizedAfterRelu({ value: downWeight, onChange }: ValueControl) {
  const off = normalizeCoordinate(downWeight / 2) / 16;
  const on = normalizeCoordinate(downWeight * normalizeCoordinate(0.5)) / 16;

  return (
    <figure className="analysis-figure">
      <figcaption>Which class wins with the activation RMSNorm on?</figcaption>
      <label className="analysis-slider">Down weight · {downWeight.toFixed(3)}
        <input type="range" min="0" max="0.04" step=".001" value={downWeight}
          onChange={(event) => onChange(event.currentTarget.valueAsNumber)} />
      </label>
      <TwoClassLogits off={[0.25, off]} on={[0.25, on]} label="Post-ReLU RMSNorm readout comparison" />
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
    Figure: (control: ValueControl) => <NormalizedAdditionOperand operand="write" {...control} />,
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
    Figure: (control: ValueControl) => <NormalizedAdditionOperand operand="skip" {...control} />,
    heading: "Skip RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the fourth-largest gap among the switches",
  },
  afterAddition: {
    ...fullSweep(postAdditionNorm),
    Figure: (control: ValueControl) => <NormalizedAdditionOperand operand="sum" {...control} />,
    heading: "Post-addition RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the fifth-largest gap among the switches",
  },
  logits: {
    ...fullSweep(logitsNorm),
    Figure: NormalizedLogits,
    heading: "Logit RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the sixth-largest gap among the switches",
  },
  finalState: {
    ...fullSweep(finalStateNorm),
    Figure: NormalizedFinalState,
    heading: "Final-state RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the seventh-largest gap among the switches",
  },
  embeddingRows: {
    ...fullSweep(embeddingNormBits),
    Figure: NormalizedEmbeddingRows,
    heading: "Embedding-row RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the eighth-largest gap among the switches",
  },
  ffnInput: {
    ...fullSweep(ffnInputNorm),
    Figure: NormalizedFfnInput,
    heading: "FFN-input RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the ninth-largest gap among the switches",
  },
  operandSum: {
    ...fullSweep(combinedInputNorm),
    Figure: NormalizedOperandSum,
    heading: "Operand-sum RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: undefined,
  },
  afterRelu: {
    ...fullSweep(postReluNorm),
    Figure: NormalizedAfterRelu,
    heading: "Post-ReLU RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: undefined,
  },
};

export function ResidualComparison({ kind, store }: { kind: ResidualComparisonKind; store: Store }) {
  const value = useStore(store, (state) => state.comparisonValues[kind]);
  const { Figure, heading, byDepth, totals, clear, set, clearText, setText, rank } = comparisons[kind];

  return (
    <>
      <Figure value={value} store={store}
        onChange={(value) => store.send({ type: "set-comparison-value", kind, value })} />
      <p>
        Across {number.format(totals.pairs)} pairs in the full width-32 ReLU sweep,{" "}
        <strong>{number.format(totals.onlyClear + totals.both)}</strong> runs {clearText} reached 100%, compared with{" "}
        <strong>{number.format(totals.onlySet + totals.both)}</strong> {setText}.
        The difference is {number.format(Math.abs(totals.onlyClear - totals.onlySet))} perfect runs{rank ? `, ${rank}` : ""}.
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
