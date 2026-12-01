import { useState } from "react";
import {
  afterResidualGain, compareMaskBit, downOutputNorm, finalStateNorm, logitsNorm, noResidualGain,
  postAdditionNorm, reportedSeeds, residualNormOrders, skipNorm, summarizeEmbeddingMode, summarizeResidualNormOrder,
  sweepDepths,
} from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

const epsilon = 1e-5;
const format = new Intl.NumberFormat("en");
const percent = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 2 });
const runsPerMask = sweepDepths.length * reportedSeeds.length;

function normalizedRms(rms: number) {
  return rms / Math.sqrt(rms * rms + epsilon);
}

const exampleDownRms = 2;
const exampleDepth = 128;
const exampleUpdateRms = normalizedRms(exampleDownRms) / Math.sqrt(2 * exampleDepth);

function ResidualRmsFigure({ comparison }: { comparison: "scale" | "norm-order" }) {
  const [rms, setRms] = useState(2);
  const [depth, setDepth] = useState<SweepDepth>(128);
  const multiplier = 1 / Math.sqrt(2 * depth);
  const scaled = multiplier * rms;
  const showScale = comparison === "scale";
  const normalized = normalizedRms(rms);
  const normalizedThenScaled = multiplier * normalized;
  const renormalized = normalizedRms(normalizedThenScaled);
  const writes = showScale
    ? [
      { label: "With scale", firstStage: normalized, atAddition: normalizedThenScaled, highlightAddition: true },
      { label: "Without scale", firstStage: normalized, atAddition: normalized, highlightAddition: false },
    ]
    : residualNormOrders.map(({ bits, label }) => {
      const firstStage = bits & downOutputNorm ? normalizedThenScaled : scaled;
      const atAddition = bits & afterResidualGain ? normalizedRms(firstStage) : firstStage;
      const highlightAddition = bits === (downOutputNorm | afterResidualGain);
      return { label, firstStage, atAddition, highlightAddition };
    });

  return (
    <figure className="analysis-figure">
      <figcaption>{showScale ? "What does scale do to the update?" : "What happens between scale and the addition?"}</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS leaving Down · {rms.toFixed(2)}
          <input type="range" min="0" max="8" step=".01" value={rms} onChange={(event) => setRms(Number(event.target.value))} />
        </label>
        <label>Depth <select value={depth} onChange={(event) => setDepth(sweepDepths[event.target.selectedIndex])}>
          {sweepDepths.map((value) => <option key={value} value={value}>{value}</option>)}
        </select></label>
      </div>
      <table className="article-table residual-rms-table" aria-label="Update RMS through the residual branch">
        <thead>
          <tr>
            <th scope="col">{showScale ? "Residual scaling" : "RMSNorm placement"}</th>
            <th scope="col">{showScale ? "After RMSNorm" : "After scale"}</th>
            <th scope="col">At addition</th>
          </tr>
        </thead>
        <tbody>
          {writes.map(({ label, firstStage, atAddition, highlightAddition }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {[firstStage, atAddition].map((value, column) => (
                <td key={column} className={highlightAddition && column === 1 ? "residual-rms-highlighted" : undefined}>
                  <strong>{value.toFixed(4)}</strong>
                  <div className="analysis-bar-track" aria-hidden="true"><div style={{ width: `${100 * value}%` }} /></div>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {showScale ? (
        <p className="residual-rms-explanation">
          Scale multiplies the update RMS by <strong>{multiplier.toFixed(4)}</strong>.
          Quadrupling the depth halves the multiplier.
        </p>
      ) : (
        <p className="residual-rms-explanation">
          <strong>Before scale only</strong> and <strong>Both</strong> reach the same RMS just after scale.
          {normalizedThenScaled === 0 ? " A zero update stays at zero." : (
            <> In <strong>Both</strong>, the second RMSNorm reverses most of the shrinkage from scale. It raises the
              RMS from {normalizedThenScaled.toFixed(4)} to <strong>{renormalized.toFixed(4)}</strong>, which is{" "}
              <strong>{(renormalized / normalizedThenScaled).toFixed(1)}×</strong> the RMS of the before-only update at the addition.</>
          )}
        </p>
      )}
      <p className="analysis-note">
        {showScale
          ? "This example uses RMSNorm before scale, with ε = 10⁻⁵."
          : "The calculation keeps scale on and uses the same Down output in all four rows, with ε = 10⁻⁵."}
        {" "}All bars use the same RMS range, from 0 to 1.
      </p>
    </figure>
  );
}

function ResidualNormOrder() {
  const { orders, onlyBefore, onlyNeither, onlyWithoutSecond, onlyWithSecond } = summarizeResidualNormOrder();
  const runCount = orders.reduce((total, order) => total + order.runs, 0);
  const beforeOnlyRuns = orders.find((order) => order.bits === downOutputNorm)?.runs ?? 0;

  return (
    <>
      <ResidualRmsFigure comparison="norm-order" />
      <p>
        Start with <strong>{format.format(runCount / runsPerMask)} masks</strong> and {format.format(runCount)} runs.
        Which setting of the two RMSNorm switches should we carry forward? They are bits {downOutputNorm} and{" "}
        {afterResidualGain} in the graph. Each row covers the same other normalization settings, depths, and seeds,
        with scale both on and off.
      </p>
      <div className="table-scroll" role="region" aria-label="RMSNorm placement results" tabIndex={0}>
        <table className="article-table">
          <caption>Runs reaching 100% held-out accuracy within 1,000 updates</caption>
          <thead>
            <tr>
              <th scope="col">RMSNorm placement</th>
              <th scope="col">Reached 100%</th>
              <th scope="col">Share</th>
            </tr>
          </thead>
          <tbody>
            {orders.map(({ bits, label, runs, reached100 }) => (
              <tr key={bits}>
                <th scope="row">{label}</th>
                <td>{format.format(reached100)} / {format.format(runs)}</td>
                <td>{runs > 0 ? percent.format(reached100 / runs) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Start with RMSNorm before scale. Match runs by depth, seed, and all other switches, including scale.
        Then flip only the second RMSNorm.
        In <strong>{format.format(onlyWithoutSecond)}</strong> matched pairs, only the run with the second norm off reached 100%.
        In <strong>{format.format(onlyWithSecond)}</strong> pairs, only the run with it on reached 100%.
        The diagram shows how this switch changes the size of a fixed update. During training, that update can vary across layers and examples.
      </p>
      <p>
        With the after-scale norm off, we can compare pairs that differ only in the before-scale switch.
        In <strong>{format.format(onlyBefore)}</strong> pairs, only the run with that norm reached 100%.
        In <strong>{format.format(onlyNeither)}</strong> pairs, only the run without it did.
      </p>
      <p>
        Keep the most successful placement, RMSNorm before scale only. That leaves{" "}
        <strong>{format.format(beforeOnlyRuns / runsPerMask)} masks</strong> and {format.format(beforeOnlyRuns)} runs.
        The remaining masks include both scale settings.
      </p>
    </>
  );
}

function ReadoutScale() {
  const [scale, setScale] = useState(1);
  const scores = [2 * scale, scale, 0];
  const meanSquare = scores.reduce((sum, score) => sum + score * score, 0) / scores.length;
  const rmsDivisor = Math.sqrt(meanSquare + epsilon);
  const probabilities = [1, rmsDivisor].map((divisor) => {
    const weights = scores.map((score) => Math.exp((score - scores[0]) / divisor));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return weights.map((weight) => weight / total);
  });
  const classes = ["A · predicted", "B · correct", "C"];

  return (
    <figure className="analysis-figure">
      <figcaption>Same predicted class, different loss</figcaption>
      <label className="analysis-slider">Score multiplier · {scale.toFixed(2)}×
        <input type="range" min=".25" max="4" step=".05" value={scale} onChange={(event) => setScale(Number(event.target.value))} />
      </label>
      <p className="analysis-note">
        The raw scores are <strong>{scores.map((score) => score.toFixed(2)).join(", ")}</strong>.
        RMSNorm divides all three by <strong>{rmsDivisor.toFixed(3)}</strong>.
      </p>
      <table className="article-table readout-table" aria-label="Softmax probabilities and loss">
        <thead>
          <tr>
            <th scope="col">Class</th>
            <th scope="col">RMSNorm off</th>
            <th scope="col">RMSNorm on</th>
          </tr>
        </thead>
        <tbody>
          {classes.map((label, index) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {probabilities.map((setting, column) => (
                <td key={column}>
                  <strong>{percent.format(setting[index])}</strong>
                  <div className="analysis-bar-track" aria-hidden="true"><div style={{ width: `${100 * setting[index]}%` }} /></div>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">Loss on B</th>
            {probabilities.map((setting, column) => <td key={column}>{(-Math.log(setting[1])).toFixed(3)}</td>)}
          </tr>
        </tfoot>
      </table>
      <p className="analysis-note">Both columns predict A. The loss is −log p(B), the negative logarithm of the probability assigned to the correct class.</p>
    </figure>
  );
}

const embeddingModes = [
  { normalized: false, label: "Raw rows" },
  { normalized: true, label: "RMSNorm on all rows" },
] as const;

function EmbeddingOutcomes() {
  return (
    <div className="table-scroll" role="region" aria-label="Embedding normalization sweep results" tabIndex={0}>
      <table className="article-table">
        <caption>Embedding normalization sweep · seed 11 · cap 1,000 updates</caption>
        <thead>
          <tr>
            <th scope="col">Depth</th>
            <th scope="col">Embedding mode</th>
            <th scope="col">Completed</th>
            <th scope="col">≥99%</th>
            <th scope="col">100%</th>
            <th scope="col">Fastest to 100%</th>
          </tr>
        </thead>
        <tbody>
          {sweepDepths.flatMap((depth) => embeddingModes.map(({ normalized, label }) => {
            const { completed, reached99, reached100, fastest } = summarizeEmbeddingMode(depth, 11, normalized);
            return (
              <tr key={`${depth}/${label}`}>
                <th scope="row">{depth}</th>
                <td>{label}</td>
                <td>{format.format(completed)} / 2,048</td>
                <td>{completed ? format.format(reached99) : "—"}</td>
                <td>{completed ? format.format(reached100) : "—"}</td>
                <td>{fastest ? `${fastest.masks.join(", ")} · ${format.format(fastest.step)} updates` : "—"}</td>
              </tr>
            );
          }))}
        </tbody>
      </table>
    </div>
  );
}

type MaskComparisonCell = ReturnType<typeof compareMaskBit>[number];

function sumMaskComparisons(cells: readonly MaskComparisonCell[]) {
  const totals = { pairs: 0, onlyClear: 0, onlySet: 0, both: 0 };
  for (const cell of cells) {
    totals.pairs += cell.pairs;
    totals.onlyClear += cell.onlyClear;
    totals.onlySet += cell.onlySet;
    totals.both += cell.both;
  }
  return totals;
}

function MaskComparisonTable({ cells, label, clearLabel, setLabel }: {
  cells: readonly MaskComparisonCell[];
  label: string;
  clearLabel: string;
  setLabel: string;
}) {
  return (
    <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
      <table className="article-table">
        <caption>Runs reaching 100% held-out accuracy within 1,000 updates</caption>
        <thead>
          <tr>
            <th scope="col">Depth</th>
            <th scope="col">{clearLabel}</th>
            <th scope="col">{setLabel}</th>
          </tr>
        </thead>
        <tbody>
          {sweepDepths.map((depth) => {
            const { onlyClear, onlySet, both } = sumMaskComparisons(cells.filter((cell) => cell.depth === depth));
            return (
              <tr key={depth}>
                <th scope="row">{depth}</th>
                <td>{format.format(onlyClear + both)}</td>
                <td>{format.format(onlySet + both)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function ScaleOutcomes() {
  const cells = compareMaskBit(noResidualGain, { on: downOutputNorm, off: afterResidualGain });
  const { pairs, onlyClear: onlyScaled, onlySet: onlyUnscaled, both } = sumMaskComparisons(cells);
  const scaled = onlyScaled + both;
  const unscaled = onlyUnscaled + both;
  const wins = cells.filter((cell) => cell.onlyClear > cell.onlySet).length;

  return (
    <>
      <ResidualRmsFigure comparison="scale" />
      <p>
        How often does each setting reach 100%? Pair up the masks that kept RMSNorm before scale only.
        Each pair uses the same normalization sites, depth, and seed. Flip the scale switch and check whether the
        run gets all 4,656 held-out equations right within 1,000 updates.
      </p>
      <p>
        Across all depths, <strong>{format.format(scaled)} of {format.format(pairs)}</strong> runs
        with scale reached 100%, compared with <strong>{format.format(unscaled)} of {format.format(pairs)}</strong> without scale.
        {unscaled > 0 && <> That is {(scaled / unscaled).toFixed(1)} times as often with scale.</>}
        {" "}Scaling produced more perfect runs in {wins} of {cells.length} seed and depth settings.
      </p>
      <MaskComparisonTable cells={cells} label="Residual scaling results by depth" clearLabel="With scale" setLabel="Without scale" />
      <p>
        In {format.format(onlyScaled)} matched pairs, only the scaled run reached 100%.
        Only the unscaled run reached it in {format.format(onlyUnscaled)} pairs, and both reached it in {format.format(both)}.
      </p>
      <p>
        Keep scale on. That leaves <strong>{format.format(pairs / runsPerMask)} masks</strong> and{" "}
        {format.format(pairs)} runs. The next switch sits on the other input to the residual addition.
      </p>
    </>
  );
}

function RmsBars({ values, maximum }: { values: readonly { label: string; value: number }[]; maximum: number }) {
  return (
    <div className="analysis-bars">
      {values.map(({ label, value }) => (
        <div className="analysis-bar" key={label}>
          <span>{label}</span><strong>{value.toFixed(4)}</strong>
          <div className="analysis-bar-track" aria-hidden="true"><div style={{ width: `${100 * value / maximum}%` }} /></div>
        </div>
      ))}
    </div>
  );
}

function SkipRmsFigure() {
  const [skipRms, setSkipRms] = useState(2);
  const normalizedSkip = normalizedRms(skipRms);
  const barMax = Math.max(1, skipRms);
  const inputs = [
    { label: "Skip path · RMSNorm off", value: skipRms },
    { label: "Skip path · RMSNorm on", value: normalizedSkip },
    { label: "Update path", value: exampleUpdateRms },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>RMS entering the residual addition</figcaption>
      <label className="analysis-slider">Incoming state RMS · {skipRms.toFixed(2)}
        <input type="range" min=".25" max="4" step=".01" value={skipRms} onChange={(event) => setSkipRms(Number(event.target.value))} />
      </label>
      <RmsBars values={inputs} maximum={barMax} />
      <p className="residual-rms-explanation">
        The update RMS is <strong>{percent.format(exampleUpdateRms / skipRms)}</strong> of the skip RMS with the skip norm off
        and <strong>{percent.format(exampleUpdateRms / normalizedSkip)}</strong> with it on.
      </p>
      <p className="analysis-note">
        The update uses a fixed Down output RMS of {exampleDownRms} at depth {exampleDepth}. All bars use the same RMS range,
        from 0 to {format.format(barMax)}.
      </p>
    </figure>
  );
}

function PostAdditionRmsFigure() {
  const [skipRms, setSkipRms] = useState(2);
  const [cosine, setCosine] = useState(1);
  const sumRms = Math.sqrt(skipRms ** 2 + exampleUpdateRms ** 2 + 2 * skipRms * exampleUpdateRms * cosine);
  const barMax = Math.max(1, skipRms, sumRms);
  const states = [
    { label: "Incoming state", value: skipRms },
    { label: "After addition · RMSNorm off", value: sumRms },
    { label: "After addition · RMSNorm on", value: normalizedRms(sumRms) },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>RMS passed to the next block</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">Incoming state RMS · {skipRms.toFixed(2)}
          <input type="range" min=".25" max="4" step=".01" value={skipRms} onChange={(event) => setSkipRms(Number(event.target.value))} />
        </label>
        <label>Update direction
          <select value={cosine} onChange={(event) => setCosine(Number(event.target.value))}>
            <option value={1}>Same direction</option>
            <option value={0}>Perpendicular</option>
            <option value={-1}>Opposite direction</option>
          </select>
        </label>
      </div>
      <RmsBars values={states} maximum={barMax} />
      <p className="residual-rms-explanation">
        RMSNorm after addition multiplies every coordinate of the sum by <strong>{(1 / Math.sqrt(sumRms ** 2 + epsilon)).toFixed(4)}</strong>.
      </p>
      <p className="analysis-note">
        At depth {exampleDepth}, the update has RMS {exampleUpdateRms.toFixed(4)}. Its direction is relative to the incoming state.
        All bars use the same RMS range, from 0 to {barMax.toFixed(4)}.
      </p>
    </figure>
  );
}

function NormToggleResults({ bit, site, cells }: {
  bit: number;
  site: string;
  cells: readonly MaskComparisonCell[];
}) {
  const { pairs, onlyClear: onlyOff, onlySet: onlyOn, both } = sumMaskComparisons(cells);
  const wins = cells.filter((cell) => cell.onlyClear > cell.onlySet).length;

  return (
    <>
      <p>
        Does {site} RMSNorm help training? Start with the remaining {format.format(2 * pairs / runsPerMask)} masks.
        Match the runs at each depth and seed so that only bit {bit} changes.
      </p>
      <p>
        With the norm off, <strong>{format.format(onlyOff + both)} of {format.format(pairs)}</strong> runs reached 100%.
        With it on, <strong>{format.format(onlyOn + both)} of {format.format(pairs)}</strong> did.
        Turning it off produced more perfect runs in {wins} of {cells.length} seed and depth settings.
      </p>
      <MaskComparisonTable cells={cells} label={`${site} RMSNorm results by depth`} clearLabel="RMSNorm off" setLabel="RMSNorm on" />
      <p>
        In {format.format(onlyOff)} matched pairs, only the run with the norm off reached 100%.
        In {format.format(onlyOn)} pairs, only the run with it on reached 100%, and both runs reached it in {format.format(both)} pairs.
      </p>
      <p>
        Leave this norm off. That takes us to <strong>{format.format(pairs / runsPerMask)} masks</strong> and{" "}
        {format.format(pairs)} runs.
      </p>
    </>
  );
}

function SkipNormOutcomes() {
  const cells = compareMaskBit(skipNorm, { on: downOutputNorm, off: afterResidualGain | noResidualGain });
  return (
    <>
      <SkipRmsFigure />
      <NormToggleResults bit={skipNorm} site="skip-path" cells={cells} />
    </>
  );
}

function PostAdditionOutcomes() {
  const cells = compareMaskBit(postAdditionNorm, {
    on: downOutputNorm, off: afterResidualGain | noResidualGain | skipNorm,
  });
  return (
    <>
      <PostAdditionRmsFigure />
      <NormToggleResults bit={postAdditionNorm} site="post-addition" cells={cells} />
    </>
  );
}

function LogitsNormOutcomes() {
  const cells = compareMaskBit(logitsNorm, {
    on: downOutputNorm, off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm,
  });
  return (
    <>
      <ReadoutScale />
      <NormToggleResults bit={logitsNorm} site="logit" cells={cells} />
    </>
  );
}

function FinalStateReadout() {
  const [multiplier, setMultiplier] = useState(1);
  const [x, y] = [2 * multiplier, 0];
  const rms = Math.hypot(x, y) / Math.sqrt(2);
  const divisor = Math.sqrt(rms * rms + epsilon);
  const measurements = [
    { label: "Final state RMS", value: rms },
    { label: "Class A score", value: 2 * x },
    { label: "Class B score", value: x + y },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>From the final state to class scores</figcaption>
      <label className="analysis-slider">Final state multiplier · {multiplier.toFixed(2)}×
        <input type="range" min=".25" max="4" step=".05" value={multiplier} onChange={(event) => setMultiplier(Number(event.target.value))} />
      </label>
      <p className="analysis-note">
        The final state is <strong>h = ({x.toFixed(2)}, {y})</strong>.
        RMSNorm divides both coordinates by <strong>{divisor.toFixed(4)}</strong>.
      </p>
      <table className="article-table readout-table" aria-label="Final state RMS and class scores">
        <thead>
          <tr>
            <th scope="col">Readout</th>
            <th scope="col">RMSNorm off</th>
            <th scope="col">RMSNorm on</th>
          </tr>
        </thead>
        <tbody>
          {measurements.map(({ label, value }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{value.toFixed(4)}</td>
              <td>{(value / divisor).toFixed(4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="analysis-note">
        Both columns predict A. As h grows, the scores grow in the first column and stay nearly constant in the second.
      </p>
    </figure>
  );
}

function FinalStateOutcomes() {
  const cells = compareMaskBit(finalStateNorm, {
    on: downOutputNorm, off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm | logitsNorm,
  });
  return (
    <>
      <FinalStateReadout />
      <NormToggleResults bit={finalStateNorm} site="final-state" cells={cells} />
    </>
  );
}

export const normalizationFigures = {
  "residual-norm-order": ResidualNormOrder,
  "embedding-outcomes": EmbeddingOutcomes,
  "scale-outcomes": ScaleOutcomes,
  "skip-norm-outcomes": SkipNormOutcomes,
  "post-addition-outcomes": PostAdditionOutcomes,
  "logits-norm-outcomes": LogitsNormOutcomes,
  "final-state-outcomes": FinalStateOutcomes,
};

export type NormalizationFigure = keyof typeof normalizationFigures;
