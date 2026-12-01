import { useState } from "react";
import {
  afterResidualGain, combinedInputNorm, compareMaskBit, downOutputNorm, embeddingNormBits, ffnInputNorm, finalStateNorm,
  logitsNorm, noResidualGain, postAdditionNorm, postReluNorm, preReluNorm, reportedSeeds, residualNormOrders, skipNorm,
  summarizeResidualNormOrder, sweepDepths,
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

function NormToggleResults({ change, site, cells, keep = "off", note }: {
  change: string;
  site: string;
  cells: readonly MaskComparisonCell[];
  keep?: "off" | "on";
  note?: string;
}) {
  const { pairs, onlyClear: onlyOff, onlySet: onlyOn, both } = sumMaskComparisons(cells);
  const wins = cells.filter(({ onlyClear, onlySet }) => keep === "on" ? onlySet > onlyClear : onlyClear > onlySet).length;
  const remainingMasks = pairs / runsPerMask;

  return (
    <>
      <p>
        Does {site} RMSNorm help training? Start with the remaining {format.format(2 * pairs / runsPerMask)} masks.
        Match the runs at each depth and seed so that {change}.
      </p>
      <p>
        With the norm off, <strong>{format.format(onlyOff + both)} of {format.format(pairs)}</strong> runs reached 100%.
        With it on, <strong>{format.format(onlyOn + both)} of {format.format(pairs)}</strong> did.
        Turning it {keep} produced more perfect runs in {wins} of {cells.length} seed and depth settings.
      </p>
      <MaskComparisonTable cells={cells} label={`${site} RMSNorm results by depth`} clearLabel="RMSNorm off" setLabel="RMSNorm on" />
      {note && <p>{note}</p>}
      <p>
        {onlyOff > 0 && <>In {format.format(onlyOff)} matched pairs, only the run with the norm off reached 100%.</>}
        {onlyOn > 0
          ? <> In {format.format(onlyOn)} pairs, only the run with it on reached 100%, and both runs reached it in {format.format(both)} pairs.</>
          : <> All {format.format(both)} runs that reached 100% with the norm on have a successful match with it off.</>}
      </p>
      <p>
        Keep this RMSNorm {keep}. That takes us to <strong>{format.format(remainingMasks)} {remainingMasks === 1 ? "mask" : "masks"}</strong> and{" "}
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
      <NormToggleResults change={`only bit ${skipNorm} changes`} site="skip-path" cells={cells} />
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
      <NormToggleResults change={`only bit ${postAdditionNorm} changes`} site="post-addition" cells={cells} />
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
      <NormToggleResults change={`only bit ${logitsNorm} changes`} site="logit" cells={cells} />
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
      <NormToggleResults change={`only bit ${finalStateNorm} changes`} site="final-state" cells={cells} />
    </>
  );
}

function EmbeddingReadout() {
  const [multiplier, setMultiplier] = useState(1);
  const coordinate = 2 * multiplier;
  const [a, b] = [[coordinate, coordinate], [1, 0]].map(([x, y]) => {
    const rms = Math.hypot(x, y) / Math.sqrt(2);
    const divisor = Math.sqrt(rms * rms + epsilon);
    const score = 2 * x;
    return { rms, normalizedRms: rms / divisor, score, normalizedScore: score / divisor };
  });
  const measurements = [
    { label: "Input · E[a] RMS", raw: a.rms, normalized: a.normalizedRms },
    { label: "Input · J E[b] RMS", raw: b.rms, normalized: b.normalizedRms },
    { label: "Readout · score for a", raw: a.score, normalized: a.normalizedScore },
    { label: "Readout · score for b", raw: b.score, normalized: b.normalizedScore },
  ];
  const winner = (scoreA: number, scoreB: number) => {
    if (scoreA === scoreB) return "Tie";
    return scoreA > scoreB ? "a" : "b";
  };

  return (
    <figure className="analysis-figure">
      <figcaption>One embedding table, two uses</figcaption>
      <label className="analysis-slider">E[a] multiplier · {multiplier.toFixed(2)}×
        <input type="range" min=".25" max="4" step=".05" value={multiplier} onChange={(event) => setMultiplier(Number(event.target.value))} />
      </label>
      <p className="analysis-note">
        The raw rows are <strong>E[a] = ({coordinate.toFixed(2)}, {coordinate.toFixed(2)})</strong> and E[b] = (1, 0).
        The example uses the same final state h = (2, 0) in both columns.
      </p>
      <table className="article-table readout-table" aria-label="Operand RMS and readout scores with embedding RMSNorm">
        <thead>
          <tr>
            <th scope="col">Measurement</th>
            <th scope="col">RMSNorm off</th>
            <th scope="col">RMSNorm on</th>
          </tr>
        </thead>
        <tbody>
          {measurements.map(({ label, raw, normalized }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{raw.toFixed(4)}</td>
              <td>{normalized.toFixed(4)}</td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">Winning class</th>
            <td><strong>{winner(a.score, b.score)}</strong></td>
            <td><strong>{winner(a.normalizedScore, b.normalizedScore)}</strong></td>
          </tr>
        </tfoot>
      </table>
      <p className="analysis-note">
        In the readout, E[b] points in the same direction as h. With the row sizes nearly equal, b gets the larger dot product.
      </p>
    </figure>
  );
}

function EmbeddingOutcomes() {
  const cells = compareMaskBit(embeddingNormBits, {
    on: downOutputNorm, off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm | logitsNorm | finalStateNorm,
  });
  return (
    <>
      <EmbeddingReadout />
      <NormToggleResults
        change="bits 1, 2, and 128 change together"
        site="embedding"
        cells={cells}
        keep="on"
        note="Most of the advantage comes from depths 32 and 64. At depth 128, the counts are close and the better setting depends on the seed."
      />
    </>
  );
}

function OperandSumFigure() {
  const [angle, setAngle] = useState(0);
  const sumRms = Math.sqrt(2 + 2 * Math.cos(angle * Math.PI / 180));
  const inputs = [
    { label: "Sum · RMSNorm off", value: sumRms },
    { label: "Sum · RMSNorm on", value: normalizedRms(sumRms) },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>RMS entering the first block</figcaption>
      <label className="analysis-slider">Angle between the operand reads · {angle}°
        <input type="range" min="0" max="180" step="1" value={angle} onChange={(event) => setAngle(Number(event.target.value))} />
      </label>
      <RmsBars values={inputs} maximum={2} />
      <p className="residual-rms-explanation">
        With the norm on, the stack receives an input near RMS 1 over most angles. Near 180°, the two reads almost cancel.
        At exactly 180°, both settings send a zero vector into the stack.
      </p>
      <p className="analysis-note">
        The angle is between E[a] and the rotated read J E[b]. Both operand reads have RMS 1 in the example.
        The bars share an RMS range from 0 to 2.
      </p>
    </figure>
  );
}

function OperandSumOutcomes() {
  const cells = compareMaskBit(combinedInputNorm, {
    on: downOutputNorm | embeddingNormBits,
    off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm | logitsNorm | finalStateNorm,
  });
  return (
    <>
      <OperandSumFigure />
      <NormToggleResults
        change={`only bit ${combinedInputNorm} changes`}
        site="operand-sum"
        cells={cells}
        note="Depth 32 slightly favors normalizing the sum. The advantage of leaving the norm off comes from depths 64 and 128."
      />
    </>
  );
}

function PreReluFigure() {
  const [multiplier, setMultiplier] = useState(1);
  const input = [2 * multiplier, -multiplier];
  const inputRms = Math.hypot(...input) / Math.sqrt(2);
  const divisor = Math.sqrt(inputRms * inputRms + epsilon);
  const scale = 1 / Math.sqrt(2 * exampleDepth);
  const columns = [1, divisor].map((factor) => {
    const before = input.map((value) => value / factor);
    const after = before.map((value) => Math.max(value, 0));
    const afterRms = Math.hypot(...after) / Math.sqrt(2);
    return { before, after, updateRms: scale * normalizedRms(afterRms) };
  });
  const formatVector = (vector: readonly number[]) => `(${vector.map((value) => value.toFixed(2)).join(", ")})`;
  const stages = [
    { label: "ReLU input", values: columns.map(({ before }) => formatVector(before)) },
    { label: "ReLU output", values: columns.map(({ after }) => formatVector(after)) },
    { label: "Update RMS at addition", values: columns.map(({ updateRms }) => updateRms.toFixed(4)) },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>From ReLU to the residual addition</figcaption>
      <label className="analysis-slider">Up output multiplier · {multiplier.toFixed(2)}×
        <input type="range" min=".01" max="4" step=".01" value={multiplier} onChange={(event) => setMultiplier(Number(event.target.value))} />
      </label>
      <table className="article-table readout-table" aria-label="ReLU inputs, outputs, and residual update RMS">
        <thead>
          <tr>
            <th scope="col">Stage</th>
            <th scope="col">RMSNorm off</th>
            <th scope="col">RMSNorm on</th>
          </tr>
        </thead>
        <tbody>
          {stages.map(({ label, values }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {values.map((value, column) => <td key={column}>{value}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="residual-rms-explanation">
        The two columns differ in the size of the ReLU output. The later RMSNorm brings both update sizes close together.
      </p>
      <p className="analysis-note">
        The example uses ReLU, an identity Down, then RMSNorm and scale at depth {exampleDepth}.
        Try a very small Up output to see where ε matters.
      </p>
    </figure>
  );
}

function PreReluOutcomes() {
  const cells = compareMaskBit(preReluNorm, {
    on: downOutputNorm | embeddingNormBits,
    off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm | logitsNorm | finalStateNorm | combinedInputNorm,
  });
  return (
    <>
      <PreReluFigure />
      <NormToggleResults
        change={`only bit ${preReluNorm} changes`}
        site="pre-ReLU"
        cells={cells}
        note="Each choice leads in three depth and seed settings, and three are tied. The overall count favors leaving the norm off."
      />
    </>
  );
}

function FfnInputFigure() {
  const [incomingRms, setIncomingRms] = useState(2);
  const ffnInputs = [incomingRms, normalizedRms(incomingRms)];
  const scale = 1 / Math.sqrt(2 * exampleDepth);
  const stages = [
    { label: "Input to Up", values: ffnInputs },
    { label: "Skip at addition", values: [incomingRms, incomingRms] },
    { label: "Update at addition", values: ffnInputs.map((rms) => scale * normalizedRms(Math.SQRT2 * rms)) },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>RMS along the two paths</figcaption>
      <label className="analysis-slider">Incoming state RMS · {incomingRms.toFixed(2)}
        <input type="range" min=".01" max="4" step=".01" value={incomingRms} onChange={(event) => setIncomingRms(Number(event.target.value))} />
      </label>
      <table className="article-table readout-table" aria-label="Skip and FFN RMS with input normalization">
        <thead>
          <tr>
            <th scope="col">Location</th>
            <th scope="col">RMSNorm off</th>
            <th scope="col">RMSNorm on</th>
          </tr>
        </thead>
        <tbody>
          {stages.map(({ label, values }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {values.map((value, column) => <td key={column}>{value.toFixed(4)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="residual-rms-explanation">
        The first row shows the change entering the FFN. By the time the update reaches the addition, the RMSNorm
        after Down has brought its size close to the same value in both columns.
      </p>
      <p className="analysis-note">
        The example starts with the vector (r, −r), where r is the incoming RMS. Up doubles the first coordinate,
        followed by ReLU, an identity Down, then RMSNorm and scale at depth {exampleDepth}.
      </p>
    </figure>
  );
}

function FfnInputOutcomes() {
  const fixedOn = downOutputNorm | embeddingNormBits;
  const cells = compareMaskBit(ffnInputNorm, {
    on: fixedOn,
    off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm | logitsNorm | finalStateNorm
      | combinedInputNorm | preReluNorm,
  });
  return (
    <>
      <FfnInputFigure />
      <NormToggleResults change={`only bit ${ffnInputNorm} changes`} site="FFN-input" cells={cells} />
      <p>The two masks, {fixedOn} and {fixedOn | postReluNorm}, differ only in RMSNorm after ReLU.</p>
    </>
  );
}

function PostReluFigure() {
  const [secondUp, setSecondUp] = useState(-1);
  const activated = Math.max(secondUp, 0);
  const reluRms = Math.hypot(2, activated) / Math.sqrt(2);
  const divisor = Math.sqrt(reluRms * reluRms + epsilon);
  const scale = 1 / Math.sqrt(2 * exampleDepth);
  const columns = [1, divisor].map((factor) => {
    const x = 2 / factor;
    const y = activated / factor;
    const downRms = Math.hypot(x + y, x - y) / Math.sqrt(2);
    return { input: `(${x.toFixed(2)}, ${y.toFixed(2)})`, downRms, updateRms: scale * normalizedRms(downRms) };
  });
  const stages = [
    { label: "Input to Down", values: columns.map(({ input }) => input) },
    { label: "Down output RMS", values: columns.map(({ downRms }) => downRms.toFixed(4)) },
    { label: "Update RMS at addition", values: columns.map(({ updateRms }) => updateRms.toFixed(4)) },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>From the ReLU output to the residual update</figcaption>
      <label className="analysis-slider">Second Up coordinate · {secondUp.toFixed(2)}
        <input type="range" min="-2" max="4" step=".05" value={secondUp} onChange={(event) => setSecondUp(Number(event.target.value))} />
      </label>
      <p className="analysis-note">
        ReLU yields <strong>(2.00, {activated.toFixed(2)})</strong>. RMSNorm at this site divides both coordinates by{" "}
        <strong>{divisor.toFixed(4)}</strong>.
      </p>
      <table className="article-table readout-table" aria-label="FFN activations and update RMS with RMSNorm after ReLU">
        <thead>
          <tr>
            <th scope="col">Stage</th>
            <th scope="col">RMSNorm off</th>
            <th scope="col">RMSNorm on</th>
          </tr>
        </thead>
        <tbody>
          {stages.map(({ label, values }) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {values.map((value, column) => <td key={column}>{value}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="residual-rms-explanation">
        When the second coordinate starts contributing to RMS, the first coordinate entering Down falls in the normalized column.
        The later RMSNorm brings the update sizes close together.
      </p>
      <p className="analysis-note">
        For this example Down maps (u, v) to (u + v, u − v). The output of Down is then normalized and scaled at depth {exampleDepth}.
      </p>
    </figure>
  );
}

function PostReluOutcomes() {
  const fixedOn = downOutputNorm | embeddingNormBits;
  const selectedMask = fixedOn | postReluNorm;
  const cells = compareMaskBit(postReluNorm, {
    on: fixedOn,
    off: afterResidualGain | noResidualGain | skipNorm | postAdditionNorm | logitsNorm | finalStateNorm
      | combinedInputNorm | preReluNorm | ffnInputNorm,
  });
  return (
    <>
      <PostReluFigure />
      <NormToggleResults
        change={`only bit ${postReluNorm} changes between masks ${fixedOn} and ${selectedMask}`}
        site="post-ReLU"
        cells={cells}
        keep="on"
        note="The two additional successes come from seed 17 at depths 32 and 128. At depth 128 and seed 23, both runs fall short of 100%. Their peaks are 4,651 of 4,656 for mask 643 and 2,309 of 4,656 for mask 675."
      />
      <p>
        Mask <strong>{selectedMask}</strong> normalizes the three embedding reads. In each block it normalizes the ReLU
        output and the Down output, then scales the update by 1/√(2L) before adding it to the incoming state.
      </p>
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
  "operand-sum-outcomes": OperandSumOutcomes,
  "pre-relu-outcomes": PreReluOutcomes,
  "ffn-input-outcomes": FfnInputOutcomes,
  "post-relu-outcomes": PostReluOutcomes,
};

export type NormalizationFigure = keyof typeof normalizationFigures;
