import { useState } from "react";
import {
  afterResidualGain, compareScaleWithBeforeNorm, downOutputNorm, reportedSeeds, residualNormOrders,
  summarizeEmbeddingMode, summarizeResidualNormOrder, sweepDepths,
} from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

const epsilon = 1e-5;
const format = new Intl.NumberFormat("en");
const percent = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 2 });
const runsPerMask = sweepDepths.length * reportedSeeds.length;

function ResidualRmsFigure({ comparison }: { comparison: "scale" | "norm-order" }) {
  const [rms, setRms] = useState(2);
  const [depth, setDepth] = useState<SweepDepth>(128);
  const multiplier = 1 / Math.sqrt(2 * depth);
  const scaled = multiplier * rms;
  const showScale = comparison === "scale";
  const normalizedRms = (size: number) => size / Math.sqrt(size * size + epsilon);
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
  const exponentials = scores.map((value) => Math.exp(value - scores[0]));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  const probabilities = exponentials.map((value) => value / total);

  return (
    <figure className="analysis-figure">
      <figcaption>Same predicted class, different loss</figcaption>
      <label className="analysis-slider">Score multiplier · {scale.toFixed(2)}×
        <input type="range" min=".25" max="4" step=".05" value={scale} onChange={(event) => setScale(Number(event.target.value))} />
      </label>
      <div className="analysis-bars">
        {probabilities.map((probability, index) => (
          <div className="analysis-bar" key={index}>
            <span>{["A", "B · correct answer", "C"][index]} · score {scores[index].toFixed(2)}</span>
            <strong>{(probability * 100).toFixed(1)}%</strong>
            <div className="analysis-bar-track" aria-hidden="true"><div style={{ width: `${probability * 100}%` }} /></div>
          </div>
        ))}
      </div>
      <p className="analysis-note">Predicted class A · loss on class B {(-Math.log(probabilities[1])).toFixed(3)}</p>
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

type ScaleCounts = ReturnType<typeof compareScaleWithBeforeNorm>;

function sumScaleCounts(cells: readonly ScaleCounts[]) {
  const totals = { pairs: 0, onlyScaled: 0, onlyUnscaled: 0, both: 0 };
  for (const cell of cells) {
    totals.pairs += cell.pairs;
    totals.onlyScaled += cell.onlyScaled;
    totals.onlyUnscaled += cell.onlyUnscaled;
    totals.both += cell.both;
  }
  return totals;
}

function ScaleOutcomes() {
  const cells = sweepDepths.flatMap((depth) => reportedSeeds.map((seed) => ({
    depth, ...compareScaleWithBeforeNorm(depth, seed),
  })));
  const total = sumScaleCounts(cells);
  const scaled = total.onlyScaled + total.both;
  const unscaled = total.onlyUnscaled + total.both;
  const wins = cells.filter((cell) => cell.onlyScaled > cell.onlyUnscaled).length;

  return (
    <>
      <ResidualRmsFigure comparison="scale" />
      <p>
        How often does each setting reach 100%? Pair up the masks that kept RMSNorm before scale only.
        Each pair uses the same normalization sites, depth, and seed. Flip the scale switch and check whether the
        run gets all 4,656 held-out equations right within 1,000 updates.
      </p>
      <p>
        Across all depths, <strong>{format.format(scaled)} of {format.format(total.pairs)}</strong> runs
        with scale reached 100%, compared with <strong>{format.format(unscaled)} of {format.format(total.pairs)}</strong> without scale.
        {unscaled > 0 && <> That is {(scaled / unscaled).toFixed(1)} times as often with scale.</>}
        {" "}Scaling produced more perfect runs in {wins} of {cells.length} seed and depth settings.
      </p>
      <div className="table-scroll" role="region" aria-label="Residual scaling results by depth" tabIndex={0}>
        <table className="article-table">
          <caption>Runs reaching 100% held-out accuracy within 1,000 updates</caption>
          <thead>
            <tr>
              <th scope="col">Depth</th>
              <th scope="col">With scale</th>
              <th scope="col">Without scale</th>
            </tr>
          </thead>
          <tbody>
            {sweepDepths.map((depth) => {
              const { onlyScaled, onlyUnscaled, both } = sumScaleCounts(cells.filter((cell) => cell.depth === depth));
              return (
                <tr key={depth}>
                  <th scope="row">{depth}</th>
                  <td>{format.format(onlyScaled + both)}</td>
                  <td>{format.format(onlyUnscaled + both)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        In {format.format(total.onlyScaled)} matched pairs, only the scaled run reached 100%.
        Only the unscaled run reached it in {format.format(total.onlyUnscaled)} pairs, and both reached it in {format.format(total.both)}.
      </p>
      <p>
        Keep scale on. That leaves <strong>{format.format(total.pairs / runsPerMask)} masks</strong> and{" "}
        {format.format(total.pairs)} runs to compare as we turn to the other switches in the graph.
      </p>
    </>
  );
}

export const normalizationFigures = {
  "residual-norm-order": ResidualNormOrder,
  "readout-scale": ReadoutScale,
  "embedding-outcomes": EmbeddingOutcomes,
  "scale-outcomes": ScaleOutcomes,
};

export type NormalizationFigure = keyof typeof normalizationFigures;
