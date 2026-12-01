import { useState } from "react";
import { summarizeEmbeddingMode, sweepDepths } from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";
import { TrainingCurves } from "./TrainingCurves.tsx";

const epsilon = 1e-5;
const format = new Intl.NumberFormat("en");

function ResidualBudget() {
  const [rms, setRms] = useState(1);
  const [depth, setDepth] = useState<SweepDepth>(128);
  const multiplier = 1 / Math.sqrt(2 * depth);
  const scaled = multiplier * rms;
  const normalizedRms = (size: number) => size / Math.sqrt(size * size + epsilon);
  const writes = [
    { label: "Scaling only", value: scaled },
    { label: "RMSNorm → scale", value: multiplier * normalizedRms(rms) },
    { label: "Scale → RMSNorm", value: normalizedRms(scaled) },
  ];

  return (
    <figure className="analysis-figure">
      <figcaption>What reaches the residual addition?</figcaption>
      <div className="analysis-controls">
        <label className="analysis-slider">RMS leaving Down · {rms.toFixed(2)}
          <input type="range" min="0" max="8" step=".01" value={rms} onChange={(event) => setRms(Number(event.target.value))} />
        </label>
        <label>Depth <select value={depth} onChange={(event) => setDepth(sweepDepths[event.target.selectedIndex])}>
          {sweepDepths.map((value) => <option key={value}>{value}</option>)}
        </select></label>
      </div>
      <div className="analysis-bars">
        {writes.map(({ label, value }) => (
          <div className="analysis-bar" key={label}>
            <span>{label}</span><strong>{value.toFixed(4)}</strong>
            <div className="analysis-bar-track" aria-hidden="true"><div style={{ width: `${value * 100}%` }} /></div>
            <small>Depth × squared write RMS · {(depth * value * value).toFixed(3)}</small>
          </div>
        ))}
      </div>
      <p className="analysis-note">Fixed-write calculation with ε = 10⁻⁵ and a multiplier of {multiplier.toFixed(4)}. The bars all run from 0 to 1. The squared totals assume this write size in each block.</p>
    </figure>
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

export const normalizationFigures = {
  "residual-budget": ResidualBudget,
  "readout-scale": ReadoutScale,
  "embedding-outcomes": EmbeddingOutcomes,
  "training-curves": TrainingCurves,
};

export type NormalizationFigure = keyof typeof normalizationFigures;
