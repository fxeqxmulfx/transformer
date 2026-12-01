import { useState } from "react";
import { comparePostDownPairs, pairedOutcomes } from "./normalization-data.ts";
import type { LogitNorm } from "./normalization-data.ts";
import { TrainingCurves } from "./TrainingCurves.tsx";

const epsilon = 1e-5;

function ResidualBudget() {
  const [rms, setRms] = useState(1);
  const [depth, setDepth] = useState(256);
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
        <label>Depth <select value={depth} onChange={(event) => setDepth(Number(event.target.value))}>
          {[128, 256, 512].map((value) => <option key={value}>{value}</option>)}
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

const subsets = [
  { value: "all", label: "All pairs" },
  { value: "off", label: "Logit norm off" },
  { value: "on", label: "Logit norm on" },
] as const;
const outcomeColors = ["#cad4ca", "#8967a8", "#368366", "#a3cb9e"];

function PairedOutcomes() {
  const [subset, setSubset] = useState<LogitNorm>("all");
  const outcomes = comparePostDownPairs(subset);
  const total = outcomes ? Object.values(outcomes.count).reduce((sum, count) => sum + count, 0) + outcomes.missing : 0;

  return (
    <figure className="analysis-figure">
      <figcaption>Pairs that differ only at the output of Down</figcaption>
      <div className="analysis-controls" role="group" aria-label="Control for logit normalization">
        {subsets.map(({ value, label }) => (
          <button type="button" key={value} aria-pressed={subset === value} onClick={() => setSubset(value)}>{label}</button>
        ))}
      </div>
      {outcomes && (
        <div className="analysis-stacked" aria-hidden="true">
          {pairedOutcomes.map((label, index) => (
            <span key={label} style={{ width: `${100 * outcomes.count[label] / total}%`, backgroundColor: outcomeColors[index] }} />
          ))}
        </div>
      )}
      <div className="analysis-series">
        {pairedOutcomes.map((label, index) => (
          <div key={label} className="analysis-series-row">
            <strong><i style={{ backgroundColor: outcomeColors[index] }} />{label}</strong>
            <small>{outcomes ? outcomes.count[label] : "inf"}</small>
          </div>
        ))}
      </div>
      <p className="analysis-note">Perfect held-out score by update 10,000 · depth 256 · FFN width 64 · seed 11{outcomes?.missing ? " · Missing pairs inf" : ""}</p>
    </figure>
  );
}

export const normalizationFigures = {
  "residual-budget": ResidualBudget,
  "readout-scale": ReadoutScale,
  "paired-outcomes": PairedOutcomes,
  "training-curves": TrainingCurves,
};

export type NormalizationFigure = keyof typeof normalizationFigures;
