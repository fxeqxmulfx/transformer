import { useId, useState } from "react";
import type { ReactNode } from "react";
import { heldOutCount, maskResult, reportedSeeds } from "./mask-results.ts";

// Mask bits and sweep axes are defined in src/sweep.rs and src/sweep/depth.rs.
const depths = [128, 256, 512] as const;
const activations = [
  { name: "ReLU", bit: 0 },
  { name: "SiLU", bit: 4096 },
] as const;
const format = new Intl.NumberFormat("en");
const masksPerPair = 2 ** 11;
const totalConfigurations = masksPerPair * depths.length * activations.length;

function Operation({ children }: { children: ReactNode }) {
  return <div className="mask-node mask-operation">{children}</div>;
}

function GraphPair({ split = false, children }: { split?: boolean; children: ReactNode }) {
  return <div className={split ? "mask-fork mask-fork-split" : "mask-fork"}>{children}</div>;
}

function ModelGraph({ bits, depth, activation, toggle }: {
  bits: number;
  depth: number;
  activation: string;
  toggle: (bit: number) => void;
}) {
  const norm = (bit: number, label: string) => (
    <button className="mask-node mask-norm" type="button" aria-pressed={Boolean(bits & bit)} onClick={() => toggle(bit)}>
      <span>RMSNorm <small>{label}</small></span>
      <code>{bit}</code>
    </button>
  );
  const fixedNorm = (bit: number) => (
    <div className="mask-node mask-norm mask-fixed"><span>RMSNorm <small>Fixed off</small></span><code>{bit}</code></div>
  );

  return (
    <div className="mask-graph" role="group" aria-label="Model data flow">
      <section className="mask-stage" aria-label="Model input">
        <h3>Model input</h3>
        <GraphPair>
          <div className="mask-lane">
            <Operation>Numerator E[a]</Operation>
            {fixedNorm(1)}
          </div>
          <div className="mask-lane">
            <Operation>Denominator E[b]</Operation>
            {fixedNorm(2)}
            <Operation>Rotate by J</Operation>
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation>Add operands</Operation>
          {norm(2048, "Combined input")}
        </div>
      </section>
      <section className="mask-stage" aria-label={`Residual block, repeated ${depth} times`}>
        <h3>Residual block <span>× {depth}</span></h3>
        <GraphPair split>
          <div className="mask-lane">
            {norm(4, "FFN input")}
            <Operation>Up projection</Operation>
            {norm(16, "Before activation")}
            <Operation>{activation}</Operation>
            {norm(32, "After activation")}
            <Operation>Down projection</Operation>
            {norm(512, "After Down, before gain")}
            <Operation>Scale by 1/√(2 × {depth})</Operation>
            {norm(8192, "After residual gain")}
          </div>
          <div className="mask-lane">
            {norm(8, "Skip before addition")}
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation>Residual addition</Operation>
          {norm(1024, "After residual addition")}
        </div>
      </section>
      <section className="mask-stage" aria-label="Readout">
        <h3>Readout</h3>
        <GraphPair>
          <div className="mask-lane">
            <Operation>Final state</Operation>
            {norm(64, "Final hidden state")}
          </div>
          <div className="mask-lane">
            <Operation>Class embeddings E[q]</Operation>
            {norm(128, "Class embeddings")}
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation>Dot product</Operation>
          {norm(256, "Logits")}
          <Operation>Argmax</Operation>
        </div>
      </section>
    </div>
  );
}

function MaskResults({ depth, mask }: { depth: number; mask: number }) {
  return (
    <div className="mask-results" aria-live="polite" aria-atomic="true">
      <h3>Updates to 100%</h3>
      <ul>
        {reportedSeeds.map((seed) => {
          const result = maskResult(depth, seed, mask);
          const firstPerfect = result?.firstPerfect;
          return (
            <li key={seed}>
              <span>Seed {seed}</span>
              <strong>{firstPerfect === undefined ? "inf" : format.format(firstPerfect)}</strong>
              {result ? (
                <small>
                  Peak {format.format(result.peakCorrect)}/{format.format(heldOutCount)}<br />
                  {result.source} · cap {format.format(result.cap)}
                  {result.nonfiniteAt !== undefined && <><br />Nonfinite at {format.format(result.nonfiniteAt)}</>}
                </small>
              ) : <small>No recorded run</small>}
            </li>
          );
        })}
      </ul>
      <p><code>inf</code> means no recorded perfect score.</p>
    </div>
  );
}

export function MaskGrid() {
  const id = useId();
  const [depth, setDepth] = useState<(typeof depths)[number]>(256);
  const [activation, setActivation] = useState<(typeof activations)[number]>(activations[0]);
  const [bits, setBits] = useState(676);
  const mask = bits | activation.bit;
  const toggle = (bit: number) => setBits((previous) => previous ^ bit);

  return (
    <div className="mask-grid" role="region" aria-label="Projected normalization grid">
      <div className="mask-selection">
        <div className="mask-toolbar">
          <fieldset className="mask-axis">
            <legend>Depth</legend>
            {depths.map((layers) => (
              <label key={layers}>
                <input type="radio" name={`${id}-depth`} checked={depth === layers} onChange={() => setDepth(layers)} />
                <span>{layers}</span>
              </label>
            ))}
          </fieldset>
          <fieldset className="mask-axis">
            <legend>Activation</legend>
            {activations.map((option) => (
              <label key={option.name}>
                <input
                  type="radio"
                  name={`${id}-activation`}
                  checked={activation === option}
                  onChange={() => setActivation(option)}
                />
                <span>{option.name}{option.bit > 0 && <code>+{option.bit}</code>}</span>
              </label>
            ))}
          </fieldset>
          <output className="mask-id"><span>Mask ID</span><strong>{mask}</strong></output>
        </div>
        <MaskResults depth={depth} mask={mask} />
      </div>
      <ModelGraph bits={bits} depth={depth} activation={activation.name} toggle={toggle} />
      <p className="mask-summary">
        {format.format(masksPerPair)} masks per depth and activation · {format.format(totalConfigurations)} configurations · FFN width 64
      </p>
    </div>
  );
}
