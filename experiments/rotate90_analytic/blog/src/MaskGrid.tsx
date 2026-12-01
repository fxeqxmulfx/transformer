import { useState } from "react";
import type { ReactNode } from "react";
import { embeddingNormBits, heldOutCount, maskResult, reportedSeeds, sweepCap, sweepDepths } from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

// Mask bits and sweep axes are defined in src/sweep.rs and src/sweep/depth.rs.
const width = 32;
const classCount = 97;
const format = new Intl.NumberFormat("en");
const ffnInputNorm = 4;
const finalStateNorm = 64;
const downOutputNorm = 512;
const postAdditionNorm = 1024;
const combinedInputNorm = 2048;
const noResidualGain = 16384;
const preservedByPreset = embeddingNormBits | noResidualGain;
const blockLayouts = [
  { name: "Pre-Norm", bits: ffnInputNorm },
  { name: "Post-Norm", bits: postAdditionNorm },
  { name: "Peri-Norm", bits: ffnInputNorm | downOutputNorm },
] as const;
const stackNorms = [
  { name: "Block", bits: 0 },
  { name: "+ final", bits: finalStateNorm },
  { name: "+ input + final", bits: combinedInputNorm | finalStateNorm },
] as const;

function Operation({ children, dimensions }: { children: ReactNode; dimensions: string }) {
  return (
    <div className="mask-node mask-operation">
      <span>{children}</span><small className="mask-dimensions">{dimensions}</small>
    </div>
  );
}

function GraphPair({ split = false, children }: { split?: boolean; children: ReactNode }) {
  return <div className={split ? "mask-fork mask-fork-split" : "mask-fork"}>{children}</div>;
}

function ModelGraph({ bits, depth, toggle, setDepth }: {
  bits: number;
  depth: SweepDepth;
  toggle: (bit: number) => void;
  setDepth: (depth: SweepDepth) => void;
}) {
  const channels = `${width} channels`;
  const projection = `${width} → ${width}`;
  const normalizeEmbeddings = Boolean(bits & embeddingNormBits);
  const embedding = (index: string) => normalizeEmbeddings ? `RMSNorm(E[${index}])` : `E[${index}]`;
  const norm = (bit: number, label: string) => (
    <button className="mask-node mask-norm" type="button" aria-pressed={Boolean(bits & bit)} onClick={() => toggle(bit)}>
      <span>RMSNorm <small>{label}</small></span>
      <span className="mask-node-control"><code>{bit}</code><i aria-hidden="true" /></span>
    </button>
  );

  return (
    <div className="mask-graph" role="group" aria-label="Model data flow">
      <section className="mask-stage" aria-label="Model input">
        <div className="mask-stage-head">
          <h3>Model input</h3>
          <div className="mask-choices">
            <button type="button" aria-pressed={normalizeEmbeddings} onClick={() => toggle(embeddingNormBits)}>
              Normalize all embedding rows
            </button>
          </div>
        </div>
        <GraphPair>
          <div className="mask-lane">
            <Operation dimensions={channels}>Numerator {embedding("a")}</Operation>
          </div>
          <div className="mask-lane">
            <Operation dimensions={channels}>Denominator {embedding("b")}</Operation>
            <Operation dimensions={channels}>Rotate by J</Operation>
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation dimensions={channels}>Add operands</Operation>
          {norm(combinedInputNorm, "Combined input")}
        </div>
      </section>
      <section className="mask-stage" aria-label={`Residual block, repeated ${depth} times`}>
        <div className="mask-stage-head">
          <h3>Residual block</h3>
          <div className="mask-choices" role="group" aria-label="Depth in layers">
            <span aria-hidden="true">×</span>
            {sweepDepths.map((layers) => (
              <button key={layers} type="button" aria-pressed={depth === layers} onClick={() => setDepth(layers)}>
                {layers}
              </button>
            ))}
          </div>
        </div>
        <GraphPair split>
          <div className="mask-lane">
            {norm(ffnInputNorm, "FFN input")}
            <Operation dimensions={projection}>Up projection</Operation>
            {norm(16, "Before ReLU")}
            <Operation dimensions={channels}>ReLU</Operation>
            {norm(32, "After ReLU")}
            <Operation dimensions={projection}>Down projection</Operation>
            {norm(downOutputNorm, "After Down, before scaling")}
            <button className="mask-node mask-norm mask-gain" type="button" aria-pressed={!(bits & noResidualGain)} onClick={() => toggle(noResidualGain)}>
              <span>Scale by 1/√(2 × {depth})<small className="mask-dimensions">{channels}</small></span>
              <span className="mask-node-control"><i aria-hidden="true" /></span>
            </button>
            {norm(8192, "After residual scaling")}
          </div>
          <div className="mask-lane">
            {norm(8, `Skip before addition · ${width}`)}
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation dimensions={channels}>Residual addition</Operation>
          {norm(postAdditionNorm, "After residual addition")}
        </div>
      </section>
      <section className="mask-stage" aria-label="Readout">
        <div className="mask-stage-head"><h3>Readout</h3></div>
        <GraphPair>
          <div className="mask-lane">
            <Operation dimensions={channels}>Final state</Operation>
            {norm(finalStateNorm, "Final hidden state")}
          </div>
          <div className="mask-lane">
            <Operation dimensions={`${classCount} × ${width}`}>Class embeddings {embedding("q")}</Operation>
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation dimensions={`${classCount} logits`}>Dot product</Operation>
          {norm(256, "Logits")}
          <Operation dimensions={`One class, 0–${classCount - 1}`}>Argmax</Operation>
        </div>
      </section>
    </div>
  );
}

function NormPresets({ bits, select }: { bits: number; select: (bits: number) => void }) {
  return (
    <table className="mask-presets">
      <caption>RMSNorm presets</caption>
      <thead>
        <tr>
          <th scope="col">Layout</th>
          {stackNorms.map((stack) => <th key={stack.name} scope="col">{stack.name}</th>)}
        </tr>
      </thead>
      <tbody>
        {blockLayouts.map((layout) => (
          <tr key={layout.name}>
            <th scope="row">{layout.name}</th>
            {stackNorms.map((stack) => {
              const preset = (bits & preservedByPreset) | layout.bits | stack.bits;
              return (
                <td key={stack.name}>
                  <button
                    type="button"
                    aria-label={`${layout.name} ${stack.name}, mask ${preset}`}
                    aria-pressed={bits === preset}
                    onClick={() => select(preset)}
                  >
                    {preset}
                  </button>
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function MaskResults({ depth, mask }: { depth: SweepDepth; mask: number }) {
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
              <strong>{result ? firstPerfect === undefined ? "inf" : format.format(firstPerfect) : "—"}</strong>
              {result ? (
                <small>
                  Peak {format.format(result.peakCorrect)}/{format.format(heldOutCount)}<br />
                  Cap {format.format(sweepCap)}
                  {result.nonfiniteAt !== undefined && <><br />Nonfinite at {format.format(result.nonfiniteAt)}</>}
                </small>
              ) : <small>No recorded run</small>}
            </li>
          );
        })}
      </ul>
      <p><code>inf</code> means the run ended without a perfect score.</p>
    </div>
  );
}

function TrainingSetup() {
  return (
    <details className="mask-training">
      <summary>AdamW Fast · He normal</summary>
      <dl>
        <dt>Optimizer</dt>
        <dd>Peak LR 0.1 · β₁ 0.9 · β₂ 0.98 · ε 10⁻⁸</dd>
        <dd>Weight decay 10⁻⁴ for embeddings and FFN</dd>
        <dd>10 linear warmup updates, then constant LR</dd>
        <dt>Initialization</dt>
        <dd>He normal on the tied embedding table and all FFN projections. Variance 2/fan-in, with fan-in 32 for embeddings.</dd>
      </dl>
    </details>
  );
}

export function MaskGrid() {
  const [depth, setDepth] = useState<SweepDepth>(128);
  const [bits, setBits] = useState(852);
  const weights = 2 * width * width;
  const toggle = (bit: number) => setBits((previous) => previous ^ bit);

  return (
    <>
      <TrainingSetup />
      <div className="mask-grid" role="region" aria-label="Projected normalization grid">
        <div className="mask-selection">
          <output className="mask-id">
            <span>Mask ID</span><strong>{bits}</strong>
            <small>
              {depth} layers · ReLU<br />
              FFN {width} (×1) · {format.format(weights)} weights per layer
              {Boolean(bits & noResidualGain) && <><br />Residual scaling off</>}
            </small>
          </output>
          <NormPresets bits={bits} select={setBits} />
          <MaskResults depth={depth} mask={bits} />
        </div>
        <ModelGraph
          bits={bits}
          depth={depth}
          toggle={toggle}
          setDepth={setDepth}
        />
      </div>
    </>
  );
}
