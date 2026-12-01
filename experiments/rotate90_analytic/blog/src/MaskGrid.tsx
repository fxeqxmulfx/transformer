import { useState } from "react";
import type { ReactNode } from "react";
import { heldOutCount, maskResult, reportedSeeds } from "./mask-results.ts";

// Mask bits and sweep axes are defined in src/sweep.rs and src/sweep/depth.rs.
const depths = [128, 256, 512] as const;
const residualWidth = 32;
const pointwiseWidth = 128;
const gatedWidth = 96;
const activations = [
  { name: "ReLU", bit: 0 },
  { name: "SiLU", bit: 4096 },
  { name: "SwiGLU", bit: null },
] as const;
type Depth = (typeof depths)[number];
type Activation = (typeof activations)[number];
const format = new Intl.NumberFormat("en");
const ffnInputNorm = 4;
const finalStateNorm = 64;
const downOutputNorm = 512;
const postAdditionNorm = 1024;
const combinedInputNorm = 2048;
const periBlockNorm = ffnInputNorm | downOutputNorm;
const periFinalNorm = periBlockNorm | finalStateNorm;
const normPresets = [
  { name: "Pre-Norm", bits: ffnInputNorm },
  { name: "Post-Norm", bits: postAdditionNorm },
  { name: "Peri block", bits: periBlockNorm },
  { name: "Peri + final", bits: periFinalNorm },
  { name: "Peri + input + final", bits: periFinalNorm | combinedInputNorm },
] as const;

function Operation({ children }: { children: ReactNode }) {
  return <div className="mask-node mask-operation">{children}</div>;
}

function GraphPair({ split = false, children }: { split?: boolean; children: ReactNode }) {
  return <div className={split ? "mask-fork mask-fork-split" : "mask-fork"}>{children}</div>;
}

function ModelGraph({ bits, depth, activation, gainEnabled, toggle, setDepth, setActivation, toggleGain }: {
  bits: number;
  depth: Depth;
  activation: Activation;
  gainEnabled: boolean;
  toggle: (bit: number) => void;
  setDepth: (depth: Depth) => void;
  setActivation: (activation: Activation) => void;
  toggleGain: () => void;
}) {
  const gated = activation.name === "SwiGLU";
  const norm = (bit: number, label: string, switchedBits = bit) => (
    <button className="mask-node mask-norm" type="button" aria-pressed={Boolean(bits & bit)} onClick={() => toggle(switchedBits)}>
      <span>RMSNorm <small>{label}</small></span>
      <span className="mask-node-control"><code>{bit}</code><i aria-hidden="true" /></span>
    </button>
  );

  return (
    <div className="mask-graph" role="group" aria-label="Model data flow">
      <section className="mask-stage" aria-label="Model input">
        <div className="mask-stage-head"><h3>Model input</h3></div>
        <GraphPair>
          <div className="mask-lane">
            <Operation>Numerator E[a]</Operation>
            {norm(1, "Numerator embedding", 3)}
          </div>
          <div className="mask-lane">
            <Operation>Denominator E[b]</Operation>
            {norm(2, "Denominator embedding", 3)}
            <Operation>Rotate by J</Operation>
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation>Add operands</Operation>
          {norm(combinedInputNorm, "Combined input")}
        </div>
      </section>
      <section className="mask-stage" aria-label={`Residual block, repeated ${depth} times`}>
        <div className="mask-stage-head">
          <h3>Residual block</h3>
          <div className="mask-choices" role="group" aria-label="Depth in layers">
            <span aria-hidden="true">×</span>
            {depths.map((layers) => (
              <button key={layers} type="button" aria-pressed={depth === layers} onClick={() => setDepth(layers)}>
                {layers}
              </button>
            ))}
          </div>
        </div>
        <GraphPair split>
          <div className="mask-lane">
            {norm(ffnInputNorm, "FFN input")}
            {gated ? (
              <div className="mask-gates" role="group" aria-label="Gate and value projections">
                <GraphPair split>
                  <div className="mask-lane">
                    <Operation>Gate G</Operation>
                    {norm(16, "Gate output")}
                  </div>
                  <div className="mask-lane">
                    <Operation>Value U</Operation>
                    {norm(16, "Value output")}
                  </div>
                </GraphPair>
              </div>
            ) : (
              <>
                <Operation>Up projection</Operation>
                {norm(16, "Before activation")}
              </>
            )}
            <div className="mask-activations" role="group" aria-label="FFN activation">
              {activations.map((option) => (
                <button
                  className="mask-node"
                  key={option.name}
                  type="button"
                  aria-pressed={activation === option}
                  onClick={() => setActivation(option)}
                >
                  {option.name}
                </button>
              ))}
            </div>
            {gated && <Operation>SiLU(gate) × value</Operation>}
            {norm(32, gated ? "After gate × value" : "After activation")}
            <Operation>Down projection</Operation>
            {norm(downOutputNorm, "After Down, before scaling")}
            <button className="mask-node mask-norm mask-gain" type="button" aria-pressed={gainEnabled} onClick={toggleGain}>
              <span>Scale by 1/√(2 × {depth})</span>
              <span className="mask-node-control"><i aria-hidden="true" /></span>
            </button>
            {norm(8192, "After residual scaling")}
          </div>
          <div className="mask-lane">
            {norm(8, "Skip before addition")}
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation>Residual addition</Operation>
          {norm(postAdditionNorm, "After residual addition")}
        </div>
      </section>
      <section className="mask-stage" aria-label="Readout">
        <div className="mask-stage-head"><h3>Readout</h3></div>
        <GraphPair>
          <div className="mask-lane">
            <Operation>Final state</Operation>
            {norm(finalStateNorm, "Final hidden state")}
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

function MaskResults({ depth, width, mask }: { depth: number; width: number; mask: number | undefined }) {
  return (
    <div className="mask-results" aria-live="polite" aria-atomic="true">
      <h3>Updates to 100%</h3>
      <ul>
        {reportedSeeds.map((seed) => {
          const result = mask === undefined ? undefined : maskResult(depth, width, seed, mask);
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
  const [depth, setDepth] = useState<Depth>(256);
  const [activation, setActivation] = useState<Activation>(activations[0]);
  const [gainEnabled, setGainEnabled] = useState(true);
  const [bits, setBits] = useState(676);
  const gated = activation.bit === null;
  const width = gated ? gatedWidth : pointwiseWidth;
  const weights = (gated ? 3 : 2) * residualWidth * width;
  const mask = gated ? undefined : bits | activation.bit;
  const toggle = (bit: number) => setBits((previous) => previous ^ bit);

  return (
    <div className="mask-grid" role="region" aria-label="Projected normalization grid">
      <div className="mask-selection">
        <output className="mask-id">
          <span>{mask === undefined ? "RMSNorm mask" : "Mask ID"}</span><strong>{mask ?? bits}</strong>
          <small>
            {depth} layers · {activation.name}<br />
            FFN {width} (×{width / residualWidth}) · {format.format(weights)} weights per layer
            {!gainEnabled && <><br />Residual scaling off</>}
          </small>
        </output>
        <div className="mask-presets" role="group" aria-label="Normalization presets">
          {normPresets.map((preset) => (
            <button key={preset.name} type="button" aria-pressed={bits === preset.bits} onClick={() => setBits(preset.bits)}>
              {preset.name}
            </button>
          ))}
        </div>
        <MaskResults depth={depth} width={width} mask={gainEnabled ? mask : undefined} />
        <TrainingSetup />
      </div>
      <ModelGraph
        bits={bits}
        depth={depth}
        activation={activation}
        gainEnabled={gainEnabled}
        toggle={toggle}
        setDepth={setDepth}
        setActivation={setActivation}
        toggleGain={() => setGainEnabled((enabled) => !enabled)}
      />
    </div>
  );
}
