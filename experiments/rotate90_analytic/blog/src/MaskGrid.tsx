import { useId } from "react";
import type { ReactNode } from "react";
import { useStore } from "zustand";
import { maskForLayout } from "./core.ts";
import type { Send } from "./core.ts";
import type { Store } from "./store.ts";
import {
  afterResidualGain, capriNormMask, combinedInputNorm, downOutputNorm, embeddingNormBits, ffnInputNorm, finalStateNorm, heldOutCount,
  logitsNorm, maskResult, noResidualGain, postAdditionNorm, postReluNorm, preReluNorm, reportedSeeds, skipNorm,
  sweepCap, sweepDepths,
} from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";

// Mask bits and sweep axes are defined in src/sweep.rs and src/sweep/depth.rs.
const width = 32;
const classCount = 97;
const format = new Intl.NumberFormat("en");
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

function GraphMaskId({ bits }: { bits: number }) {
  return <span className="mask-graph-id" aria-hidden="true">Mask ID <strong>{bits}</strong></span>;
}

function ModelGraph({ bits, depth, send }: {
  bits: number;
  depth: SweepDepth;
  send: Send;
}) {
  const scaleLabelId = useId();
  const channels = `${width} channels`;
  const projection = `${width} → ${width}`;
  const unitGain = Boolean(bits & noResidualGain);
  const norm = (bit: number, label: string, switchedBits = bit) => (
    <button
      className="mask-node mask-norm"
      type="button"
      aria-pressed={Boolean(bits & bit)}
      aria-description={switchedBits === embeddingNormBits ? "Toggles RMSNorm for all three embedding reads." : undefined}
      onClick={() => send({ type: "toggle-mask-bit", bits: switchedBits })}
    >
      <span>RMSNorm <small>{label}</small></span>
      <span className="mask-node-control"><code>{bit}</code><i aria-hidden="true" /></span>
      {[combinedInputNorm, postReluNorm, downOutputNorm, postAdditionNorm].includes(bit) && <GraphMaskId bits={bits} />}
    </button>
  );

  return (
    <div className="mask-graph" role="group" aria-label="Model data flow">
      <section className="mask-stage" aria-label="Model input">
        <div className="mask-stage-head">
          <h3>Model input</h3>
          <GraphMaskId bits={bits} />
        </div>
        <GraphPair>
          <div className="mask-lane">
            <Operation dimensions={channels}>Numerator E[a]</Operation>
            {norm(1, "Numerator embedding", embeddingNormBits)}
          </div>
          <div className="mask-lane">
            <Operation dimensions={channels}>Denominator E[b]</Operation>
            {norm(2, "Denominator embedding", embeddingNormBits)}
            <Operation dimensions={channels}>Rotate by J</Operation>
          </div>
        </GraphPair>
        <div className="mask-chain">
          <Operation dimensions={channels}>Add operands</Operation>
          {norm(combinedInputNorm, "Combined input")}
        </div>
      </section>
      <section className="mask-stage" aria-label={`Sequence of ${depth} residual blocks`}>
        <div className="mask-stage-head">
          <h3>Residual block</h3>
          <div className="mask-choices" role="group" aria-label="Depth in layers">
            <span aria-hidden="true">×</span>
            {sweepDepths.map((layers) => (
              <button key={layers} type="button" aria-pressed={depth === layers}
                onClick={() => send({ type: "set-mask-depth", depth: layers })}>
                {layers}
              </button>
            ))}
          </div>
        </div>
        <GraphPair split>
          <div className="mask-lane">
            {norm(ffnInputNorm, "FFN input")}
            <Operation dimensions={projection}>Up projection</Operation>
            {norm(preReluNorm, "Before ReLU")}
            <Operation dimensions={channels}>ReLU</Operation>
            {norm(postReluNorm, "After ReLU")}
            <Operation dimensions={projection}>Down projection</Operation>
            {norm(downOutputNorm, "After Down, before scaling")}
            <button className="mask-node mask-norm mask-gain" type="button"
              aria-labelledby={scaleLabelId} aria-pressed={!unitGain}
              onClick={() => send({ type: "toggle-mask-bit", bits: noResidualGain })}>
              <span>
                <span id={scaleLabelId}>Scale by 1/√(2 × {depth})</span>
                <small className="mask-dimensions">{channels}</small>
              </span>
              <span className="mask-node-control"><code>{noResidualGain} {unitGain ? "on" : "off"}</code><i aria-hidden="true" /></span>
              <GraphMaskId bits={bits} />
            </button>
            {norm(afterResidualGain, "After residual scaling")}
          </div>
          <div className="mask-lane">
            {norm(skipNorm, `Skip before addition · ${width}`)}
            <GraphMaskId bits={bits} />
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
            <Operation dimensions={`${classCount} × ${width}`}>Class embeddings E[q]</Operation>
            {norm(128, "Class embeddings", embeddingNormBits)}
          </div>
        </GraphPair>
        <div className="mask-chain">
          <GraphMaskId bits={bits} />
          <Operation dimensions={`${classCount} logits`}>Dot product</Operation>
          {norm(logitsNorm, "Logits")}
          <Operation dimensions={`One class, 0–${classCount - 1}`}>Argmax</Operation>
        </div>
      </section>
    </div>
  );
}

function NormPresets({ bits, send }: { bits: number; send: Send }) {
  return (
    <table className="mask-presets">
      <caption>
        <span>RMSNorm presets</span>
        <div className="mask-preset-controls">
          <button
            type="button"
            aria-pressed={(bits & embeddingNormBits) === embeddingNormBits}
            aria-description="Toggles RMSNorm for the numerator, denominator, and class embedding rows."
            onClick={() => send({ type: "toggle-mask-bit", bits: embeddingNormBits })}
          >
            Normalize E
          </button>
          <button
            type="button"
            aria-pressed={!(bits & noResidualGain)}
            aria-description="Toggles the depth-dependent residual gain."
            onClick={() => send({ type: "toggle-mask-bit", bits: noResidualGain })}
          >
            Scale
          </button>
        </div>
      </caption>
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
              const layoutBits = layout.bits | stack.bits;
              const preset = maskForLayout(bits, layoutBits);
              return (
                <td key={stack.name}>
                  <button
                    type="button"
                    aria-label={`${layout.name} ${stack.name}, mask ${preset}`}
                    aria-pressed={bits === preset}
                    onClick={() => send({ type: "select-mask-layout", layout: layoutBits })}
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

export function MaskGrid({ store }: { store: Store }) {
  const { bits, depth } = useStore(store, (state) => state.maskGrid);
  const { send } = store;
  const weights = 2 * width * width;

  return (
    <div className="mask-grid" role="region" aria-label="Projected normalization grid">
      <div className="mask-selection">
        <output className="mask-id">
          <span>Mask ID</span><strong>{bits}</strong>
          <small>
            capri-micro · {depth} layers · ReLU<br />
            FFN {width} (×1) · {format.format(weights)} weights per layer
            {Boolean(bits & noResidualGain) && <><br />Residual scaling off</>}
          </small>
        </output>
        <button
          className="mask-capri-norm"
          type="button"
          aria-label={`capri-norm, mask ${capriNormMask}`}
          aria-pressed={bits === capriNormMask}
          onClick={() => send({ type: "reset-mask" })}
        >
          capri-norm
        </button>
        <NormPresets bits={bits} send={send} />
        <MaskResults depth={depth} mask={bits} />
      </div>
      <ModelGraph bits={bits} depth={depth} send={send} />
    </div>
  );
}
