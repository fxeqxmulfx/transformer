import type { ReactNode } from "react";
import { useStore } from "zustand";
import type { DivisionAttentionMode, DivisionAttentionNormBit, Send, State } from "./core.ts";
import { heldOutCount, reportedSeeds, sweepDepths } from "./mask-results.ts";
import type { Store } from "./store.ts";

type Stage = readonly [name: string, detail?: string];

const attention: readonly Stage[] = [
  ["Project Q and K"],
  ["Joint Q/K RMSNorm", "One shared divisor per token and head"],
  ["1D LeRoPE", "Rotate Q and K with learned frequencies"],
  ["Causal dot products", "Divide by √(d / head_count)"],
  ["Score RMSNorm", "Across the visible keys"],
  ["SSMax", "Scale by the head gain and log of the visible key count, then softmax"],
];

const format = new Intl.NumberFormat("en");
const formatAccuracy = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });

function Flow({ stages, label, horizontal = false }: {
  stages: readonly Stage[];
  label: string;
  horizontal?: boolean;
}) {
  return (
    <ol className={horizontal ? "milli-flow milli-flow-horizontal" : "milli-flow"} role="list" aria-label={label}>
      {stages.map(([name, detail], index) => (
        <li className="milli-node" key={index}>
          <strong>{name}</strong>
          {detail && <small>{detail}</small>}
        </li>
      ))}
    </ol>
  );
}

function NormSwitch({ bit, site, label = "RMSNorm", enabled, onClick }: {
  bit: number;
  site?: string;
  label?: string;
  enabled: boolean;
  onClick: () => void;
}) {
  return (
    <button type="button" className="milli-node mask-norm milli-norm"
      aria-pressed={enabled} onClick={onClick}>
      <span><strong>{label}</strong>{site && <small>{site}</small>}</span>
      <span className="mask-node-control"><code>{bit}</code><i aria-hidden="true" /></span>
    </button>
  );
}

function NormOptions({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="milli-norm-options" role="group" aria-label={label}>
      <div className="mask-fork mask-fork-split">{children}</div>
    </div>
  );
}

type DivisionGraphState = State["divisionAttention"] & { send: Send };

function BlockGraph({ division }: { division?: DivisionGraphState }) {
  const mask = division?.mask ?? 0;
  const norm = (bit: DivisionAttentionNormBit, site: string, enabled = Boolean(mask & bit), displayBit: number = bit) => {
    if (!division) return null;
    return (
      <NormSwitch bit={displayBit} site={site} enabled={enabled}
        onClick={() => division.send({ type: "toggle-division-attention-norm", bit })} />
    );
  };
  const mode = (setting: DivisionAttentionMode, label: string, site?: string) => {
    if (!division) return null;
    const enabled = (mask & setting.choice) === setting.choice;
    return (
      <NormSwitch bit={setting.choice} site={site} label={label} enabled={enabled}
        onClick={() => division.send(enabled
          ? { type: "set-division-attention-mode", site: setting.site, choice: 0 }
          : { type: "set-division-attention-mode", ...setting })} />
    );
  };

  return (
    <section className="milli-block" aria-labelledby="milli-block-heading">
      <h3 id="milli-block-heading">Inside one Capri-Milli{division ? "" : " v1"} block</h3>
      <div className="milli-node milli-state"><strong>Block input <i>x</i></strong></div>

      <section className="milli-update" aria-labelledby="milli-attention-heading">
        <div className="milli-branch">
          <h4 id="milli-attention-heading">1. Causal attention</h4>
          <div className="milli-attention-paths">
            {division ? (
              <div className="milli-division-path" role="group" aria-label="Query and key path">
                {norm(1536, "Q/K inputs", Boolean(mask & 1) !== Boolean(mask & 1536))}
                <div className="milli-node"><strong>Project Q and K</strong></div>
                <NormOptions label="Projected query and key normalization">
                  {mode({ site: "projected-qk", choice: 24 }, "RMSNorm", "Separate Q/K divisors")}
                  {mode({ site: "projected-qk", choice: 4096 }, "RMSNorm", "Shared Q/K divisor")}
                </NormOptions>
                <div className="milli-node"><strong>1D LeRoPE → causal scores</strong></div>
                <NormOptions label="Score normalization order">
                  {mode({ site: "scores", choice: 8192 }, "RMSNorm → SSMax")}
                  {mode({ site: "scores", choice: 2048 }, "SSMax → RMSNorm")}
                </NormOptions>
                {(mask & (8192 | 2048)) === 0 && <div className="milli-node"><strong>SSMax scaling</strong></div>}
                <div className="milli-node"><strong>Softmax</strong></div>
              </div>
            ) : <Flow stages={attention} label="Compute attention weights from query and key" />}
            <div className="milli-value-path">
              {division ? (
                <div className="milli-division-path" role="group" aria-label="Value path">
                  {norm(1537, "V input", Boolean(mask & 1), 1)}
                  <div className="milli-node"><strong>Project V</strong></div>
                  {norm(64, "Projected value head")}
                </div>
              ) : <div className="milli-node"><strong>Project V</strong></div>}
            </div>
          </div>
          <div className="milli-node milli-attention-merge">
            <strong>Weighted sum of V</strong>
          </div>
          <div className="milli-division-path milli-output-path" role="group" aria-label="Attention update path">
            {norm(128, "Weighted value sum")}
            <div className="milli-node"><strong>{division ? "Output projection" : "Output projection → RMSNorm"}</strong></div>
            {norm(2, "Before depth gain")}
            <div className="milli-node"><strong>Multiply by γ</strong></div>
            {norm(256, "After depth gain")}
          </div>
        </div>
        <div className="milli-skip">
          {division ? norm(32, "Skip before addition") : <span>Skip <i>x</i></span>}
        </div>
      </section>
      <div className="milli-node milli-state">
        {division ? <strong>Add attention update and skip</strong> : (
          <>
            <strong>Residual after attention <i>y</i></strong>
            <small><i>y</i> = <i>x</i> + γ × normalized attention output</small>
          </>
        )}
      </div>
      {norm(4, "After addition · output y")}

      <section className="milli-update" aria-labelledby="milli-ffn-heading">
        <div className="milli-branch">
          <h4 id="milli-ffn-heading">2. Feed-forward with Capri-Norm</h4>
          <Flow stages={[
            [`Up → ${division ? "ReLU" : "SiLU"} → RMSNorm`],
            ["Down → RMSNorm", division ? undefined : "Scale the FFN write by γ"],
          ]} label="Feed-forward operators in order" />
        </div>
        <div className="milli-skip"><span>Skip <i>y</i></span></div>
      </section>
      <div className="milli-node milli-state">
        <strong>Block output <i>z</i></strong>
        <small><i>z</i> = <i>y</i> + γ × FFN output</small>
      </div>
    </section>
  );
}

export function CapriMilliDivisionGraph({ store }: { store: Store }) {
  const division = useStore(store, (state) => state.divisionAttention);
  const results = useStore(store, (state) => state.divisionResults);
  const { depth, mask } = division;
  return (
    <div className="mask-grid milli-division-layout" role="region" aria-labelledby="milli-division-caption">
      <aside className="mask-selection milli-division-controls" aria-label="Depth and results">
        <output className="mask-id">
          <span>Mask ID</span><strong>{mask}</strong>
          <small>Capri-Milli · {depth} blocks · ReLU</small>
        </output>
        <div className="mask-results">
          <h3 id="milli-depth-accuracy">Mean peak accuracy across three seeds</h3>
          <div className="milli-division-depths" role="group" aria-label="Depth in layers" aria-describedby="milli-depth-accuracy">
            {sweepDepths.map((layers) => {
              const correct = reportedSeeds.map(seed => results?.[layers]?.[seed]?.[mask]?.[0]);
              const meanAccuracy = correct.every(count => count !== undefined)
                ? formatAccuracy.format(correct.reduce((sum, count) => sum + count, 0) / (heldOutCount * correct.length))
                : "—";
              return (
                <button key={layers} type="button" aria-pressed={depth === layers}
                  onClick={() => store.send({ type: "set-division-attention-depth", depth: layers })}>
                  <span>{layers} blocks</span><strong>{meanAccuracy}</strong>
                </button>
              );
            })}
          </div>
        </div>
        <div className="mask-results" aria-live="polite" aria-atomic="true">
          <h3>Peak accuracy by seed</h3>
          {results ? (
            <ul className="milli-division-results" role="list">
              {reportedSeeds.map((seed) => {
                const run = results[depth]?.[seed]?.[mask];
                return (
                  <li key={seed}>
                    <span>Seed {seed}</span>
                    <strong>{run ? formatAccuracy.format(run[0] / heldOutCount) : "—"}</strong>
                    {run ? (
                      <small>
                        Peak {format.format(run[0])}/{format.format(heldOutCount)}<br />
                        {run[2] ? "CPU" : "GPU"} · {run[1] === null ? "1,000 updates" : `100% at step ${run[1]}`}
                      </small>
                    ) : <small>Result unavailable</small>}
                  </li>
                );
              })}
            </ul>
          ) : <p>{results === null ? "Saved run results unavailable." : "Loading saved runs…"}</p>}
        </div>
      </aside>
      <figure className="analysis-figure milli-graph milli-division-graph" aria-labelledby="milli-division-caption">
        <figcaption id="milli-division-caption">Capri-Milli forward pass for division</figcaption>
        <div className="milli-stack">
          <Flow label="From operands to quotient" horizontal stages={[
            ["Tokens a, b", "Normalize embedding rows"],
            [`${depth} Capri-Milli blocks`, "One attention head · width 32"],
            ["Tied logits at b", "Predict the quotient"],
          ]} />
        </div>
        <BlockGraph division={{ ...division, send: store.send }} />
        <p className="milli-note">Each update uses the depth gain γ = 1/√(2 × {depth}) before any post-gain norm.</p>
      </figure>
    </div>
  );
}

export function CapriMilliGraph({ store }: { store: Store }) {
  const passes = useStore(store, (state) => state.milliPasses);
  const applications = passes + 2;

  return (
    <figure className="analysis-figure milli-graph" aria-labelledby="milli-graph-caption">
      <figcaption id="milli-graph-caption">Capri-Milli v1 forward pass</figcaption>
      <div className="milli-toolbar">
        <div className="milli-pass-controls" role="group" aria-label="Middle passes">
          {([1, 3] as const).map((budget) => (
            <button
              key={budget}
              type="button"
              aria-pressed={passes === budget}
              onClick={() => store.send({ type: "set-milli-passes", passes: budget })}
            >
              {budget === 1 ? "1 middle pass" : "3 middle passes"}
            </button>
          ))}
        </div>
        <output className="milli-count">{applications} block applications across 3 stored blocks</output>
      </div>

      <div className="milli-stack" data-passes={passes}>
        <Flow label="Input and first block" horizontal stages={[
          ["Token IDs"], ["Lookup E", "RMSNorm of the token row"], ["First block"],
        ]} />
        <div className="milli-prelude"><strong>Saved first-block state</strong></div>
        <ol className="milli-pass-network" role="list" aria-label="Middle passes, from first to last">
          {Array.from({ length: passes }, (_, index) => (
            <li key={index} className="milli-pass">
              <div className="milli-node">
                <strong>Pass {index + 1}</strong>
                <small>{index === 0 ? "Middle block" : "Add message, then middle block"}</small>
              </div>
            </li>
          ))}
        </ol>
        <div className="milli-stack-exit">
          <Flow label="Last block and readout" horizontal stages={[
            ["Last block"], ["Tied logits", "Dot final state with normalized embedding rows"],
          ]} />
        </div>
        {passes > 1 && (
          <p className="milli-feedback-key">Raw previous output × γ, at the same token</p>
        )}
      </div>

      <BlockGraph />
      <p className="milli-note">γ = 1/√(2L), where L is the number of stored blocks. When enabled at inference, full YaRN adjusts the rotary frequencies and the pre-softmax gain.</p>
    </figure>
  );
}
