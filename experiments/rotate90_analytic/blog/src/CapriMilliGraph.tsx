import { useStore } from "zustand";
import type { Store } from "./store.ts";

type Stage = readonly [name: string, detail?: string];

const attention: readonly Stage[] = [
  ["Project Q and K", "From the block input x"],
  ["Q/K RMSNorm", "Per head"],
  ["1D LeRoPE", "YaRN adapts the band frequencies"],
  ["Causal SSMax", "Uses visible key count and YaRN logit gain"],
  ["Mix values and project out", "V follows its own projection"],
];

const feedForward: readonly Stage[] = [
  ["Up", "Reads the attention residual y"],
  ["ReLU"],
  ["RMSNorm"],
  ["Down"],
  ["RMSNorm"],
];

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

export function CapriMilliGraph({ store }: { store: Store }) {
  const passes = useStore(store, (state) => state.milliPasses);
  const applications = passes + 2;

  return (
    <figure className="analysis-figure milli-graph" aria-labelledby="milli-graph-caption">
      <figcaption id="milli-graph-caption">Capri-Milli forward pass</figcaption>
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

      <div className="milli-block" aria-label="Inside each block">
        <section className="milli-branch" aria-label="Attention residual update">
          <h3>Attention</h3>
          <Flow stages={attention} label="Attention operators" />
          <div className="milli-sum">
            <strong>Attention residual <i>y</i></strong>
            <span><i>x</i> + γ × attention</span>
          </div>
        </section>
        <section className="milli-branch" aria-label="Feed-forward residual update">
          <h3>Feed-forward</h3>
          <Flow stages={feedForward} label="Feed-forward operators" />
          <div className="milli-sum">
            <strong>Block output</strong>
            <span><i>y</i> + γ × FFN write</span>
          </div>
        </section>
      </div>
      <p className="milli-note">γ = 1/√(2L), where L is the number of stored blocks. Full YaRN uses the document length during inference.</p>
    </figure>
  );
}
