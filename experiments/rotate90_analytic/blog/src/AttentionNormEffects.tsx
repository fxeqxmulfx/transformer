import { useStore } from "zustand";
import type { AttentionNormDepth } from "./core.ts";
import { sweepDepths } from "./mask-results.ts";
import type { Store } from "./store.ts";

const depths = ["all", ...sweepDepths] as const;
const sites = ["4 · Residual sum", "32 · Skip branch", "256 · Output after depth gain"] as const;
const axisTicks = ["−16", "−12", "−8", "−4", "0"];
const axisRange = 16;
const count = new Intl.NumberFormat("en");

const effects = {
  all: { peakChange: [-9.88, -9.79, -9.21], perfectOff: 196, pairs: 10_368 },
  32: { peakChange: [-14.42, -14.37, -12.68], perfectOff: 125, pairs: 3_456 },
  64: { peakChange: [-10.10, -9.89, -10.27], perfectOff: 66, pairs: 3_456 },
  128: { peakChange: [-5.13, -5.10, -4.69], perfectOff: 5, pairs: 3_456 },
} as const satisfies Record<AttentionNormDepth, {
  peakChange: readonly [number, number, number];
  perfectOff: number;
  pairs: number;
}>;

export function AttentionNormEffects({ store }: { store: Store }) {
  const depth = useStore(store, (state) => state.attentionNormDepth);
  const result = effects[depth];

  return (
    <figure className="analysis-figure" aria-labelledby="attention-norm-effects-caption">
      <figcaption id="attention-norm-effects-caption">How much accuracy drops when each bit is turned on</figcaption>
      <div className="analysis-controls" role="group" aria-label="Depth">
        {depths.map((value) => (
          <button key={value} type="button" aria-pressed={depth === value}
            onClick={() => store.send({ type: "set-attention-norm-depth", depth: value })}>
            {value === "all" ? "All depths" : value}
          </button>
        ))}
      </div>
      <div className="attention-norm-results" aria-live="polite">
        <ul className="attention-norm-bars" role="list" aria-label="Mean peak accuracy change, in percentage points">
          {sites.map((label, index) => {
            const loss = -result.peakChange[index];
            return (
              <li className="analysis-bar" key={label}>
                <span>{label}</span>
                <strong>−{loss.toFixed(2)} pp</strong>
                <div className="attention-norm-track" aria-hidden="true">
                  <div style={{ width: `${100 * loss / axisRange}%` }} />
                </div>
              </li>
            );
          })}
        </ul>
        <div className="attention-norm-axis" aria-hidden="true">
          {axisTicks.map((tick) => <span key={tick}>{tick}</span>)}
        </div>
        <p className="analysis-note">Change in mean peak accuracy · percentage points</p>
        <p className="analysis-note">
          {count.format(result.pairs)} pairs per bit. Perfect runs with the bit off → on · {result.perfectOff} → 0.
        </p>
      </div>
    </figure>
  );
}
