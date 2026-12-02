import { useStore } from "zustand";
import source from "./division-proof.ts?raw";
import type { Store } from "./store.ts";

const code = `${source.replace(/^export /, "").trimEnd()}\n\nconsole.log(checkDivision97());`;

export function DivisionProof({ store }: { store: Store }) {
  const result = useStore(store, (state) => state.divisionProofResult);

  return (
    <div className="analysis-figure division-proof">
      <pre tabIndex={0} aria-label="JavaScript proof"><code>{code}</code></pre>
      <div className="analysis-controls">
        <button type="button" onClick={() => store.send({ type: "run-division-proof" })}>
          Run JavaScript
        </button>
        <output aria-live="polite">{result}</output>
      </div>
    </div>
  );
}
