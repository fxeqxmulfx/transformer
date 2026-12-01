import { figureValues, stages } from "./core.ts";
import type { Demo, Message, Stage } from "./core.ts";
import { Trace } from "./Trace.tsx";

const stageNames: Record<Stage, string> = {
  input: "Input",
  projection: "Projection",
  residual: "Residual",
};

function Meter({ label, value, max, normalized }: {
  label: string;
  value: number;
  max: number;
  normalized?: boolean;
}) {
  return (
    <div className="meter">
      <div className="meter-caption">
        <span>{label}</span>
        <span className="meter-value">{value.toFixed(3)}</span>
      </div>
      <div className="meter-track" aria-hidden="true">
        <span
          className={"meter-fill" + (normalized ? " meter-fill-normalized" : "")}
          style={{ width: (value / max) * 100 + "%" }}
        />
      </div>
    </div>
  );
}

export function ResidualFigure({ demo, send }: { demo: Demo; send: (message: Message) => void }) {
  const values = figureValues(demo);
  return (
    <figure className="residual-figure">
      <figcaption className="figure-title">
        <span className="figure-kicker">Interactive figure</span>
        <h2>Scaling the Down projection</h2>
      </figcaption>
      <div className="figure-stages" role="group" aria-label="Figure stage">
        {stages.map((stage) => (
          <button
            key={stage}
            type="button"
            className="stage-button"
            aria-pressed={demo.stage === stage}
            onClick={() => send({ type: "show-stage", stage })}
          >
            <span className="stage-dot" aria-hidden="true" />
            {stageNames[stage]}
          </button>
        ))}
      </div>
      <Trace stage={demo.stage} scale={demo.scale} />
      <div className="figure-measurements" aria-live="polite" aria-atomic="true">
        <p className="figure-metric">{values.label}</p>
        <Meter label="Without RMSNorm after Down" value={values.raw} max={values.max} />
        <Meter label="With RMSNorm after Down" value={values.normalized} max={values.max} normalized />
      </div>
      <div className="figure-controls">
        <div className="figure-switch" role="group" aria-label="Down projection scale">
          {([1, 2] as const).map((scale) => (
            <button
              key={scale}
              type="button"
              aria-pressed={demo.scale === scale}
              onClick={() => send({ type: "set-scale", scale })}
            >
              {scale}× Down
            </button>
          ))}
        </div>
        <button
          type="button"
          className="replay"
          onClick={() => send({ type: demo.playing ? "pause-demo" : "play-demo" })}
        >
          <span className={demo.playing ? "pause-icon" : "play-icon"} aria-hidden="true" />
          {demo.playing ? "Pause" : "Replay"}
        </button>
      </div>
    </figure>
  );
}
