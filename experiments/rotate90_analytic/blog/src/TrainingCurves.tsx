import { useEffect, useRef } from "react";
import { useStore } from "zustand";
import type { CurveMetric } from "./core.ts";
import { heldOutCount, reportedSeeds, sweepCap, sweepDepths } from "./mask-results.ts";
import { loadCurve } from "./normalization-data.ts";
import type { CurveSample } from "./normalization-data.ts";
import type { Store } from "./store.ts";

const comparisons = [
  { name: "Peri-Norm and the final norm", masks: [516, 580], labels: ["Peri-Norm", "Peri-Norm + final"] },
  { name: "Pre-Norm and the final norm", masks: [4, 68], labels: ["Pre-Norm", "Pre-Norm + final"] },
  { name: "One norm before ReLU or after Down", masks: [16, 512], labels: ["Before ReLU", "After Down"] },
  { name: "Move a norm through ReLU", masks: [528, 544], labels: ["Before ReLU", "After ReLU"] },
  { name: "Normalize the input sum", masks: [784, 2832], labels: ["Raw sum", "Normalized sum"] },
] as const;
const colors = ["#7552a4", "#237052"];
const replayDuration = 7_000;
const number = new Intl.NumberFormat("en");
const lossNumber = new Intl.NumberFormat("en", { maximumSignificantDigits: 4 });

function sampleAtOrBefore(samples: readonly CurveSample[], update: number) {
  for (let index = samples.length - 1; index >= 0; index--) {
    if (samples[index].step <= update) return samples[index];
  }
  return undefined;
}

function CurvePlot({ curves, metric, update }: { curves: readonly CurveSample[][]; metric: CurveMetric; update: number }) {
  const element = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = element.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;

    function draw() {
      if (!canvas || !context) return;
      const { width, height } = canvas.getBoundingClientRect();
      if (width <= 55 || height <= 55) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const pixelWidth = Math.round(width * ratio);
      const pixelHeight = Math.round(height * ratio);
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      const left = 44, right = width - 14, top = 13, bottom = height - 25;
      const losses = curves.flatMap((curve) => curve.flatMap((point) => point.loss === undefined ? [] : [Math.log10(Math.max(point.loss, 1e-6))]));
      const lower = metric === "loss" ? Math.floor(Math.min(-2, ...losses)) : 0;
      const upper = metric === "loss" ? Math.ceil(Math.max(1, ...losses)) : 1;
      const tick = metric === "loss" ? Math.ceil((upper - lower) / 5) : .25;
      const x = (step: number) => left + step * (right - left) / sweepCap;
      const y = (value: number) => bottom - (value - lower) * (bottom - top) / (upper - lower);
      const valueAt = (sample: CurveSample) => metric === "correct" ? sample.correct / heldOutCount
        : sample.loss === undefined ? undefined : Math.log10(Math.max(sample.loss, 1e-6));

      context.font = "11px system-ui";
      context.fillStyle = "#51605d";
      context.strokeStyle = "#d5ddd5";
      context.lineWidth = 1;
      context.textAlign = "right";
      context.textBaseline = "middle";
      for (let value = lower; value <= upper; value += tick) {
        const line = y(value);
        const lossTick = value < -2 || value > 3 ? `1e${value}` : number.format(10 ** value);
        context.fillText(metric === "loss" ? lossTick : `${value * 100}%`, left - 6, line);
        context.beginPath();
        context.moveTo(left, line);
        context.lineTo(right, line);
        context.stroke();
      }
      context.textAlign = "center";
      for (let step = 0; step <= sweepCap; step += 250) {
        context.fillText(number.format(step), x(step), bottom + 14);
      }
      context.strokeStyle = "#7b9187";
      context.setLineDash([3, 3]);
      context.beginPath();
      context.moveTo(x(update), top);
      context.lineTo(x(update), bottom);
      context.stroke();
      context.setLineDash([]);
      function drawLine(curve: readonly CurveSample[], through: number) {
        if (!context) return;
        context.beginPath();
        let connected = false;
        for (const sample of curve) {
          if (sample.step > through) break;
          const value = valueAt(sample);
          if (value === undefined) {
            connected = false;
            continue;
          }
          if (connected) context.lineTo(x(sample.step), y(value));
          else context.moveTo(x(sample.step), y(value));
          connected = true;
        }
        context.stroke();
      }
      for (const [index, curve] of curves.entries()) {
        context.strokeStyle = colors[index];
        context.fillStyle = colors[index];
        context.lineWidth = 1.7;
        context.globalAlpha = .25;
        drawLine(curve, sweepCap);
        context.globalAlpha = 1;
        drawLine(curve, update);
        const visible = sampleAtOrBefore(curve, update);
        const value = visible && valueAt(visible);
        if (visible && value !== undefined) {
          context.beginPath();
          context.arc(x(visible.step), y(value), 3.5, 0, 2 * Math.PI);
          context.fill();
        }
      }
    }
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    draw();
    return () => observer.disconnect();
  }, [curves, metric, update]);

  return <canvas className="analysis-curve" ref={element} role="img" aria-label={metric === "loss" ? "Held-out loss by update, logarithmic scale" : "Held-out accuracy by update"} />;
}

export function TrainingCurves({ store }: { store: Store }) {
  const { comparison, depth, seed, metric, update, playing, loaded } = useStore(store, (state) => state.training);
  const { send } = store;
  const study = comparisons[comparison];
  const key = `${comparison}/${depth}/${seed}`;
  const curves = loaded?.key === key ? loaded.curves : undefined;
  useEffect(() => {
    let current = true;
    void Promise.all(study.masks.map((mask) => loadCurve(depth, seed, mask).catch(() => []))).then((values) => {
      if (current) send({ type: "training-curves-loaded", key, curves: values });
    });
    return () => { current = false; };
  }, [study, depth, seed, key, send]);
  useEffect(() => {
    if (!playing) return;
    const started = performance.now();
    const timer = window.setInterval(() => {
      const fraction = (performance.now() - started) / replayDuration;
      const next = Math.min(sweepCap, Math.floor(fraction * sweepCap / 10) * 10);
      send({ type: "advance-training-curve", update: next });
    }, 70);
    return () => window.clearInterval(timer);
  }, [playing, send]);

  return (
    <figure className="analysis-figure">
      <figcaption>Held-out training curves · ReLU · FFN width 32</figcaption>
      <div className="analysis-controls">
        <label>Comparison <select value={comparison} onChange={(event) => send({
          type: "select-training-curve", selection: { comparison: Number(event.currentTarget.value) },
        })}>
          {comparisons.map(({ name }, index) => <option key={name} value={index}>{name}</option>)}
        </select></label>
        <label>Depth <select value={depth} onChange={(event) => send({
          type: "select-training-curve", selection: { depth: sweepDepths[event.currentTarget.selectedIndex] },
        })}>
          {sweepDepths.map((value) => <option key={value}>{value}</option>)}
        </select></label>
        <label>Seed <select value={seed} onChange={(event) => send({
          type: "select-training-curve", selection: { seed: Number(event.currentTarget.value) },
        })}>
          {reportedSeeds.map((value) => <option key={value}>{value}</option>)}
        </select></label>
      </div>
      <div className="analysis-controls" role="group" aria-label="Plot metric">
        <button type="button" aria-pressed={metric === "correct"}
          onClick={() => send({ type: "set-curve-metric", metric: "correct" })}>Accuracy</button>
        <button type="button" aria-pressed={metric === "loss"}
          onClick={() => send({ type: "set-curve-metric", metric: "loss" })}>Loss (log scale)</button>
      </div>
      <CurvePlot curves={curves ?? []} metric={metric} update={update} />
      <div className="analysis-controls">
        <label className="analysis-slider">Updates shown · {number.format(update)}
          <input type="range" min="0" max={sweepCap} step="10" value={update}
            onChange={(event) => send({ type: "seek-training-curve", update: event.currentTarget.valueAsNumber })} />
        </label>
        <button type="button" disabled={!curves?.some((curve) => curve.length)}
          onClick={() => send({ type: "toggle-curve-playback" })}>{playing ? "Pause" : "Replay"}</button>
      </div>
      <div className="analysis-series">
        {study.masks.map((mask, index) => {
          const curve = curves?.[index];
          const point = curve && sampleAtOrBefore(curve, update);
          const last = curve?.at(-1);
          const perfect = curve?.find((sample) => sample.correct === heldOutCount);
          return (
            <div className="analysis-series-row" key={mask}>
              <strong><i style={{ backgroundColor: colors[index] }} />{study.labels[index]} · {mask}</strong>
              {curve === undefined ? <small>Loading observations</small> : !last ? <small>No saved curve</small> : (
                <small>
                  {point ? `${number.format(point.correct)} / ${number.format(heldOutCount)} · loss ${point.loss === undefined ? "inf" : lossNumber.format(point.loss)}` : "Current observation · inf"}
                  <br />First 100% · {perfect ? number.format(perfect.step) : "inf"}
                  <br />{update > last.step
                    ? `Last recorded at update ${number.format(last.step)}`
                    : `Last observation · ${number.format(last.step)}`}
                </small>
              )}
            </div>
          );
        })}
      </div>
      <p className="analysis-note">Faint lines show later saved evaluations. <code>inf</code> means the saved curve contains no perfect evaluation.</p>
    </figure>
  );
}
