import { lookupRun, v3Runs } from "../capri-milli-v3-runs.ts";
import { knownLabel, seedChoices } from "./lookup-accuracy.ts";

const left = 8;
const right = 96;
const bottom = 50;
const step = 4.6;
/** The tenth rung would stand here; no window has more than ten tables, so the gate asks at most nine hops. */
const rungs = 10;
const updates = v3Runs[0].updates;

const x = (update: number) => left + ((right - left) * update) / updates;
const y = (hops: number) => bottom - hops * step;

/** A run's climb as SVG points: level until the update at which it learned a length, then up to that length. */
function points(label: string) {
  const out: string[] = [];
  let height = 0;
  for (const [hops, update] of lookupRun(label).learned) {
    if (hops === 0) {
      out.push(`${x(update).toFixed(1)},${y(0).toFixed(1)}`);
      continue;
    }
    out.push(`${x(update).toFixed(1)},${y(height).toFixed(1)}`, `${x(update).toFixed(1)},${y(hops).toFixed(1)}`);
    height = hops;
  }
  out.push(`${right},${y(height).toFixed(1)}`);
  return out.join(" ");
}

/** Figure 3: the hops learned by each seed as training goes on, with one seed brought forward. */
export function ladderView(label: string) {
  const chosen = lookupRun(knownLabel(label));
  const paths = v3Runs.map((run) => ({
    key: run.label,
    points: points(run.label),
    chosen: run.label === chosen.label,
    title: `Seed ${run.seed}: ${run.learned.map(([hops, update]) => `${hops} ${hops === 1 ? "hop" : "hops"} at update ${update.toLocaleString("en-US")}`).join(", ")}`,
  }));
  return {
    label: chosen.label,
    models: seedChoices,
    left,
    right,
    bottom,
    rungs: Array.from({ length: rungs }, (_, hops) => ({ y: y(hops), name: String(hops) })),
    ticks: [0, 10000, 20000, 30000].map((update) => ({ x: x(update), name: update.toLocaleString("en-US") })),
    // The others first, so that the chosen seed is drawn on top.
    paths: [...paths.filter((path) => !path.chosen), ...paths.filter((path) => path.chosen)],
    description: `Hops learned against updates for five seeds, seed ${chosen.seed} brought forward`,
    readout: `Seed ${chosen.seed} learned ${chosen.learned.map(([hops, update]) => `${hops} ${hops === 1 ? "hop" : "hops"} at ${update.toLocaleString("en-US")}`).join(", ")}.`,
  };
}
