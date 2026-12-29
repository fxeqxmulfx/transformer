import type { State } from "../core.ts";
import { numbers } from "../i18n.ts";

type Method = State["initialReplayMethod"];
const names = { selective: "Capri-RL v2", ordinary: "REINFORCE", full: "Full centering" };
const methods = ["selective", "ordinary", "full"] as const;

// Fork, paired seeds 50000–52047. The continuation experiment measured
// seven schedules, each with v2 in at least one phase or a constant rule.
const measurements = {
  selective: {
    start: 60.15,
    paths: [
      { method: "selective", middle: 61.52, end: 61.79 },
      { method: "full", middle: 58.43, end: 58.48 },
      { method: "ordinary", middle: 55.62, end: 55.79 },
    ],
  },
  ordinary: {
    start: 51.32,
    paths: [
      { method: "selective", middle: 56.31, end: 57.95 },
      { method: "ordinary", middle: 52.41, end: 53.30 },
    ],
  },
  full: {
    start: 52.03,
    paths: [
      { method: "selective", middle: 56.44, end: 58.45 },
      { method: "full", middle: 53.96, end: 55.06 },
    ],
  },
} as const;

const horizontal = (round: number) => 56 + (round - 64) * 1.25;
const vertical = (percent: number) => 220 - (percent - 50) * 16;
const rounds = [64, 128, 256].map(round => ({ position: horizontal(round), round }));
const { fixed } = numbers("en");
const percent = (value: number) => fixed(value) + "%";

export function continuationView(first: Method) {
  const { start, paths } = measurements[first];
  const continuations = paths.map(({ method, middle, end }) => {
    const marks = [start, middle, end].map((value, index) => ({
      horizontal: rounds[index].position,
      vertical: vertical(value),
      label: percent(value),
    }));
    return {
      method, name: names[method], middle: marks[1], end: marks[2],
      points: marks.map(mark => [mark.horizontal, mark.vertical].join(",")).join(" "),
      description: names[method] + " reaches " + percent(middle) + " at round 128 and " + percent(end) + " at round 256.",
    };
  });
  return {
    options: methods.map(method => ({ method, name: names[method] })),
    levels: [50, 54, 58, 62].map(value => ({ position: vertical(value), label: value + "%" })),
    rounds,
    start: { horizontal: horizontal(64), vertical: vertical(start), label: percent(start) },
    continuations,
    description: names[first] + " reaches " + percent(start) + " at round 64. "
      + continuations.map(path => path.description).join(" "),
  };
}
