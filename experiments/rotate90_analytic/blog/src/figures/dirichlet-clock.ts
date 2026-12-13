import { clock, margin, measuredClock, order } from "../dirichlet.ts";
import { runs } from "../dirichlet-runs.ts";
import type { Lang } from "../i18n.ts";
import { dirichletText } from "./dirichlet-text.ts";
import type { ClockPreset } from "./dirichlet-text.ts";

/** Frequency sets the figure offers in one click: a formula as its label, or a name each language gives. */
export const clockPresets: readonly { readonly label: string | ClockPreset; readonly frequencies: readonly number[] }[] = [
  { label: "k = 1", frequencies: [1] },
  { label: "k = 12", frequencies: [12] },
  { label: "seed11", frequencies: [7, 12, 22, 23, 39, 43, 45, 47, 48] },
  { label: "all", frequencies: Array.from({ length: 48 }, (_, i) => i + 1) },
  { label: "none", frequencies: [] },
];

/** A preset's label in `lang`. */
export function presetLabel(label: string | ClockPreset, lang: Lang = "en") {
  const names: Readonly<Record<string, string>> = dirichletText[lang].clock.presetNames;
  return Object.hasOwn(names, label) ? names[label] : label;
}

export const clockFrequencies = Array.from({ length: 48 }, (_, i) => i + 1);

/** The point at notch d of the dial, d = 0 at the top and counting counterclockwise. */
function dial(d: number, radius: number) {
  const angle = Math.PI / 2 + (2 * Math.PI * d) / order;
  return { x: radius * Math.cos(angle), y: -radius * Math.sin(angle) };
}

const zero = 0.62;
const reach = 0.36;

const trainedRun = runs.seeds[0];
/** The frequencies of seed 11's trained clock with an amplitude above 0.5. */
export const trainedFrequencies = trainedRun.clock.amplitude.flatMap((a, i) => (a > 0.5 ? [i + 1] : []));

/** Figure 4: the clock of equal weights on `frequencies`, or seed 11's trained clock, as bars around a dial. */
export function clockView(frequencies: readonly number[], trained: boolean, lang: Lang = "en") {
  const { numbers, clock: text } = dirichletText[lang];
  const score = (x: number) => numbers.fixed(x, 3);
  const scores = trained ? measuredClock(trainedRun.clock.amplitude, trainedRun.clock.phase) : clock(new Map(frequencies.map((k) => [k, 1])));
  const { margin: gap, rival } = margin(scores);
  const scale = reach / Math.max(...scores.map(Math.abs), 1e-9);
  const level = (score: number) => zero + scale * score;
  return {
    empty: !trained && frequencies.length === 0,
    bars: scores.map((score, d) => {
      const [from, to] = [dial(d, zero), dial(d, level(score))];
      return { d, x1: from.x, y1: from.y, x2: to.x, y2: to.y, kind: d === 0 ? "answer" : d === rival ? "rival" : "other" };
    }),
    rings: { zero, answer: level(scores[0]), rival: level(scores[rival]) },
    readout: text.readout(score(scores[0]), rival, score(scores[rival]), score(gap)),
  };
}
