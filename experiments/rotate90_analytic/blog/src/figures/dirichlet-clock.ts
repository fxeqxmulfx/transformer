import { clock, margin, order } from "../dirichlet.ts";
import { signed } from "./dirichlet-draw.ts";

/** Frequency sets the figure offers in one click. */
export const clockPresets = [
  { label: "k = 1", frequencies: [1] },
  { label: "k = 12", frequencies: [12] },
  { label: "Seed 11", frequencies: [7, 12, 22, 23, 39, 43, 45, 47, 48] },
  { label: "All 48", frequencies: Array.from({ length: 48 }, (_, i) => i + 1) },
  { label: "None", frequencies: [] },
] as const;

export const clockFrequencies = Array.from({ length: 48 }, (_, i) => i + 1);

/** The point at notch d of the dial, d = 0 at the top and counting counterclockwise. */
function dial(d: number, radius: number) {
  const angle = Math.PI / 2 + (2 * Math.PI * d) / order;
  return { x: radius * Math.cos(angle), y: -radius * Math.sin(angle) };
}

const zero = 0.62;
const reach = 0.36;

/** Figure 4: the clock of equal weights on `frequencies`, as bars around a dial. */
export function clockView(frequencies: readonly number[]) {
  const scores = clock(new Map(frequencies.map((k) => [k, 1])));
  const { margin: gap, rival } = margin(scores);
  const scale = reach / Math.max(...scores.map(Math.abs), 1e-9);
  const level = (score: number) => zero + scale * score;
  return {
    empty: frequencies.length === 0,
    bars: scores.map((score, d) => {
      const [from, to] = [dial(d, zero), dial(d, level(score))];
      return { d, x1: from.x, y1: from.y, x2: to.x, y2: to.y, kind: d === 0 ? "answer" : d === rival ? "rival" : "other" };
    }),
    rings: { zero, answer: level(scores[0]), rival: level(scores[rival]) },
    readout: `f(0) = ${signed(scores[0], 3)} · best wrong candidate d = ${rival}: ${signed(scores[rival], 3)} · margin ${signed(gap, 3)}`,
  };
}
