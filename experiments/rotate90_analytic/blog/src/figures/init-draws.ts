// Initialization of the width-64 Capri-Centi profile (capri_centi_image_recognize/two_pass_model.cpp,
// Model::Model; Lean: CapriInitialization.V1): four 16-wide heads, four blocks, FFN 128,
// a tied table of 270 rows: 256 bytes, 10 digits and 4 control tokens. The browser draws fresh samples from the same laws with a fixed seed;
// they are not the model's own draws.

export const width = 64;
export const inner = 128;
export const blocks = 4;
export const heads = 4;
export const tableRows = 256 + 10 + 4;
export const bands = width / heads / 2;

export interface ParameterGroup {
  readonly id: string;
  readonly name: string;
  readonly shape: string;
  readonly count: number;
  /** The standard deviation of a normal draw, or the constant every entry starts at. */
  readonly law: { readonly kind: "normal"; readonly variance: string; readonly sd: number } | { readonly kind: "constant"; readonly value: number };
}

export const parameterGroups: readonly ParameterGroup[] = [
  { id: "table", name: "Tied table E", shape: `${tableRows} × ${width}`, count: tableRows * width, law: { kind: "normal", variance: "1/64", sd: 1 / Math.sqrt(width) } },
  { id: "attention", name: "W_Q, W_K, W_V, W_O", shape: `4 × ${width} × ${width} per block`, count: blocks * 4 * width * width, law: { kind: "normal", variance: "1/64", sd: 1 / Math.sqrt(width) } },
  { id: "up", name: "W_up", shape: `${width} × ${inner} per block`, count: blocks * width * inner, law: { kind: "normal", variance: "1/64", sd: 1 / Math.sqrt(width) } },
  { id: "down", name: "W_down", shape: `${inner} × ${width} per block`, count: blocks * inner * width, law: { kind: "normal", variance: "1/128", sd: 1 / Math.sqrt(inner) } },
  { id: "gains", name: "SSMax gains s", shape: `${heads} per block`, count: blocks * heads, law: { kind: "constant", value: 1 } },
  { id: "offsets", name: "LeRoPE offsets δ", shape: `${bands}, shared`, count: bands, law: { kind: "constant", value: 0 } },
];

export const parameterTotal = parameterGroups.reduce((sum, group) => sum + group.count, 0);

/** A small seeded generator (mulberry32) and Box–Muller normals, so server and browser agree. */
export function normals(count: number, seed: number): number[] {
  let state = seed >>> 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out: number[] = [];
  while (out.length < count) {
    const radius = Math.sqrt(-2 * Math.log(1 - uniform()));
    const angle = 2 * Math.PI * uniform();
    out.push(radius * Math.cos(angle), radius * Math.sin(angle));
  }
  return out.slice(0, count);
}

export const histogramRange = 0.5;
export const histogramBins = 40;

/** Counts of draws in equal bins over [−0.5, 0.5], and the measured standard deviation. */
export function histogram(draws: readonly number[]) {
  const counts = new Array<number>(histogramBins).fill(0);
  for (const value of draws) {
    const bin = Math.floor(((value + histogramRange) / (2 * histogramRange)) * histogramBins);
    if (bin >= 0 && bin < histogramBins) counts[bin] += 1;
  }
  const mean = draws.reduce((sum, value) => sum + value, 0) / draws.length;
  const sd = Math.sqrt(draws.reduce((sum, value) => sum + (value - mean) ** 2, 0) / draws.length);
  return { counts, sd };
}

/** Draws of one group's law: scaled normals, or the constant repeated. */
export function groupDraws(group: ParameterGroup, count = 2000): number[] {
  if (group.law.kind === "constant") return new Array<number>(count).fill(group.law.value);
  const sd = group.law.sd;
  return normals(count, 17 + group.id.length).map((value) => value * sd);
}

/** RMS of x W for a unit-RMS row x and a fan-in × fan-in matrix with entries of the given SD. */
export function outputRms(fanIn: number, sd: number, seed = 5): number {
  const draws = normals(fanIn + fanIn * fanIn, seed);
  const raw = draws.slice(0, fanIn);
  const rms = Math.sqrt(raw.reduce((sum, value) => sum + value * value, 0) / fanIn);
  const x = raw.map((value) => value / rms);
  let squares = 0;
  for (let j = 0; j < fanIn; ++j) {
    let y = 0;
    for (let i = 0; i < fanIn; ++i) y += x[i] * draws[fanIn + i * fanIn + j] * sd;
    squares += y * y;
  }
  return Math.sqrt(squares / fanIn);
}

export type InitFrame = { readonly kind: "group"; readonly group: number } | { readonly kind: "fan-in" } | { readonly kind: "moments" };

export const initFrames: readonly InitFrame[] = [
  { kind: "group", group: 0 },
  { kind: "group", group: 1 },
  { kind: "fan-in" },
  { kind: "group", group: 2 },
  { kind: "group", group: 3 },
  { kind: "group", group: 4 },
  { kind: "group", group: 5 },
  { kind: "moments" },
];

/** Parameters counted up to and including a frame. */
export function runningTotal(frame: InitFrame): number {
  const last = frame.kind === "group" ? frame.group : frame.kind === "fan-in" ? 1 : parameterGroups.length - 1;
  return parameterGroups.slice(0, last + 1).reduce((sum, group) => sum + group.count, 0);
}

/** The entries of a constant group, one per parameter; none for a drawn group. */
export function constantEntries(group: ParameterGroup): number[] {
  return group.law.kind === "constant" ? new Array<number>(group.count).fill(group.law.value) : [];
}
