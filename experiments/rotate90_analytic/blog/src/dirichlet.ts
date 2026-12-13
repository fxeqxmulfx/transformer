/** Division modulo 97 seen through the discrete logarithm to the base 5, and the waves on it. */

export const modulus = 97;
/** The number of nonzero remainders, and the length of the circle the logarithm lives on. */
export const order = 96;
export const generator = 5;

export interface Point {
  readonly x: number;
  readonly y: number;
}

/** The remainder of `n` modulo `m`, from 0 to m − 1, for negative `n` too. */
export function mod(n: number, m: number) {
  return ((n % m) + m) % m;
}

const walk = [1];
while (walk.length < order) walk.push((walk[walk.length - 1] * generator) % modulus);
/** `powers[n]` = 5ⁿ mod 97 for n = 0, …, 95. */
export const powers: readonly number[] = walk;

const table = Array<number>(modulus).fill(Number.NaN);
powers.forEach((power, n) => (table[power] = n));
/** `logs[a]` = the step n with 5ⁿ ≡ a (mod 97), for a = 1, …, 96; `logs[0]` is NaN. */
export const logs: readonly number[] = table;

/** a / b mod 97: the q from 0 to 96 with b × q ≡ a (mod 97), for b from 1 to 96. */
export function quotient(a: number, b: number) {
  return a === 0 ? 0 : powers[mod(logs[a] - logs[b], order)];
}

/** The point a fraction `turns` of a full turn around the unit circle, counterclockwise from 1. */
export function arrow(turns: number): Point {
  const angle = 2 * Math.PI * turns;
  return { x: Math.cos(angle), y: Math.sin(angle) };
}

/** The wave of frequency k on 96 points at point t: exp(2πi·kt/96). */
export function wave(k: number, t: number) {
  return arrow(mod(k * t, order) / order);
}

/** The partial sums of the wave of frequency k: entry n is the sum of its first n arrows. */
export function partialSums(k: number): readonly Point[] {
  const sums: Point[] = [{ x: 0, y: 0 }];
  for (let t = 0; t < order; t++) {
    const { x, y } = sums[t];
    const step = wave(k, t);
    sums.push({ x: x + step.x, y: y + step.y });
  }
  return sums;
}

/** χ_k(a) = exp(2πi·k·log a/96) as a number of 96ths of a turn, for a from 1 to 96. */
export function characterNotch(k: number, a: number) {
  return mod(k * logs[a], order);
}

/** The Dirichlet character χ_k at a, as a point on the unit circle. */
export function character(k: number, a: number) {
  return arrow(characterNotch(k, a) / order);
}

/** The clock f(d) = Σ_k w_k cos(2π·k·d/96) at d = 0, …, 95, for weights `w` keyed by frequency. */
export function clock(weights: ReadonlyMap<number, number>): readonly number[] {
  return Array.from({ length: order }, (_, d) => {
    let score = 0;
    for (const [k, w] of weights) score += w * Math.cos((2 * Math.PI * k * d) / order);
    return score;
  });
}

/** The margin f(0) − max f(d) over d ≠ 0, and the best wrong notch. */
export function margin(scores: readonly number[]) {
  let rival = 1;
  for (let d = 2; d < scores.length; d++) if (scores[d] > scores[rival]) rival = d;
  return { margin: scores[0] - scores[rival], rival };
}

/** The clock f(d) − c₀ = Σ_k amplitude_k cos(2π·k·d/96 + phase_k), for k = 1, …, 48. */
export function measuredClock(amplitude: readonly number[], phase: readonly number[]): readonly number[] {
  return Array.from({ length: order }, (_, d) =>
    amplitude.reduce((score, a, i) => score + a * Math.cos((2 * Math.PI * (i + 1) * d) / order + phase[i]), 0),
  );
}

/** X(m) = Σ_t x_t exp(−2πi·m·t/96) at m = k. */
export function fourier(x: readonly number[], k: number): Point {
  let [re, im] = [0, 0];
  x.forEach((value, t) => {
    const angle = (-2 * Math.PI * mod(k * t, order)) / order;
    re += value * Math.cos(angle);
    im += value * Math.sin(angle);
  });
  return { x: re, y: im };
}

/** The power at frequencies 1, …, 48, with k and 96 − k added together, as shares of the total without the constant. */
export function foldedPower(x: readonly number[]): readonly number[] {
  const power = (m: number) => {
    const { x: re, y: im } = fourier(x, m);
    return re * re + im * im;
  };
  const folded = Array.from({ length: order / 2 }, (_, i) => (i + 1 === order / 2 ? power(i + 1) : power(i + 1) + power(order - i - 1)));
  const total = folded.reduce((sum, p) => sum + p, 0);
  return folded.map((p) => p / total);
}
