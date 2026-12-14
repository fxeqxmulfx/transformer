/** The two bases of the functions of a remainder modulo 97: additive waves and Dirichlet characters. */
import { logs, mod, modulus, order } from "./dirichlet.ts";

/** A complex number as [real part, imaginary part]. */
type Complex = readonly [number, number];

/** The point `turns` of a full turn around the unit circle. */
function turn(turns: number): Complex {
  return [Math.cos(2 * Math.PI * turns), Math.sin(2 * Math.PI * turns)];
}

/** The additive wave ψ_m(v) = exp(2πi · m · v / 97). */
export function wave(m: number, v: number): Complex {
  return turn(mod(m * v, modulus) / modulus);
}

/** The Dirichlet character χ_k(v) = exp(2πi · k · log v / 96), and χ_k(0) = 0. */
export function character(k: number, v: number): Complex {
  return v === 0 ? [0, 0] : turn(mod(k * logs[v], order) / order);
}

/** Σ f(v) · conj g(v) over `values`. */
function overlap(f: (v: number) => Complex, g: (v: number) => Complex, values: readonly number[]): Complex {
  let [re, im] = [0, 0];
  for (const v of values) {
    const [a, b] = f(v);
    const [c, d] = g(v);
    re += a * c + b * d;
    im += b * c - a * d;
  }
  return [re, im];
}

const everyRemainder = Array.from({ length: modulus }, (_, v) => v);
const nonzero = everyRemainder.slice(1);

/** The shares of `f`'s power held by each of the 97 waves ψ_0, …, ψ_96, over all 97 remainders. */
export function inWaves(f: (v: number) => Complex): number[] {
  const powers = everyRemainder.map((m) => {
    const [re, im] = overlap(f, (v) => wave(m, v), everyRemainder);
    return re * re + im * im;
  });
  const total = powers.reduce((a, b) => a + b, 0);
  return powers.map((p) => (total > 0 ? p / total : 0));
}

/** The shares of `f`'s power held by each of the 96 characters χ_0, …, χ_95, over the 96 nonzero remainders. */
export function inCharacters(f: (v: number) => Complex): number[] {
  const powers = Array.from({ length: order }, (_, k) => {
    const [re, im] = overlap(f, (v) => character(k, v), nonzero);
    return re * re + im * im;
  });
  const total = powers.reduce((a, b) => a + b, 0);
  return powers.map((p) => (total > 0 ? p / total : 0));
}

/** The function Figure 1 writes in both bases: the wave ψ_k or the character χ_k. */
export type BasisKind = "wave" | "character";
export function basisFunction(kind: BasisKind, k: number) {
  return kind === "wave" ? (v: number) => wave(k, v) : (v: number) => character(k, v);
}

/** The size of the Gauss sum Σ_v χ_k(v) ψ_m(v). */
export function gaussSize(k: number, m: number) {
  const [re, im] = overlap((v) => character(k, v), (v) => wave(-m, v), everyRemainder);
  return Math.hypot(re, im);
}

/** gcd(k, 96): the character χ_k takes 96 / gcd(k, 96) values. */
export function gcd96(k: number) {
  let [a, b] = [k, order];
  while (b) [a, b] = [b, a % b];
  return a;
}
