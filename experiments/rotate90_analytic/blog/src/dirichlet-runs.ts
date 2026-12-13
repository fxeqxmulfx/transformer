/**
 * The Capri-Micro v2 hold cohort (W128/D1/H128, Adam at rate 0.001, ε = 10⁻⁸, no weight decay, ten
 * seeds), as `capri-micro-v2 figures` exports it to `dirichlet-runs.json`.
 */
import data from "./dirichlet-runs.json";

type Triple = readonly [number, number, number];

export interface UnitSummary {
  /** Median concentration of u, v, w: the dominant frequency's share of the power without the constant. */
  readonly conc: Triple;
  /** Share of strength in units whose three dominant frequencies agree. */
  readonly sameK: number;
  readonly alignMedian: number;
  readonly alignWeighted: number;
  /** Frequencies of u carrying at least 1% of the strength, with their shares, largest first. */
  readonly frequencies: readonly (readonly [number, number])[];
}

export interface SeedRun {
  readonly seed: number;
  /** The epoch at which the run had held every answer for 1,000 epochs, and stopped. */
  readonly stop: number;
  readonly firstFull: number;
  /** Epochs with a wrong answer after the first full one, and the last such epoch, up to the stop. */
  readonly lapsesAfter: number;
  readonly lastMiss: number;
  /** The last epoch of the curve: the stop, or the end of a continuation run. */
  readonly continued: number;
  /** The task part at the stop: f(d) − c₀ = Σ amplitude[k−1] cos(2π·k·d/96 + phase[k−1]), its margin and rival. */
  readonly clock: { readonly amplitude: readonly number[]; readonly phase: readonly number[]; readonly margin: number; readonly rival: number };
  /** The weakest held-out cell a/b = label with a ≠ 0, its strongest rival, its margin and the parts of it. */
  readonly weakest: {
    readonly a: number;
    readonly b: number;
    readonly label: number;
    readonly rival: number;
    readonly margin: number;
    /** task, bias, a-part, b-part, rest. */
    readonly parts: readonly [number, number, number, number, number];
  };
  readonly minMargin: { readonly train: number; readonly held: number };
  /** Mean lift of the label by the a, b and rest parts over the training and held-out cells with a ≠ 0. */
  readonly lift: { readonly train: Triple; readonly held: Triple };
  readonly units: UnitSummary;
  readonly curve: {
    readonly epochs: readonly number[];
    readonly heldLoss: readonly number[];
    /** Runs of epochs with a wrong answer in either half, inclusive. */
    readonly misses: readonly (readonly [number, number])[];
    /** The most wrong answers, over both halves, at any epoch of each run of misses. */
    readonly missWrong: readonly number[];
    readonly firstBelow: number | null;
    readonly belowFrom: number | null;
  };
}

export interface TracedUnit {
  readonly unit: number;
  readonly readings: readonly { readonly k: Triple; readonly conc: Triple; readonly align: number }[];
  /** signals[epoch][0, 1, 2] = u, v, w at notches 0, …, 95 of the discrete logarithm. */
  readonly signals: readonly (readonly [readonly number[], readonly number[], readonly number[]])[];
}

export interface Runs {
  readonly modulus: number;
  readonly half: number;
  readonly certificate: number;
  readonly seeds: readonly SeedRun[];
  readonly traced: { readonly seed: number; readonly epochs: readonly number[]; readonly summaries: readonly UnitSummary[]; readonly units: readonly TracedUnit[] };
  /** held[a·96 + b − 1] = "1" for the held-out cells of the traced seed. */
  readonly held: string;
}

export const runs = data as unknown as Runs;
