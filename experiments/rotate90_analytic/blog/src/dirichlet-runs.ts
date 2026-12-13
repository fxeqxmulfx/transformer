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

/**
 * Row 0 and candidate 0 on one checkpoint. A score is the sum of three terms, ordered a, b, block:
 * ⟨r_a, r_q⟩, ⟨J r_b, r_q⟩ and g⟨RMSNorm(Down · SiLU(Up · x₀)), r_q⟩.
 */
export interface RowZero {
  /** The smallest margin over the cells (0, b), whose answer is 0. */
  readonly margin: number;
  /** The mean over b of candidate 0's lead over the strongest rival of (0, b), in each term. */
  readonly lead: Triple;
  /** The identity vote: over the cells with a ≠ 0 and b ≠ 1, the mean of s(a) − mean over q ≠ 0 of s(q), in each term. */
  readonly vote: Triple;
  /** |mean of the nonzero rows r_q|² / 128, their mean pairwise cosine, and cos(r_0, that mean). */
  readonly axis: number;
  readonly cosine: number;
  readonly zeroCos: number;
  /** The frequencies k ≥ 1 carrying at least 5% of the nonzero rows' power without the constant, the dimension of the span of their waves Σ_q cos(2πk · log q / 96) r_q and Σ_q sin(…) r_q, and r_0's share of power in that span. */
  readonly frequencies: readonly number[];
  readonly dimension: number;
  readonly share: number;
  /** On the rows a ≠ 0: the smallest z_answer − z_0, and the number of cells where 0 is the strongest rival. */
  readonly below: number;
  readonly zeroRival: number;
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
  /** Row 0 and candidate 0 at epoch 0 and at the stop. */
  readonly rowZero: { readonly start: RowZero; readonly stop: RowZero };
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
