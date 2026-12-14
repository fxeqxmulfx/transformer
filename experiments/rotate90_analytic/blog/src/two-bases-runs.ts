/**
 * The Capri-Milli `(a / b + c) mod 97` hold cohort: four blocks of width 128, AdamW at peak rate
 * 10⁻², no weight decay, batches of 2,048, ten seeds stopped after 100 epochs above 99% held-out,
 * as `capri-milli-mixed figures` exports it to `two-bases-runs.json`.
 */
import data from "./two-bases-runs.json";

/** A frequency from 1 to 48 and its share. */
export type Best = readonly [number, number];

export interface Half {
  readonly accuracy: number;
  readonly loss: number;
  readonly leastMargin: number;
  /** The mean lift of the answer by each of the nine parts, in the order of `partNames`. */
  readonly lift: readonly number[];
}

export interface Clock {
  readonly margin: number;
  /** The clock's share of the scores' mean square. */
  readonly share: number;
  /** The same without the answer's own value, the shape of the clock. */
  readonly shapeShare: number;
  /** The clock's weights at the frequencies 1 to 48 of its basis. */
  readonly weights: readonly number[];
}

/** The readings of one saved model, from `analyze`. */
export interface Reading {
  readonly update: number;
  readonly epoch: number;
  readonly seen: Half;
  readonly held: Half;
  /** The share answered of the triples with a = 0, whose answer is c. */
  readonly quotientZero: { readonly seen: number; readonly held: number };
  /** The hidden triple with the smallest margin: its answer, strongest rival, margin and the parts of it. */
  readonly weakest: {
    readonly a: number;
    readonly b: number;
    readonly c: number;
    readonly answer: number;
    readonly rival: number;
    readonly margin: number;
    readonly parts: readonly number[];
  };
  readonly partNames: readonly string[];
  readonly partShares: readonly number[];
  /** Shares of the scores' mean square that are a function of (x, c, q), of (x, q − c), of (c, q − x), and unchanged by one common scaling. */
  readonly profiles: { readonly quotient: number; readonly quotientShift: number; readonly shiftQuotient: number; readonly scaled: number };
  /** The additive clock F(q − s). */
  readonly clock: Clock;
  /** The Dirichlet clock M(log(q − c) − log x). */
  readonly dirichlet: Clock;
  /** The share of the scores carried by each character and each additive wave of x, and per character the share of its table of (c, q) that is a function of q − c. */
  readonly through: { readonly characters: readonly number[]; readonly waves: readonly number[]; readonly shifted: readonly number[] };
  /** At the position of b, after the table and after each write: the share of the stream that is a function of x, and that function's best character and wave. */
  readonly positionB: readonly { readonly at: string; readonly explained: number; readonly character: Best | null; readonly wave: Best | null }[];
  /** The 97 normalized rows' shares at each character and each wave. */
  readonly table: { readonly characters: readonly number[]; readonly waves: readonly number[] };
}

export interface SeedRun {
  readonly seed: number;
  readonly log: {
    /** [epoch, held-out accuracy] every 1,000 updates, on 16,384 sampled triples. */
    readonly curve: readonly (readonly [number, number])[];
    /** The streak above 99% that stopped the run: its first and last report, in updates and epochs. */
    readonly hold: { readonly from: number; readonly to: number; readonly fromEpoch: number; readonly toEpoch: number } | null;
    /** Both whole halves at the end of the run, on the GPU. */
    readonly end: {
      readonly update: number;
      readonly epoch: number;
      readonly seen: { readonly loss: number; readonly accuracy: number };
      readonly held: { readonly loss: number; readonly accuracy: number };
    };
  };
  /** The readings at the end of the run, in binary64. */
  readonly final: Reading;
  /** The readings of the snapshots saved during training, when the seed has them. */
  readonly snapshots?: readonly Reading[];
}

export interface Runs {
  readonly triples: number;
  readonly half: number;
  readonly batch: number;
  /** ln 2 / 451,632: a held-out loss below it makes every hidden answer right. */
  readonly certificate: number;
  readonly seeds: readonly SeedRun[];
}

export const runs = data as unknown as Runs;
