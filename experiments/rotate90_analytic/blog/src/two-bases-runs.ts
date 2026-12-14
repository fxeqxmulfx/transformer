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

/** The best writing of a function of (x, c, q): its coordinates, its bases (W waves, C characters, V values, one letter per coordinate) and the share of the power its largest terms hold. */
export interface Writing {
  readonly coordinates: string;
  readonly bases: string;
  readonly share: number;
}

/** What `bases` reads of the last model: where the scores' rest lives and who writes it. */
export interface Rest {
  readonly step: number;
  /** The rest of G(x, c, q) over G's power. */
  readonly restShare: number;
  /** The best of 135 writings of the scores and of their rest, by their largest 1,000 and 10,000 of 912,673 terms. */
  readonly scoresWritings: { readonly top1000: Writing; readonly top10000: Writing };
  readonly restWritings: { readonly top1000: Writing; readonly top10000: Writing };
  /** The shares held by the best 1, 2, 4, 8, 16, 32 and 64 learned functions of each coordinate of (x, c, q). */
  readonly scoresLearned: { readonly x: readonly number[]; readonly c: readonly number[]; readonly q: readonly number[] };
  readonly restLearned: { readonly x: readonly number[]; readonly c: readonly number[]; readonly q: readonly number[] };
  /** On the hidden half: the accuracy and mean loss of the scores with parts of the ledger taken away, and the rest's power by how far below the answer the candidate scores. */
  readonly needs: {
    readonly variants: readonly string[];
    readonly accuracy: readonly number[];
    readonly loss: readonly number[];
    readonly bands: { readonly below: readonly number[]; readonly power: readonly number[]; readonly cells: readonly number[] };
  };
  /** Each write at c: its share of the scores and of their rest, and its own rest over its power. */
  readonly writes: { readonly restShare: number; readonly writes: readonly { readonly write: string; readonly scores: number; readonly rest: number; readonly own: number }[] };
  /** The units of the last feed-forward layer. */
  readonly units: {
    /** The last layer's rest over its power. */
    readonly lastRest: number;
    /** Of the units' input variance over the triples: the share that is a function of (x, c), and of x plus a function of c. */
    readonly quotient: number;
    readonly additive: number;
    /** The share of the rest carried by the 16 units that carry the most. */
    readonly top16: number;
    readonly columns: readonly string[];
    /** Per unit, largest share of the rest first: rest, scores, additive, and the best wave and best character shares of its input's function of x and of c. */
    readonly units: readonly (readonly number[])[];
  };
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
  /** What `bases` reads of the last model. */
  readonly rest: Rest;
  /** The fewest and the most of the 96 triples of one pair (x, c) that the training half holds. */
  readonly pairCoverage: readonly [number, number];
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
