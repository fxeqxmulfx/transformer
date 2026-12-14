/**
 * The Capri-Milli `(a / b + c) mod 97` runs with 500 pairs (x, c) held out whole: every triple of
 * those pairs is hidden, the same four blocks and recipe as the hold cohort but the whole schedule
 * of 2,000 epochs, at several peak rates and weight decays, as `capri-milli-mixed pairs-figures`
 * exports them to `two-bases-pairs.json`.
 */
import data from "./two-bases-pairs.json";

export interface PairsHalf {
  readonly loss: number;
  readonly accuracy: number;
}

/** Where one saved model of a run stands: the shares of its scores, from `analyze`. */
export interface PairsRoad {
  readonly update: number;
  /** The share of the scores' mean square carried by the 4, 8 and 12 largest waves of x. */
  readonly waves4: number;
  readonly waves8: number;
  readonly waves12: number;
  /** The same of the 6 largest characters of x. */
  readonly characters6: number;
  /** The additive clock's share of the scores' mean square. */
  readonly clock: number;
  /** How many triples of the whole hidden half, the hidden pairs among them, the model answers wrong. */
  readonly wrong: number;
  /** The held-out accuracy of the other hidden triples and that of the hidden pairs, of the report at the same update, or of the whole halves at the end. */
  readonly held: number | null;
  readonly pairs: number | null;
}

export interface PairsRun {
  readonly rate: number;
  readonly decay: number;
  readonly seed: number;
  /** How many pairs (x, c) the run hid whole. */
  readonly hide: number;
  readonly log: {
    /** `[update, held, pairs]`: the held-out accuracy of the other hidden triples and that of the hidden pairs, at the reports where either moved. */
    readonly path: readonly (readonly [number, number, number])[];
    /** The first reports with 90% of the other hidden triples right, 10% and 99% of the hidden pairs right, and the pairs' accuracy at the first. */
    readonly first: {
      readonly held90: number | null;
      readonly pairsAtHeld90: number | null;
      readonly pairs10: number | null;
      readonly pairs99: number | null;
    };
    /** The best hidden-pair accuracy of any report. */
    readonly bestPairs: number;
    /** The reports at the updates of the analyzed models, `[update, held, pairs]`. */
    readonly at: readonly (readonly [number, number, number])[];
    /** The whole halves at the end: seen, the other hidden triples, the hidden pairs. */
    readonly end: { readonly update: number; readonly seen: PairsHalf; readonly held: PairsHalf; readonly pairs: PairsHalf };
  };
  /** One reading per analyzed model, by update; the last is the end. */
  readonly roads: readonly PairsRoad[];
}

export interface Pairs {
  readonly half: number;
  readonly batch: number;
  readonly runs: readonly PairsRun[];
}

export const pairs = data as unknown as Pairs;
