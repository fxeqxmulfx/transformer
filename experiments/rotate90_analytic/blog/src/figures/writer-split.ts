// The whole-writer validation split of digit_holdout (capri_centi_image_recognize/sd19.hpp) on a
// toy pool of ten writers. The loader orders writers by a Mersenne Twister seeded with 17; the toy
// order below is made up. The subset-sum walk, its stopping rule and the trace back are the
// loader's own.

export interface Writer {
  readonly name: string;
  readonly images: number;
}

/** Ten toy writers in file order: 95 images. */
export const toyWriters: readonly Writer[] = [
  { name: "A", images: 9 },
  { name: "B", images: 14 },
  { name: "C", images: 6 },
  { name: "D", images: 11 },
  { name: "E", images: 8 },
  { name: "F", images: 13 },
  { name: "G", images: 5 },
  { name: "H", images: 10 },
  { name: "I", images: 7 },
  { name: "J", images: 12 },
];

/** An illustrative shuffled order of the toy writers, by name. */
export const toyOrder = ["D", "G", "A", "J", "C", "H", "B", "F", "I", "E"] as const;

/** The nearest whole number to 20% of the pool, as the loader rounds it. */
export function validationTarget(total: number): number {
  return Math.floor((total + 2) / 5);
}

export interface SplitWalk {
  readonly target: number;
  /** reached[i] lists the totals reachable after the first i + 1 writers of the order. */
  readonly reached: readonly (readonly number[])[];
  /** The writers, in walk order, whose images form the validation set. */
  readonly heldOut: readonly string[];
  /** The trace back from the target: each held-out writer, the total it first reached and the total before it. */
  readonly trace: readonly { readonly writer: Writer; readonly to: number; readonly from: number }[];
}

/** The 0/1 subset-sum walk: stop as soon as the target total is reachable, then trace back. */
export function splitWalk(writers: readonly Writer[]): SplitWalk {
  const total = writers.reduce((sum, writer) => sum + writer.images, 0);
  const target = validationTarget(total);
  const parent = new Array<number>(target + 1).fill(-1);
  parent[0] = 0;
  const reached: number[][] = [];
  for (let i = 0; i < writers.length && parent[target] < 0; ++i) {
    const count = writers[i].images;
    for (let n = target; n >= count; --n) if (parent[n] < 0 && parent[n - count] >= 0) parent[n] = i;
    reached.push(parent.flatMap((owner, n) => (owner >= 0 ? [n] : [])));
  }
  if (parent[target] < 0) throw new Error("No whole-writer subset matches the validation size");
  const trace: { writer: Writer; to: number; from: number }[] = [];
  for (let n = target; n > 0; n -= writers[parent[n]].images) {
    const writer = writers[parent[n]];
    trace.push({ writer, to: n, from: n - writer.images });
  }
  return { target, reached, heldOut: trace.map((step) => step.writer.name).reverse(), trace };
}

const ordered = toyOrder.map((name) => toyWriters.find((writer) => writer.name === name)!);
export const toyWalk = splitWalk(ordered);

export type SplitFrame =
  | { readonly kind: "file-order" }
  | { readonly kind: "shuffled" }
  | { readonly kind: "walk"; readonly writer: number }
  | { readonly kind: "trace" }
  | { readonly kind: "real" };

export const splitFrames: readonly SplitFrame[] = [
  { kind: "file-order" },
  { kind: "shuffled" },
  ...toyWalk.reached.map((_, writer) => ({ kind: "walk", writer }) as const),
  { kind: "trace" },
  { kind: "real" },
];

export function orderedWriters(frame: SplitFrame): readonly Writer[] {
  return frame.kind === "file-order" ? toyWriters : ordered;
}

/** Totals reachable at a frame, and the ones its writer added. */
export function reachedAt(frame: SplitFrame): { readonly all: readonly number[]; readonly fresh: readonly number[] } {
  if (frame.kind === "file-order" || frame.kind === "shuffled") return { all: [0], fresh: [] };
  const last = toyWalk.reached.length - 1;
  const index = frame.kind === "walk" ? frame.writer : last;
  const all = toyWalk.reached[index];
  const before = index > 0 ? toyWalk.reached[index - 1] : [0];
  return { all, fresh: frame.kind === "walk" ? all.filter((n) => !before.includes(n)) : [] };
}

/** The SD19 pool of HSF 0, 1, 2, 3, 6 and 7, counted from NIST's writer manifests. */
export const sd19Pool = { writers: 3079, images: 344_307, fewest: 11, most: 213, hsf4: 58_646 } as const;
