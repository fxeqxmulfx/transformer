// Frames of "Two passes" (capri_centi_image_recognize/two_pass_model.cpp: Layout, encode, stream;
// Lean: Transformer.CapriCenti.TwoPass.Layout and Model). The toy 7 has 3 × 3 tiles, so its main
// stream holds 9 + 5 = 14 rows. Pass 1 reads each tile alone and keeps the RMS-normalized output
// of its last pixel as the tile's row. Pass 2 runs the main stream, and a fork per tile over the
// rows before the tile's row followed by the tile's own pixels.
import { toyGrid } from "./two-pass-tiles.ts";

export type Order = "recognize" | "draw";

export type Slot = { readonly kind: "token"; readonly label: string } | { readonly kind: "tile"; readonly tile: number };

const tileSlots = (tiles: number): Slot[] => Array.from({ length: tiles }, (_, tile) => ({ kind: "tile", tile }));
const token = (label: string): Slot => ({ kind: "token", label });

/** The main stream of a picture with `tiles` tiles, digit `digit`, in either order. */
export function mainStream(order: Order, tiles = toyGrid * toyGrid, digit = "7"): Slot[] {
  return order === "recognize"
    ? [token("IMAGE"), ...tileSlots(tiles), token("END_IMAGE"), token("TEXT"), token(digit), token("END_TEXT")]
    : [token("TEXT"), token(digit), token("END_TEXT"), token("IMAGE"), ...tileSlots(tiles), token("END_IMAGE")];
}

/** N, the rows before IMAGE. */
export function opening(order: Order): number {
  return order === "draw" ? 3 : 0;
}

/** The main row of tile j; fork j sees the rows before it. */
export function tileRow(order: Order, tile: number): number {
  return opening(order) + 1 + tile;
}

export function slotLabel(slot: Slot): string {
  return slot.kind === "token" ? slot.label : `T${slot.tile}`;
}

/** What main row t predicts: the next token, or the first pixel of the next tile. */
export function mainTarget(stream: readonly Slot[], t: number): string | undefined {
  const next = stream[t + 1];
  if (!next) return undefined;
  return next.kind === "tile" ? `pixel 0 of T${next.tile}` : next.label;
}

export type PassFrame =
  | { readonly kind: "skeleton" }
  | { readonly kind: "encode-one"; readonly tile: number }
  | { readonly kind: "encode-all" }
  | { readonly kind: "targets" }
  | { readonly kind: "fork"; readonly order: Order; readonly tile: number }
  | { readonly kind: "own-row"; readonly tile: number }
  | { readonly kind: "all-forks" }
  | { readonly kind: "scale" };

export const passFrames: readonly PassFrame[] = [
  { kind: "skeleton" },
  { kind: "encode-one", tile: 4 },
  { kind: "encode-all" },
  { kind: "targets" },
  { kind: "fork", order: "recognize", tile: 4 },
  { kind: "own-row", tile: 4 },
  { kind: "all-forks" },
  { kind: "fork", order: "draw", tile: 4 },
  { kind: "scale" },
];

export function frameOrder(frame: PassFrame): Order {
  return frame.kind === "fork" ? frame.order : "recognize";
}

/** The tile a frame looks at, if any. */
export function frameTile(frame: PassFrame): number | undefined {
  return frame.kind === "encode-one" || frame.kind === "fork" || frame.kind === "own-row" ? frame.tile : undefined;
}

export type SlotState = "token" | "empty" | "row";

/** Whether a tile's row exists yet in the frame: pass 1 fills them all at once. */
export function slotState(frame: PassFrame, slot: Slot): SlotState {
  if (slot.kind === "token") return "token";
  if (frame.kind === "skeleton") return "empty";
  if (frame.kind === "encode-one") return slot.tile === frame.tile ? "row" : "empty";
  return "row";
}

/** Whether main row t is a key of the frame's fork: the rows before the fork's tile row. */
export function seenByFork(frame: PassFrame, t: number): boolean {
  const tile = frameTile(frame);
  if (tile === undefined || frame.kind === "encode-one") return false;
  return t < tileRow(frameOrder(frame), tile);
}

/** Pixel predictions of one picture: the main stream gives each tile's first pixel, the forks the other 80. */
export function pixelPredictions(tiles: number) {
  return { main: tiles, forks: tiles * 80, total: tiles * 81 };
}
