// Frames of "Where does each row sit?" (capri_centi_image_recognize/two_pass_model.cpp, Layout;
// Lean: Transformer.CapriCenti.TwoPass.Layout, mainPoint and pixelPoint). A token at main row t
// sits at (t, t); pixel (y, x) of the padded picture at (N + 1 + y, N + 1 + x), N the rows before
// IMAGE; a tile's row at its last pixel. Pass 1 places a tile's pixels at in-tile coordinates.
import { digitGrid, padded, tilePixel, digitSide } from "./two-pass-tiles.ts";
import { mainStream, opening } from "./two-passes.ts";
import type { Order } from "./two-passes.ts";

export interface Place {
  readonly row: number;
  readonly column: number;
}

export type PlaceFrame = "tokens" | "pixels" | "neighbours" | "tile-rows" | "text-after" | "draw" | "pass-one";
export const placeFrames: readonly PlaceFrame[] = ["tokens", "pixels", "neighbours", "tile-rows", "text-after", "draw", "pass-one"];

export function placeOrder(frame: PlaceFrame): Order {
  return frame === "draw" ? "draw" : "recognize";
}

export const pictureSide = padded(digitSide);

/** Pixel (y, x) of the padded picture. */
export function pixelPlace(order: Order, y: number, x: number): Place {
  const shift = opening(order) + 1;
  return { row: shift + y, column: shift + x };
}

/** The row of tile j: at the place of its last pixel, number 80. */
export function tileRowPlace(order: Order, tile: number): Place {
  const last = tilePixel(digitGrid, tile, 80);
  return pixelPlace(order, last.y, last.x);
}

/** The tokens of a digit's main stream with their rows, each at (t, t). */
export function tokenPlaces(order: Order): { readonly label: string; readonly place: Place }[] {
  return mainStream(order, digitGrid * digitGrid, "digit").flatMap((slot, t) =>
    slot.kind === "token" ? [{ label: slot.label, place: { row: t, column: t } }] : [],
  );
}

export function tileRowPlaces(order: Order): Place[] {
  return Array.from({ length: digitGrid * digitGrid }, (_, j) => tileRowPlace(order, j));
}

/** The pixel the figure follows, and its neighbours one column right and one row down. */
export const shownPixel = { y: 40, x: 60 };

export function offset(a: Place, b: Place): Place {
  return { row: b.row - a.row, column: b.column - a.column };
}
