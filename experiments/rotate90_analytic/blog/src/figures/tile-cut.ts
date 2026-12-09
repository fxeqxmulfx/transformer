// Frames of "Cutting the picture": the toy 7 padded to 25 × 25, its 3 × 3 tiles, both snakes,
// how often each place is predicted, and the real 128 × 128 digit.
import { coverCounts, digitGrid, predictionCounts, stride, tileCell, tileOffset, tilePixels, toyGrid } from "./two-pass-tiles.ts";

export type TileCutFrame =
  | { readonly kind: "picture" }
  | { readonly kind: "pad" }
  | { readonly kind: "grid" }
  | { readonly kind: "tile-order" }
  | { readonly kind: "pixel-order" }
  | { readonly kind: "cover"; readonly tiles: number }
  | { readonly kind: "digit" };

export const tileCutFrames: readonly TileCutFrame[] = [
  { kind: "picture" },
  { kind: "pad" },
  { kind: "grid" },
  { kind: "tile-order" },
  { kind: "pixel-order" },
  { kind: "cover", tiles: 1 },
  { kind: "cover", tiles: 2 },
  { kind: "cover", tiles: 5 },
  { kind: "cover", tiles: 9 },
  { kind: "digit" },
];

/** The tile whose pixel snake the figure draws: the middle one. */
export const shownTile = 4;

/** Centre of tile j, in pixel units of the padded image. */
export function tileCentre(n: number, j: number) {
  const cell = tileCell(n, j);
  return { x: stride * cell.x + 4.5, y: stride * cell.y + 4.5 };
}

/** SVG points through the centres of the tiles in reading order. */
export function tilePath(n: number): string {
  return Array.from({ length: n * n }, (_, j) => tileCentre(n, j))
    .map((p) => `${p.x},${p.y}`)
    .join(" ");
}

/** SVG points through the centres of tile j's pixels in reading order. */
export function pixelPath(n: number, j: number): string {
  const cell = tileCell(n, j);
  return Array.from({ length: tilePixels }, (_, k) => tileOffset(k))
    .map((o) => `${stride * cell.x + o.x + 0.5},${stride * cell.y + o.y + 0.5}`)
    .join(" ");
}

/** Predictions after the first `tiles` tiles, split into new places and repeats. */
export function coverSummary(n: number, tiles: number) {
  const counts = coverCounts(n, tiles).flat();
  const predictions = counts.reduce((sum, c) => sum + c, 0);
  const fresh = counts.filter((c) => c > 0).length;
  return { predictions, fresh, repeated: predictions - fresh };
}

export const toyCounts = predictionCounts(toyGrid);
export const digitCounts = predictionCounts(digitGrid);
