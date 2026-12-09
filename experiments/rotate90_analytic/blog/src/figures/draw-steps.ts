// Frames of "Drawing, one tile at a time" (capri_centi_image_recognize/two_pass_draw.cpp; the notes'
// §8). After TEXT, the digit, END_TEXT and IMAGE, the IMAGE row samples the first tile's first pixel.
// Each tile's fork samples the rest of its pixels; a place an earlier tile already drew is copied
// from the canvas, not sampled. Pass 1 then reads the finished tile, and its row joins the stream.
// After the last tile END_IMAGE follows by layout, and the 25 × 25 canvas is cropped to 24 × 24.
import { freshPixels, padded, predictionCounts, tilePixel, tilePixels, toyGrid } from "./two-pass-tiles.ts";

export type DrawFrame =
  | { readonly kind: "prompt" }
  | { readonly kind: "seed"; readonly tile: number }
  | { readonly kind: "fork"; readonly tile: number }
  | { readonly kind: "encode"; readonly tile: number }
  | { readonly kind: "through"; readonly tile: number }
  | { readonly kind: "end" }
  | { readonly kind: "crop" }
  | { readonly kind: "scale" };

const tiles = toyGrid * toyGrid;

export const drawFrames: readonly DrawFrame[] = [
  { kind: "prompt" },
  { kind: "seed", tile: 0 },
  { kind: "fork", tile: 0 },
  { kind: "encode", tile: 0 },
  { kind: "seed", tile: 1 },
  { kind: "fork", tile: 1 },
  { kind: "encode", tile: 1 },
  { kind: "through", tile: 3 },
  { kind: "through", tile: tiles - 1 },
  { kind: "end" },
  { kind: "crop" },
  { kind: "scale" },
];

/** Tiles whose rows are in the stream. */
export function encodedTiles(frame: DrawFrame): number {
  switch (frame.kind) {
    case "prompt":
      return 0;
    case "seed":
    case "fork":
      return frame.tile;
    case "encode":
    case "through":
      return frame.tile + 1;
    default:
      return tiles;
  }
}

/** The predictions (tile, pixel) made so far, and which of them the frame makes. */
function progress(frame: DrawFrame): { readonly done: (j: number, k: number) => boolean; readonly now: (j: number, k: number) => boolean } {
  if (frame.kind === "seed")
    return { done: (j, k) => j < frame.tile || (j === frame.tile && k === 0), now: (j, k) => j === frame.tile && k === 0 };
  if (frame.kind === "fork") return { done: (j) => j <= frame.tile, now: (j, k) => j === frame.tile && k > 0 };
  const finished = frame.kind === "prompt" ? 0 : encodedTiles(frame);
  return { done: (j) => j < finished, now: () => false };
}

export type PlaceState = "empty" | "drawn" | "sampled" | "copied";

/** The state of every place of the 25 × 25 canvas in a frame, with the running counts. */
export function canvasState(frame: DrawFrame) {
  const side = padded(24);
  const fresh = freshPixels(toyGrid);
  const { done, now } = progress(frame);
  const states: PlaceState[][] = Array.from({ length: side }, () => new Array<PlaceState>(side).fill("empty"));
  let sampled = 0;
  let copied = 0;
  for (let j = 0; j < tiles; j++)
    for (let k = 0; k < tilePixels; k++) {
      if (!done(j, k)) continue;
      const { y, x } = tilePixel(toyGrid, j, k);
      if (fresh[j][k]) sampled += 1;
      else copied += 1;
      if (now(j, k)) states[y][x] = fresh[j][k] ? "sampled" : "copied";
      else if (states[y][x] === "empty") states[y][x] = "drawn";
    }
  return { states, sampled, copied };
}

export const toyDrawCounts = predictionCounts(toyGrid);
export const digitDrawCounts = predictionCounts(16);
