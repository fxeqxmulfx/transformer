// Geometry of the two-pass Capri-Centi tiles (capri_centi_image_recognize/two_pass_model.cpp,
// Geometry; Lean: Transformer.CapriCenti.TwoPass.Tiles). An image of side `side` is padded to
// 8n + 1, n = ⌈(side − 1)/8⌉, by repeating its last row and column, then cut into n × n tiles of
// 9 × 9 pixels whose neighbours share an edge. Tiles, and the pixels of a tile, are read in a
// snake: even rows left to right, odd rows right to left.

export const stride = 8;
export const tileSide = 9;
export const tilePixels = tileSide * tileSide;

export interface Cell {
  readonly y: number;
  readonly x: number;
}

/** Place i of row r of a snake over `length` places. */
export function snake(row: number, length: number, i: number): number {
  return row % 2 === 0 ? i : length - 1 - i;
}

/** Tiles across: ⌈(side − 1)/8⌉. */
export function grid(side: number): number {
  return Math.ceil((side - 1) / stride);
}

/** The padded side 8n + 1. */
export function padded(side: number): number {
  return stride * grid(side) + 1;
}

/** Tile j of an n × n grid, as its grid row and column. */
export function tileCell(n: number, j: number): Cell {
  const y = Math.floor(j / n);
  return { y, x: snake(y, n, j % n) };
}

/** Pixel k of a tile, as its row and column inside the tile. */
export function tileOffset(k: number): Cell {
  const y = Math.floor(k / tileSide);
  return { y, x: snake(y, tileSide, k % tileSide) };
}

/** Pixel k of tile j, as its row and column in the padded image. */
export function tilePixel(n: number, j: number, k: number): Cell {
  const cell = tileCell(n, j);
  const offset = tileOffset(k);
  return { y: stride * cell.y + offset.y, x: stride * cell.x + offset.x };
}

/** The place an image of side `side` shows at padded place c: the last row or column repeats. */
export function edge(side: number, c: number): number {
  return Math.min(c, side - 1);
}

/** For every tile, which of its 81 predictions is the first to reach its place. */
export function freshPixels(n: number): boolean[][] {
  const side = stride * n + 1;
  const seen = new Array<boolean>(side * side).fill(false);
  return Array.from({ length: n * n }, (_, j) =>
    Array.from({ length: tilePixels }, (_, k) => {
      const { y, x } = tilePixel(n, j, k);
      const fresh = !seen[y * side + x];
      seen[y * side + x] = true;
      return fresh;
    }),
  );
}

/** Predictions of a picture with n × n tiles: 81 per tile, split into fresh and repeated places. */
export function predictionCounts(n: number) {
  const fresh = freshPixels(n).flat().filter(Boolean).length;
  const total = n * n * tilePixels;
  return { total, fresh, repeated: total - fresh };
}

/** How many of the first `tiles` tiles cover each place of the padded image. */
export function coverCounts(n: number, tiles: number): number[][] {
  const side = stride * n + 1;
  const counts = Array.from({ length: side }, () => new Array<number>(side).fill(0));
  for (let j = 0; j < Math.min(tiles, n * n); j++)
    for (let k = 0; k < tilePixels; k++) {
      const { y, x } = tilePixel(n, j, k);
      counts[y][x] += 1;
    }
  return counts;
}

/** The SD19 digits: 128 pixels a side, 16 × 16 tiles. */
export const digitSide = 128;
export const digitGrid = grid(digitSide);

/**
 * A toy handwritten 7 of 24 × 24 bytes, 0 for ink and 255 for paper, drawn from two strokes.
 * Like a 128-pixel digit it pads by one row and column, to 25 = 3 · 8 + 1: three tiles across.
 */
export const toySide = 24;
export const toyGrid = grid(toySide);

function strokeDistance(p: Cell, a: Cell, b: Cell): number {
  const dy = b.y - a.y;
  const dx = b.x - a.x;
  const t = Math.max(0, Math.min(1, ((p.y - a.y) * dy + (p.x - a.x) * dx) / (dy * dy + dx * dx)));
  return Math.hypot(p.y - a.y - t * dy, p.x - a.x - t * dx);
}

const toyStrokes: readonly (readonly [Cell, Cell])[] = [
  [{ y: 4, x: 4 }, { y: 4, x: 18 }],
  [{ y: 4, x: 18 }, { y: 21, x: 9 }],
];

export const toyPicture: readonly (readonly number[])[] = Array.from({ length: toySide }, (_, y) =>
  Array.from({ length: toySide }, (_, x) => {
    const d = Math.min(...toyStrokes.map(([a, b]) => strokeDistance({ y, x }, a, b)));
    return Math.round(255 * Math.min(1, Math.max(0, d - 0.6)));
  }),
);

/** The toy picture padded to 25 × 25 by repeating its last row and column. */
export const toyPadded: readonly (readonly number[])[] = Array.from({ length: padded(toySide) }, (_, y) =>
  Array.from({ length: padded(toySide) }, (_, x) => toyPicture[edge(toySide, y)][edge(toySide, x)]),
);

/** The bytes of tile j of the padded toy, in reading order. */
export function toyTile(j: number): number[] {
  return Array.from({ length: tilePixels }, (_, k) => {
    const { y, x } = tilePixel(toyGrid, j, k);
    return toyPadded[y][x];
  });
}

/** Tiles of the toy whose 81 bytes repeat an earlier tile's: pass 1 reads each distinct tile once. */
export function toyDistinctTiles(): number {
  return new Set(Array.from({ length: toyGrid * toyGrid }, (_, j) => toyTile(j).join(","))).size;
}

/** A grey for a byte: 0 is ink, 255 is paper. */
export function grey(value: number): string {
  const level = Math.round(40 + (value / 255) * 205);
  return `rgb(${level}, ${level}, ${Math.min(255, level + 6)})`;
}
