// Capri-Centi's typed stream: which row gets which rotary position, and who can see whom.
//
// Reference: src/Transformer/CapriCenti/Stream.lean (globalPoint, tilePoint, openImage, advance)
// and 598a48881:experiments/capri_centi_image_recognize/README.md, "One typed stream" and "Checkerboard
// scheduling". Text and controls sit on the diagonal (i, i). An IMAGE opener at row r sets the
// origin N = r + 1, and window (gy, gx) gets (N + gy, N + gx). A pixel (y, x) of a window that
// is entered when the prefix holds L rows gets (L + y, L + x).

export type Segment = { kind: 'text'; tokens: number } | { kind: 'image'; gridRows: number; gridCols: number };

export type WindowOrder = 'raster' | 'checkerboard';

export type RowKind = 'text' | 'imageBegin' | 'window' | 'imageEnd';

export interface StreamRow {
  /** Causal row index: the position of the row in the sequence. */
  index: number;
  kind: RowKind;
  /** Rotary position on the two axes. */
  pos: [number, number];
  /** Segment number in the input list. */
  segment: number;
  /** For a window: its grid cell and the order in which it is visited (0 = first). */
  grid?: [number, number];
  visit?: number;
  /** For a window: the prefix length when its tile is entered. Pixels use it as their origin. */
  entryLength?: number;
  /** Image number, counted from the first image. */
  image?: number;
}

/** The order in which windows of a grid are visited. Checkerboard reads all even cells, then all odd. */
export function windowVisitOrder(rows: number, cols: number, order: WindowOrder): [number, number][] {
  const cells: [number, number][] = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) cells.push([r, c]);
  if (order === 'raster') return cells;
  return [
    ...cells.filter(([r, c]) => (r + c) % 2 === 0),
    ...cells.filter(([r, c]) => (r + c) % 2 === 1),
  ];
}

/** Lay out a list of segments as rows with their rotary positions, following the Lean stream. */
export function layoutStream(segments: readonly Segment[], order: WindowOrder): StreamRow[] {
  const rows: StreamRow[] = [];
  let image = 0;
  segments.forEach((segment, segmentIndex) => {
    if (segment.kind === 'text') {
      for (let t = 0; t < segment.tokens; t++) {
        const index = rows.length;
        rows.push({ index, kind: 'text', pos: [index, index], segment: segmentIndex });
      }
      return;
    }
    const opener = rows.length;
    rows.push({ index: opener, kind: 'imageBegin', pos: [opener, opener], segment: segmentIndex, image });
    const origin = opener + 1;
    windowVisitOrder(segment.gridRows, segment.gridCols, order).forEach(([gr, gc], visit) => {
      const index = rows.length;
      rows.push({
        index,
        kind: 'window',
        pos: [origin + gr, origin + gc],
        segment: segmentIndex,
        grid: [gr, gc],
        visit,
        entryLength: index,
        image,
      });
    });
    const end = rows.length;
    rows.push({ index: end, kind: 'imageEnd', pos: [end, end], segment: segmentIndex, image });
    image += 1;
  });
  return rows;
}

/**
 * Pixel positions inside one window. The window's own origin is its entry length L, so pixel
 * (y, x) of that window sits at (L + y, L + x), whatever the window's grid cell is.
 */
export function pixelPosition(entryLength: number, y: number, x: number): [number, number] {
  return [entryLength + y, entryLength + x];
}

/** Offset between two rows on each axis, as LeRoPE uses it (query minus key). */
export function offset(a: StreamRow, b: StreamRow): [number, number] {
  return [a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]];
}

export type PixelOrder = 'raster' | 'snake';

/** Visit order of the pixels of one h × w window: raster reads every row left to right, snake alternates. */
export function pixelVisitOrder(h: number, w: number, order: PixelOrder): [number, number][] {
  const cells: [number, number][] = [];
  for (let y = 0; y < h; y++) {
    const xs = order === 'raster' || y % 2 === 0 ? [...Array(w).keys()] : [...Array(w).keys()].reverse();
    for (const x of xs) cells.push([y, x]);
  }
  return cells;
}
