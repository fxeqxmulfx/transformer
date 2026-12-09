// Two-axis LeRoPE of one Capri-Centi head (capri_centi_image_recognize/two_pass_model.cpp, angles):
// head width 16 gives 8 split-half bands. Band j turns with the row when j is even and with the
// column when j is odd; both bands of a pair share the base speed 10000^(−(j − j mod 2)/8), and
// each band's speed is multiplied by its own learned e^δ.

export const headWidth = 16;
export const bands = headWidth / 2;

export function bandAxis(band: number): "row" | "column" {
  return band % 2 === 0 ? "row" : "column";
}

/** Radians per pixel of a band, with its learned log-offset δ. */
export function bandSpeed(band: number, delta = 0, width = headWidth): number {
  const base = band - (band % 2);
  return Math.exp(delta - (base * 2 * Math.log(10000)) / width);
}

export interface Offset {
  /** Key position minus query position, in pixels. */
  readonly rows: number;
  readonly columns: number;
}

/** The angle by which a band turns the key relative to the query. */
export function bandAngle(band: number, offset: Offset, delta = 0, width = headWidth): number {
  return (bandAxis(band) === "row" ? offset.rows : offset.columns) * bandSpeed(band, delta, width);
}

export interface LeropeFrame extends Offset {
  /** Learned log-offsets that differ from zero, by band. */
  readonly deltas?: Readonly<Record<number, number>>;
}

export const leropeFrames: readonly LeropeFrame[] = [
  { rows: 0, columns: 0 },
  { rows: 0, columns: 1 },
  { rows: 0, columns: 2 },
  { rows: 0, columns: 3 },
  { rows: 0, columns: 7 },
  { rows: 0, columns: 64 },
  { rows: 1, columns: 0 },
  { rows: 5, columns: 3 },
  { rows: 0, columns: 3, deltas: { 3: Math.log(2) } },
];

export function frameAngles(frame: LeropeFrame): readonly number[] {
  return Array.from({ length: bands }, (_, band) => bandAngle(band, frame, frame.deltas?.[band] ?? 0));
}

/** A short decimal for a dial label: whole numbers as they are, others to three significant digits. */
export function radians(value: number): string {
  if (Number.isInteger(value)) return String(value);
  return Number(value.toPrecision(3)).toString();
}
