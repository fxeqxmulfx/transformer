// One pair of channels turns by its position. The query sits at position s and the key at
// position t; the key's contents sit at angle phi from the query's before any turning.

export interface RotaryPair {
  readonly s: number;
  readonly t: number;
  readonly theta: number;
  readonly phi: number;
}

export type RotaryField = keyof RotaryPair;

export const rotaryDefault: RotaryPair = { s: 2, t: 9, theta: 0.5, phi: 0.9 };

export const rotaryLimits: Readonly<Record<RotaryField, readonly [number, number]>> = {
  s: [0, 20],
  t: [0, 20],
  theta: [0.05, 1.2],
  phi: [0, Math.PI],
};

export const rotaryFields: readonly { readonly field: RotaryField; readonly label: string; readonly step: number }[] = [
  { field: "s", label: "Query position s", step: 1 },
  { field: "t", label: "Key position t", step: 1 },
  { field: "theta", label: "Turn per position θ", step: 0.01 },
  { field: "phi", label: "Key contents φ", step: 0.01 },
];

/** Positions are whole numbers in range; the angle parameters are clamped to their range. */
export function clampRotary(field: RotaryField, value: number): number {
  const [low, high] = rotaryLimits[field];
  if (!Number.isFinite(value)) return rotaryDefault[field];
  const clamped = Math.min(high, Math.max(low, value));
  return field === "s" || field === "t" ? Math.round(clamped) : clamped;
}

export interface RotaryAngles {
  readonly query: number;
  readonly key: number;
  /** Angle between the rotated arrows, which is phi + (t − s) · theta. */
  readonly gap: number;
  /** The score is cos(gap): the dot product of two unit arrows. */
  readonly score: number;
}

export function rotaryAngles(pair: RotaryPair): RotaryAngles {
  const query = pair.s * pair.theta;
  const key = pair.phi + pair.t * pair.theta;
  const gap = key - query;
  return { query, key, gap, score: Math.cos(gap) };
}

/** The point at an angle on a circle, counter-clockwise from the right, with y pointing down in SVG. */
export function arrowEnd(angle: number, radius: number, center: number): { x: number; y: number } {
  return { x: center + radius * Math.cos(angle), y: center - radius * Math.sin(angle) };
}
