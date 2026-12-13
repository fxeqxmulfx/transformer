import type { Point } from "../dirichlet.ts";

/** A number with a true minus sign, `digits` decimals, and no "−0". */
export function signed(value: number, digits = 2) {
  const text = value.toFixed(digits);
  return (Number(text) === 0 ? (0).toFixed(digits) : text).replace("-", "−");
}

/** A complex number x + iy as text. */
export function complex({ x, y }: Point) {
  const imaginary = signed(Math.abs(y));
  return `${signed(x)} ${y < 0 && Number(imaginary) !== 0 ? "−" : "+"} ${imaginary}i`;
}

/** A whole number in superscript digits, for powers. */
export function superscript(n: number) {
  return String(n).replace(/\d/g, (digit) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(digit)]);
}

/** A whole number in subscript digits, for indices. */
export function subscript(n: number) {
  return String(n).replace(/\d/g, (digit) => "₀₁₂₃₄₅₆₇₈₉"[Number(digit)]);
}

/** SVG coordinates: the imaginary axis points up. */
export const svg = ({ x, y }: Point) => ({ x, y: -y });

/** A path through `points`, in SVG coordinates. */
export function polyline(points: readonly Point[]) {
  return points.map((point, i) => `${i ? "L" : "M"}${svg(point).x.toFixed(4)} ${svg(point).y.toFixed(4)}`).join(" ");
}

/** Slow at both ends: 0 ↦ 0, 1 ↦ 1. */
export function ease(t: number) {
  return t * t * (3 - 2 * t);
}
