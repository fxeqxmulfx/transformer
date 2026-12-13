import { order, partialSums, wave } from "../dirichlet.ts";
import type { Point } from "../dirichlet.ts";

/** A number with a true minus sign, two decimals, and no "−0". */
export function signed(value: number, digits = 2) {
  const text = value.toFixed(digits);
  return (Number(text) === 0 ? (0).toFixed(digits) : text).replace("-", "−");
}

/** A complex number x + iy as text. */
export function complex({ x, y }: Point) {
  const imaginary = signed(Math.abs(y));
  return `${signed(x)} ${y < 0 && Number(imaginary) !== 0 ? "−" : "+"} ${imaginary}i`;
}

/** SVG coordinates: the imaginary axis points up. */
export const svg = ({ x, y }: Point) => ({ x, y: -y });

/** A path through `points`, in SVG coordinates. */
export function polyline(points: readonly Point[]) {
  return points.map((point, i) => `${i ? "L" : "M"}${svg(point).x.toFixed(4)} ${svg(point).y.toFixed(4)}`).join(" ");
}

/** A square view box around `points`, with a margin, the same for every frame of one wave. */
function box(points: readonly Point[]) {
  const xs = points.map(({ x }) => x);
  const ys = points.map(({ y }) => -y);
  const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const side = 1.2 * Math.max(right - left, bottom - top, 1);
  const [cx, cy] = [(left + right) / 2, (top + bottom) / 2];
  return { viewBox: `${cx - side / 2} ${cy - side / 2} ${side} ${side}`, unit: side / 100 };
}

/** Figure 1 at frequency k with `laid` of the 96 arrows laid tip to tail. */
export function rootsView(k: number, laid: number) {
  const sums = partialSums(k);
  const shown = sums.slice(0, laid + 1);
  return {
    corners: Array.from({ length: order }, (_, t) => svg(wave(1, t))),
    visited: new Set(Array.from({ length: laid }, (_, t) => (k * t) % order)),
    tip: svg(wave(k, Math.max(laid - 1, 0))),
    chain: polyline(shown),
    last: laid ? polyline(shown.slice(-2)) : "",
    sum: shown[laid],
    end: svg(shown[laid]),
    box: box(sums),
  };
}
