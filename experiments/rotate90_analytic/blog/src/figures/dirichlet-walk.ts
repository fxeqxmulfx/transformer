import { logs, order, powers } from "../dirichlet.ts";
import type { Point } from "../dirichlet.ts";
import type { Lang } from "../i18n.ts";
import { ease, polyline, superscript, svg } from "./dirichlet-draw.ts";
import { dirichletText } from "./dirichlet-text.ts";

/**
 * Where remainder a sits, a fraction `byLog` of the way along the shorter arc from its natural
 * place, (a − 1)/96 of a turn, to its place by logarithm, log a/96 of a turn: the point χ₁(a).
 */
export function place(a: number, byLog: number, radius = 1): Point {
  const natural = (a - 1) / order;
  const shift = logs[a] / order - natural;
  const angle = 2 * Math.PI * (natural + byLog * (shift - Math.round(shift)));
  return { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
}

/** A label for remainder a just outside the circle, written outward along the radius. */
function label(a: number, byLog: number, current: boolean) {
  const { x, y } = place(a, byLog, 1.05);
  const degrees = (Math.atan2(y, x) * 180) / Math.PI;
  const left = x < 0;
  return { a, x, y: -y, rotate: `rotate(${(left ? 180 - degrees : -degrees).toFixed(2)} ${x.toFixed(4)} ${(-y).toFixed(4)})`, anchor: left ? ("end" as const) : ("start" as const), current };
}

/** Figure 2 after `steps` multiplications by 5, with the order `reorder` of the way to logarithmic. */
export function walkView(steps: number, reorder: number, lang: Lang = "en") {
  const text = dirichletText[lang].walk;
  const byLog = ease(reorder);
  const at = (a: number, radius = 1) => svg(place(a, byLog, radius));
  const reached = powers[steps % order];
  return {
    ticks: powers.map((a) => at(a)),
    path: polyline(Array.from({ length: steps + 1 }, (_, n) => place(powers[n % order], byLog))),
    current: at(reached),
    labels: powers.map((a) => label(a, byLog, a === reached)),
    readout: steps === 0 ? text.start : steps === order ? text.back : text.step(superscript(steps), reached, steps),
  };
}
