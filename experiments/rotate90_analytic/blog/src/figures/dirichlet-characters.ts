import { arrow, characterNotch, mod, order, powers, quotient } from "../dirichlet.ts";
import { svg } from "./dirichlet-draw.ts";

/** An arc of `radius` from notch `from` to notch `from + length`, the shorter way around. */
function arc(from: number, turn: number, radius: number) {
  const length = mod(turn + order / 2, order) - order / 2;
  if (length === 0) return "";
  const start = svg(arrow(from / order));
  const end = svg(arrow((from + length) / order));
  const large = Math.abs(length) > order / 2 ? 1 : 0;
  const sweep = length < 0 ? 1 : 0;
  return `M${(radius * start.x).toFixed(4)} ${(radius * start.y).toFixed(4)} A${radius} ${radius} 0 ${large} ${sweep} ${(radius * end.x).toFixed(4)} ${(radius * end.y).toFixed(4)}`;
}

/** The candidates q whose arrow χ_k(q) coincides with that of a / b, so that χ_k(a/(bq)) = 1. */
export function candidates(k: number, a: number, b: number) {
  const target = characterNotch(k, quotient(a, b));
  return powers.filter((q) => characterNotch(k, q) === target).sort((p, q) => p - q);
}

/** Figure 3: the arrows χ_k(a), χ_k(b) and χ_k(a/b), and the arcs that relate them. */
export function charactersView(k: number, a: number, b: number) {
  const q = quotient(a, b);
  const [na, nb, nq] = [characterNotch(k, a), characterNotch(k, b), characterNotch(k, q)];
  const tip = (notch: number, radius = 1) => {
    const { x, y } = svg(arrow(notch / order));
    return { x: radius * x, y: radius * y };
  };
  const hands = [
    { name: "a", value: a, notch: na },
    { name: "b", value: b, notch: nb },
    { name: "q", value: q, notch: nq },
  ];
  return {
    q,
    notches: { a: na, b: nb, q: nq },
    // Hands on one notch keep their labels apart, one further out for each hand before them.
    arrows: hands.map(({ name, value, notch }, i) => {
      const before = hands.slice(0, i).filter((hand) => hand.notch === notch).length;
      return { name, label: `χ(${value})`, ...tip(notch), text: tip(notch, 1.2 + 0.17 * before) };
    }),
    turnB: arc(0, nb, 0.3),
    turnBack: arc(na, -nb, 0.75),
    candidates: candidates(k, a, b),
  };
}
