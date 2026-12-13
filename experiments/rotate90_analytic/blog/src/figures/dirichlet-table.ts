import { logs, modulus, order, powers, quotient } from "../dirichlet.ts";
import { runs } from "../dirichlet-runs.ts";
import { ease } from "./dirichlet-draw.ts";

/**
 * The row of numerator a, a fraction `byLog` of the way from its natural row, a, to its row by
 * logarithm: row 0 stays on top, since 0 has no logarithm, and a ≠ 0 moves to 1 + log a.
 */
export function rowAt(a: number, byLog: number): number {
  return (1 - byLog) * a + byLog * (a === 0 ? 0 : 1 + logs[a]);
}

/** The column of denominator b, a fraction `byLog` of the way from b − 1 to log b. */
export function columnAt(b: number, byLog: number): number {
  return (1 - byLog) * (b - 1) + byLog * logs[b];
}

/** The cell drawn at a whole row and column of the table, in natural order or by logarithm. */
export function cellAt(row: number, column: number, byLog: boolean): { a: number; b: number } {
  return byLog ? { a: row === 0 ? 0 : powers[row - 1], b: powers[column] } : { a: row, b: column + 1 };
}

/** Whether cell (a, b) is in the training half of `held`, which marks held-out cells a·96 + b − 1 by "1". */
export function seen(held: string, a: number, b: number): boolean {
  return held[a * order + b - 1] === "0";
}

/** How many of the 96 cells whose answer is q are in the training half of `held`. */
export function seenWithAnswer(held: string, q: number): number {
  let count = 0;
  for (let b = 1; b < modulus; b++) if (seen(held, (q * b) % modulus, b)) count++;
  return count;
}

const cell = (x: number, y: number) => `M${x.toFixed(2)} ${y.toFixed(2)}h1v1h-1z`;

/**
 * Figure 6 with the order `reorder` of the way to logarithmic and the cell (a, b) chosen: the
 * training cells, and the cells whose answer is that of (a, b), as SVG paths of unit squares.
 */
export function tableView(reorder: number, a: number, b: number, held = runs.held) {
  const byLog = ease(reorder);
  const q = quotient(a, b);
  const paths: Record<"seen" | "seenAnswer" | "hiddenAnswer", string[]> = { seen: [], seenAnswer: [], hiddenAnswer: [] };
  for (let row = 0; row < modulus; row++) {
    const y = rowAt(row, byLog);
    for (let column = 1; column < modulus; column++) {
      const known = seen(held, row, column);
      const square = cell(columnAt(column, byLog), y);
      if (quotient(row, column) === q) (known ? paths.seenAnswer : paths.hiddenAnswer).push(square);
      else if (known) paths.seen.push(square);
    }
  }
  const count = seenWithAnswer(held, q);
  const hidden = !seen(held, a, b);
  return {
    q,
    seen: paths.seen.join(""),
    seenAnswer: paths.seenAnswer.join(""),
    hiddenAnswer: paths.hiddenAnswer.join(""),
    ring: { x: columnAt(b, byLog) + 0.5, y: rowAt(a, byLog) + 0.5 },
    readout: [
      `${a} / ${b} = ${q}, and seed 11 ${hidden ? "never saw this cell" : "trained on this cell"}.`,
      `${count} of the 96 cells whose answer is ${q} are in its training half.`,
      a === 0
        ? "Row 0 has no logarithm and stays on top: every answer in it is 0."
        : `By logarithm they lie on one diagonal: log a − log b ≡ log ${q} = ${logs[q]} (mod 96).`,
    ],
  };
}

/** Figure 6's view box: the 96 × 97 cells with a margin for the axis names. */
export const tableBox = { x: -7, y: -7, width: 105, height: 106 } as const;

/** The cell under the point a fraction (fx, fy) across and down the figure, if it is on the table. */
export function pick(fx: number, fy: number, byLog: boolean): { a: number; b: number } | null {
  const column = Math.floor(tableBox.x + fx * tableBox.width);
  const row = Math.floor(tableBox.y + fy * tableBox.height);
  return column >= 0 && column < order && row >= 0 && row < modulus ? cellAt(row, column, byLog) : null;
}
