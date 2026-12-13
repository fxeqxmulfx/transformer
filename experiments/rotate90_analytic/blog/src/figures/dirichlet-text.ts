import { numbers } from "../i18n.ts";
import type { Lang, Numbers } from "../i18n.ts";
import { dirichletTextFr } from "./dirichlet-text-fr.ts";
import { dirichletTextJa } from "./dirichlet-text-ja.ts";
import { dirichletTextRu } from "./dirichlet-text-ru.ts";

/** The presets of Figure 4 that have a name rather than a formula. */
export type ClockPreset = "seed11" | "all" | "none";

/** The words of the Dirichlet note's figures in one language. */
export interface DirichletText {
  readonly numbers: Numbers;
  readonly play: string;
  readonly pause: string;
  readonly order: string;
  readonly natural: string;
  readonly byLogarithm: string;
  readonly roots: {
    readonly caption: string;
    readonly circleLabel: (laid: number, visited: number) => string;
    readonly circle: string;
    readonly chainLabel: (laid: number, end: string) => string;
    readonly chain: string;
    readonly frequency: string;
    readonly laid: (laid: number, total: number) => string;
    readonly sum: (laid: number, sum: string) => string;
    readonly average: (average: string) => string;
  };
  readonly walk: {
    readonly caption: string;
    readonly label: (byLog: boolean, steps: number) => string;
    readonly group: string;
    readonly steps: (steps: number, total: number) => string;
    readonly start: string;
    readonly back: string;
    readonly step: (power: string, reached: number, steps: number) => string;
  };
  readonly characters: {
    readonly caption: string;
    readonly label: (k: number, a: number, b: number, q: number, notches: { a: number; b: number; q: number }) => string;
    readonly frequency: (k: number) => string;
    readonly notches: (chi: string, a: number, b: number, q: number, notches: { a: number; b: number; q: number }) => string;
    readonly candidates: (chi: string, a: number, b: number, count: number, shown: string) => string;
  };
  readonly clock: {
    readonly caption: string;
    readonly empty: string;
    readonly label: (trained: boolean, frequencies: number, readout: string) => string;
    readonly answer: string;
    readonly presets: string;
    readonly presetNames: Readonly<Record<ClockPreset, string>>;
    readonly trained: string;
    readonly frequencies: string;
    readonly readout: (answer: string, rival: number, rivalScore: string, margin: string) => string;
    readonly choose: string;
  };
  readonly neurons: {
    readonly caption: string;
    readonly panels: readonly [string, string, string];
    readonly power: (panel: string) => string;
    readonly phase: string;
    readonly phaseLabel: string;
    readonly forAnswer: readonly [string, string];
    readonly unit: string;
    readonly epoch: string;
    readonly readout: (unit: number, epoch: number, ks: readonly number[], conc: readonly number[], k: number, align: number) => string;
    readonly cohort: (conc: readonly number[], percent: number, align: number) => string;
  };
  readonly table: {
    readonly caption: string;
    readonly label: (byLog: boolean, q: number) => string;
    readonly column: (byLog: boolean) => string;
    readonly row: (byLog: boolean) => string;
    readonly group: string;
    readonly numerator: string;
    readonly denominator: string;
    readonly cell: (a: number, b: number, q: number, hidden: boolean) => string;
    readonly count: (count: number, q: number) => string;
    readonly rowZero: string;
    readonly diagonal: (q: number, log: number) => string;
  };
  readonly margins: {
    readonly caption: string;
    readonly parts: string;
    readonly partNames: readonly [string, string, string, string, string];
    readonly label: string;
    readonly lead: string;
    readonly margin: string;
    readonly seed: (seed: number) => string;
    readonly bar: (seed: number, cell: string, answer: number, rival: number, part: string, value: string) => string;
  };
  readonly loss: {
    readonly caption: string;
    readonly label: (seed: number, readout: string) => string;
    readonly heldLoss: string;
    readonly epoch: string;
    readonly threshold: string;
    readonly stop: string;
    readonly wrong: string;
    readonly front: string;
    readonly seed: string;
    readonly history: (seed: number, first: number, epochs: number, most: number, last: number, stop: number) => string;
    readonly wrongAgain: (continued: number, epochs: number, first: number, last: number, most: number) => string;
    readonly allRight: (continued: number) => string;
    readonly below: (first: number, from: number, end: string) => string;
    readonly end: (end: string, below: boolean, first: number | null) => string;
  };
}

const n = numbers("en");
const cells = (count: number) => (count === 1 ? "cell" : "cells");

export const dirichletTextEn: DirichletText = {
  numbers: n,
  play: "Play",
  pause: "Pause",
  order: "Order",
  natural: "Natural",
  byLogarithm: "By logarithm",
  roots: {
    caption: "Figure 1. The 96 arrows of one wave, exp(2πi·kt/96) for t = 0, …, 95, laid tip to tail",
    circleLabel: (laid, visited) => `The 96 points on the unit circle; the ${laid} arrows laid so far point at ${visited} of them`,
    circle: "Each arrow from 0",
    chainLabel: (laid, end) => `The first ${laid} arrows tip to tail; they end at ${end}`,
    chain: "The same arrows tip to tail",
    frequency: "Frequency k",
    laid: (laid, total) => `Arrows laid: ${laid} of ${total}`,
    sum: (laid, sum) => `Sum of the ${laid} arrows: ${sum}`,
    average: (average) => ` · average over all 96: ${average}`,
  },
  walk: {
    caption: "Figure 2. Multiplying by 5 again and again, modulo 97, with the remainders in their natural order or placed by their logarithm",
    label: (byLog, steps) => `The remainders 1 to 96 on a circle, ${byLog ? "placed by logarithm" : "in natural order"}; ${steps} steps of the walk drawn as chords`,
    group: "Order of the remainders",
    steps: (steps, total) => `Steps: ${steps} of ${total}`,
    start: "5⁰ = 1, so log 1 = 0",
    back: "5⁹⁶ ≡ 1 (mod 97): back at the start after visiting all 96 remainders",
    step: (power, reached, steps) => `5${power} ≡ ${reached} (mod 97), so log ${reached} = ${steps}`,
  },
  characters: {
    caption: "Figure 3. The character χₖ at a, at b and at a / b: dividing turns the arrow of a back by the angle of b",
    label: (k, a, b, q, notches) => `At frequency ${k}, the arrow of ${a} is at ${notches.a} notches, that of ${b} at ${notches.b}, and that of ${a} / ${b} = ${q} at ${notches.q}`,
    frequency: (k) => `Frequency k: ${k}`,
    notches: (chi, a, b, q, notches) => `${chi}(${a}) at ${notches.a} notches, ${chi}(${b}) at ${notches.b}; ${notches.a} − ${notches.b} ≡ ${notches.q} (mod 96), the notch of ${chi}(${q}), and ${a} / ${b} = ${q}.`,
    candidates: (chi, a, b, count, shown) => `${chi}(${a} / (${b} q)) = 1 for ${count === 1 ? "one candidate q: " : `${count} candidates q: `}${shown}`,
  },
  clock: {
    caption: "Figure 4. The clock f(d) = Σ cos(2π·k·d/96) over the chosen frequencies, at weight 1 each, or the trained clock of seed 11 with its own weights and phases. The answer is notch d = 0 at the top; bars point out for positive scores and in for negative ones",
    empty: "An empty dial: no frequency chosen",
    label: (trained, frequencies, readout) => `The clock ${trained ? "of seed 11 after training" : `over ${frequencies} frequencies`}: ${readout}`,
    answer: "answer",
    presets: "Presets",
    presetNames: { seed11: "Seed 11", all: "All 48", none: "None" },
    trained: "Seed 11, trained",
    frequencies: "Frequencies k from 1 to 48",
    readout: (answer, rival, rivalScore, margin) => `f(0) = ${answer} · best wrong candidate d = ${rival}: ${rivalScore} · margin ${margin}`,
    choose: "Choose at least one frequency.",
  },
  neurons: {
    caption: "Figure 5. One unit of seed 11 through training: u, v and w over the 96 notches of the logarithm (each scaled to its own largest value), their power at frequencies 1 to 48, and the phase φu − φv − φw at the dominant frequency of u",
    panels: ["u(a) against log a", "v(b) against log b", "w(q) against log q"],
    power: (panel) => `Power of ${panel} by frequency`,
    phase: "Phase φu − φv − φw",
    phaseLabel: "The unit's phase difference as an arrow; pointing right means it votes for the answer",
    forAnswer: ["for the", "answer"],
    unit: "Unit",
    epoch: "Epoch",
    readout: (unit, epoch, ks, conc, k, align) => `Unit ${unit} at epoch ${n.int(epoch)}: dominant frequency of u, v, w ${ks.join(", ")} · concentration ${conc.map((c) => n.fixed(c)).join(", ")} · alignment cos(φu − φv − φw) at k = ${k}: ${n.fixed(align)}`,
    cohort: (conc, percent, align) => `All 128 units at this epoch: median concentration ${conc.map((c) => n.fixed(c)).join(", ")} · ${percent}% of the strength in units whose u, v, w share a frequency · median alignment ${n.fixed(align)}`,
  },
  table: {
    caption: "Figure 6. The table a / b mod 97 with seed 11’s training half in grey and the cells that share the chosen cell’s answer in color, in natural order or by logarithm. Click a cell to choose it.",
    label: (byLog, q) => `The table of a / b mod 97, ${byLog ? "rows and columns placed by logarithm" : "in natural order"}; the cells with answer ${q} are highlighted`,
    column: (byLog) => (byLog ? "column b, by log b →" : "column b →"),
    row: (byLog) => (byLog ? "← row a, by log a" : "← row a"),
    group: "Order of rows and columns",
    numerator: "Numerator a",
    denominator: "Denominator b",
    cell: (a, b, q, hidden) => `${a} / ${b} = ${q}, and seed 11 ${hidden ? "never saw this cell" : "trained on this cell"}.`,
    count: (count, q) => `${count} of the 96 cells whose answer is ${q} are in its training half.`,
    rowZero: "Row 0 has no logarithm and stays on top: every answer in it is 0.",
    diagonal: (q, log) => `By logarithm they lie on one diagonal: log a − log b ≡ log ${q} = ${log} (mod 96).`,
  },
  margins: {
    caption: "Figure 7. The weakest hidden cell of each seed at its stop: the clock’s lead of the answer over the strongest rival, then what each other part adds or takes, down to the margin that is left",
    parts: "Parts",
    partNames: ["clock", "bias", "a part", "b part", "rest"],
    label: "For each of the ten seeds, the clock gives the weakest hidden cell a lead of 23 to 30 points, and the a, b and rest parts take all of it but a margin between 0.02 and 2.5; the table below gives the numbers",
    lead: "lead of the answer over its strongest rival",
    margin: "margin",
    seed: (seed) => `Seed ${seed}`,
    bar: (seed, cell, answer, rival, part, value) => `Seed ${seed}, cell ${cell}, answer ${answer} against ${rival}: ${part} ${value}`,
  },
  loss: {
    caption: "Figure 8. The held-out loss of the ten seeds against the epoch, both on logarithmic scales, with one seed in front; the dashed line is ln 2 / 4,656, and the strip below marks the epochs with a wrong answer in either half",
    label: (seed, readout) => `Held-out loss of seed ${seed} against the epoch, with the other nine seeds in grey. ${readout}`,
    heldLoss: "held-out loss",
    epoch: "epoch",
    threshold: "ln 2 / 4,656",
    stop: "stop",
    wrong: "wrong",
    front: "Seed in front",
    seed: "Seed",
    history: (seed, first, epochs, most, last, stop) =>
      `Seed ${seed}: every answer right for the first time at epoch ${n.int(first)}. After that, wrong answers in ${epochs} epochs, never more than ${most} ${cells(most)} at once, the last at epoch ${n.int(last)}; then 1,000 epochs with every answer right, and the stop at epoch ${n.int(stop)}.`,
    wrongAgain: (continued, epochs, first, last, most) =>
      `Continued to epoch ${n.int(continued)}: wrong again in ${epochs} epochs from ${n.int(first)} to ${n.int(last)}, never more than ${most} hidden ${cells(most)} at once.`,
    allRight: (continued) => `Continued to epoch ${n.int(continued)} with every answer right.`,
    below: (first, from, end) => `Held-out loss below ln 2 / 4,656 first at epoch ${n.int(first)}, and at every epoch from ${n.int(from)} to the end, ${end}.`,
    end: (end, below, first) =>
      `Held-out loss at the end ${end}, ${below ? "below" : "above"} ln 2 / 4,656${first !== null ? `, which it first dipped under at epoch ${n.int(first)}` : ""}.`,
  },
};

/** The figures' words in every language. */
export const dirichletText: Readonly<Record<Lang, DirichletText>> = {
  en: dirichletTextEn,
  ru: dirichletTextRu,
  fr: dirichletTextFr,
  ja: dirichletTextJa,
};
