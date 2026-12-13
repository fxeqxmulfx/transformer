import { describe, expect, it } from "vitest";
import { candidates, charactersView } from "./figures/dirichlet-characters.ts";
import { marginsView, waterfall } from "./figures/dirichlet-margins.ts";
import { lapses, lossView, scientific } from "./figures/dirichlet-loss.ts";
import { cellAt, columnAt, pick, rowAt, seenWithAnswer, tableBox, tableView } from "./figures/dirichlet-table.ts";
import { runs } from "./dirichlet-runs.ts";
import { character, characterNotch, clock, foldedPower, fourier, logs, margin, measuredClock, mod, modulus, order, partialSums, powers, quotient, wave } from "./dirichlet.ts";

const residues = Array.from({ length: order }, (_, i) => i + 1);

describe("the discrete logarithm modulo 97", () => {
  it("walks 1, 5, 25, 28, 43, … through every nonzero remainder once", () => {
    expect(powers.slice(0, 11)).toEqual([1, 5, 25, 28, 43, 21, 8, 40, 6, 30, 53]);
    expect([...powers].sort((p, q) => p - q)).toEqual(residues);
    expect((powers[order - 1] * 5) % modulus).toBe(1);
  });

  it("has 5 as the smallest number whose powers reach every remainder", () => {
    const reach = (g: number) => new Set(residues.map((n) => powers.slice(0, n).reduce((r) => (r * g) % modulus, 1))).size;
    expect(residues.filter((g) => g < 5).map(reach)).toEqual([1, 48, 48, 24]);
    expect(reach(5)).toBe(order);
  });

  it("turns products into sums modulo 96", () => {
    expect([logs[5], logs[25], logs[28]]).toEqual([1, 2, 3]);
    for (const a of residues) for (const b of residues) expect(logs[(a * b) % modulus]).toBe(mod(logs[a] + logs[b], order));
  });

  it("divides: b × (a / b) ≡ a, and 68 / 52 = 61", () => {
    for (let a = 0; a < modulus; a++) for (const b of residues) expect((b * quotient(a, b)) % modulus).toBe(a);
    expect(quotient(68, 52)).toBe(61);
    expect(quotient(28, 5)).toBe(25);
  });
});

describe("waves on 96 points", () => {
  it("sum to 0 for every frequency but 0, whose 96 arrows sum to 96", () => {
    for (let k = 0; k < order; k++) {
      const total = partialSums(k)[order];
      expect(total.x).toBeCloseTo(k === 0 ? order : 0, 9);
      expect(total.y).toBeCloseTo(0, 9);
    }
  });

  it("are turned, not distorted, by a shift", () => {
    for (const [k, t, s] of [[1, 5, 7], [3, 90, 10], [32, 4, 95]]) {
      const turned = wave(k, s);
      const before = wave(k, t);
      const after = wave(k, t + s);
      expect(after.x).toBeCloseTo(turned.x * before.x - turned.y * before.y, 12);
      expect(after.y).toBeCloseTo(turned.x * before.y + turned.y * before.x, 12);
    }
  });
});

describe("Dirichlet characters modulo 97", () => {
  it("are multiplicative: the notches of χ_k(a) and χ_k(b) add up to that of χ_k(ab)", () => {
    for (const k of [1, 7, 12, 48]) {
      for (const a of residues) {
        for (const b of residues) expect(characterNotch(k, (a * b) % modulus)).toBe(mod(characterNotch(k, a) + characterNotch(k, b), order));
      }
    }
  });

  it("are orthogonal: the average of χ_k times the conjugate of χ_m is 1 for k = m and 0 otherwise", () => {
    for (const [k, m] of [[1, 1], [1, 2], [7, 12], [48, 48], [0, 48]]) {
      const overlap = residues.reduce(
        (sum, a) => {
          const p = character(k, a);
          const q = character(m, a);
          return { x: sum.x + p.x * q.x + p.y * q.y, y: sum.y + p.y * q.x - p.x * q.y };
        },
        { x: 0, y: 0 },
      );
      expect(overlap.x / order).toBeCloseTo(k === m ? 1 : 0, 12);
      expect(overlap.y / order).toBeCloseTo(0, 12);
    }
  });

  it("gives χ_48 = +1 exactly on the squares modulo 97", () => {
    const squares = new Set(residues.map((n) => (n * n) % modulus));
    for (const a of residues) expect(character(48, a).x).toBeCloseTo(squares.has(a) ? 1 : -1, 12);
  });
});

describe("Figure 3", () => {
  it("turns the arrow of 68 at notch 61 back by that of 52 at notch 93, to notch 64 of the answer 61", () => {
    const view = charactersView(1, 68, 52);
    expect(view.q).toBe(61);
    expect(view.notches).toEqual({ a: 61, b: 93, q: 64 });
  });

  it("finds gcd(k, 96) candidates q with χ_k(a/(bq)) = 1: one at k = 1, 12 at k = 12, 48 at k = 48", () => {
    const gcd = (m: number, n: number): number => (n === 0 ? m : gcd(n, m % n));
    for (let k = 0; k < order; k++) expect(candidates(k, 68, 52)).toHaveLength(gcd(k, order));
    expect(candidates(1, 68, 52)).toEqual([61]);
  });
});

describe("clocks", () => {
  const equal = (frequencies: readonly number[]) => margin(clock(new Map(frequencies.map((k) => [k, 1]))));

  it("give k = 1 alone a margin of 1 − cos(2π/96) ≈ 0.002, and k = 12 or 48 alone none", () => {
    expect(equal([1]).margin).toBeCloseTo(1 - Math.cos((2 * Math.PI) / 96), 12);
    expect(equal([1]).margin).toBeCloseTo(0.0021, 4);
    expect(equal([12]).margin).toBeCloseTo(0, 12);
    expect(equal([48]).margin).toBeCloseTo(0, 12);
  });

  it("score 48 at the answer and 0 or −1 elsewhere with all 48 frequencies", () => {
    const scores = clock(new Map(Array.from({ length: 48 }, (_, i) => [i + 1, 1])));
    expect(scores[0]).toBeCloseTo(48, 9);
    for (let d = 1; d < order; d++) expect(scores[d]).toBeCloseTo(d % 2 === 0 ? 0 : -1, 9);
  });

  it("give seed 11's nine frequencies a margin of 6.20 out of 9 at equal weights", () => {
    expect(equal([7, 12, 22, 23, 39, 43, 45, 47, 48]).margin).toBeCloseTo(6.2021, 4);
  });
});

describe("the runs of the hold cohort", () => {
  it("rebuild seed 11's trained clock from its amplitudes and phases, margin 25.88 at d = 4", () => {
    const { clock: trained } = runs.seeds[0];
    const { margin: gap, rival } = margin(measuredClock(trained.amplitude, trained.phase));
    expect(runs.seeds[0].seed).toBe(11);
    expect(gap).toBeCloseTo(trained.margin, 1);
    expect(gap).toBeCloseTo(25.88, 1);
    expect(rival).toBe(4);
  });

  it("read the traced units as the Rust reader does: dominant frequencies, concentration, alignment", () => {
    for (const unit of runs.traced.units) {
      unit.signals.forEach(([u, v, w], e) => {
        const reading = unit.readings[e];
        const shares = [u, v, w].map(foldedPower);
        const dominant = shares.map((s) => s.indexOf(Math.max(...s)) + 1);
        expect(dominant).toEqual([...reading.k]);
        shares.forEach((s, i) => expect(s[dominant[i] - 1]).toBeCloseTo(reading.conc[i], 2));
        const phase = (x: readonly number[]) => {
          const { x: re, y: im } = fourier(x, reading.k[0]);
          return Math.atan2(im, re);
        };
        expect(Math.cos(phase(u) - phase(v) - phase(w))).toBeCloseTo(reading.align, 2);
      });
    }
  });

  it("mark the hidden cell (68, 52) held out for seed 11, and half of the 9,312 cells", () => {
    expect(runs.held[68 * 96 + 52 - 1]).toBe("1");
    expect([...runs.held].filter((c) => c === "1")).toHaveLength(4656);
  });

  it("answer row 0 from epoch 0 on, and never make 0 the strongest rival on the other rows at the stop", () => {
    for (const { rowZero } of runs.seeds) {
      const { start, stop } = rowZero;
      expect(start.margin).toBeGreaterThan(0);
      expect(stop.margin).toBeGreaterThan(0);
      // The three mean leads add up to the mean margin of row 0, which is at least its smallest.
      expect(stop.lead[0] + stop.lead[1] + stop.lead[2]).toBeGreaterThanOrEqual(stop.margin);
      expect(stop.zeroRival).toBe(0);
      expect(stop.below).toBeGreaterThan(0);
      // The block writes against q = a; the nonzero rows gather on an axis that r_0 stays off.
      expect(stop.vote[2]).toBeLessThan(0);
      expect(start.axis).toBeLessThan(0.02);
      expect(stop.axis).toBeGreaterThan(0.5);
      expect(Math.abs(stop.zeroCos)).toBeLessThanOrEqual(0.2);
    }
  });
});

describe("Figure 6", () => {
  it("puts every cell with answer q ≠ 0 on one diagonal by logarithm, row − 1 − column ≡ log q (mod 96)", () => {
    for (let a = 1; a < modulus; a++) {
      for (let b = 1; b < modulus; b++) expect(mod(rowAt(a, 1) - 1 - columnAt(b, 1), order)).toBe(logs[quotient(a, b)]);
    }
    for (let b = 1; b < modulus; b++) expect([rowAt(0, 1), quotient(0, b)]).toEqual([0, 0]);
  });

  it("finds the cell under each row and column in both orders, and under a click", () => {
    for (let a = 0; a < modulus; a++) {
      for (let b = 1; b < modulus; b++) {
        expect(cellAt(rowAt(a, 0), columnAt(b, 0), false)).toEqual({ a, b });
        expect(cellAt(rowAt(a, 1), columnAt(b, 1), true)).toEqual({ a, b });
      }
    }
    const at = (a: number, b: number) => [(columnAt(b, 1) + 0.5 - tableBox.x) / tableBox.width, (rowAt(a, 1) + 0.5 - tableBox.y) / tableBox.height] as const;
    expect(pick(...at(68, 52), true)).toEqual({ a: 68, b: 52 });
    expect(pick(0.01, 0.5, true)).toBeNull();
  });

  it("counts 46 of the 96 cells with answer 61 in seed 11's training half, and 36 to 63 for each answer", () => {
    expect(seenWithAnswer(runs.held, 61)).toBe(46);
    const counts = Array.from({ length: order }, (_, i) => seenWithAnswer(runs.held, i + 1));
    expect([Math.min(...counts), Math.max(...counts)]).toEqual([36, 63]);
    const view = tableView(1, 68, 52);
    const squares = (path: string) => path.split("M").length - 1;
    expect([squares(view.seenAnswer), squares(view.hiddenAnswer), squares(view.seen)]).toEqual([46, 50, 4656 - 46]);
  });

  it("gives every cell with a ≠ 0 the 96 nonzero candidates at the 96 notches, once each", () => {
    for (const [a, b] of [[68, 52], [1, 1], [96, 5]]) {
      const notches = new Set(powers.map((q) => mod(logs[a] - logs[b] - logs[q], order)));
      expect(notches.size).toBe(order);
    }
  });

  it("fills a character table from three cells: χ(a′/b′) = χ(a′/b) χ(a/b′) / χ(a/b)", () => {
    for (const k of [1, 7, 48]) {
      for (const [a, b, a2, b2] of [[68, 52, 3, 9], [5, 96, 40, 2]]) {
        const notch = (x: number, y: number) => characterNotch(k, quotient(x, y));
        expect(mod(notch(a2, b) + notch(a, b2) - notch(a, b), order)).toBe(notch(a2, b2));
      }
    }
  });
});

describe("Figure 7 and the margins", () => {
  it("builds each seed's weakest hidden margin from its five parts", () => {
    for (const run of runs.seeds) {
      const steps = waterfall(run.weakest.parts);
      expect(steps.at(-1)!.to).toBeCloseTo(run.weakest.margin, 3);
      expect(run.weakest.margin).toBe(run.minMargin.held);
    }
    expect(marginsView().rows.map((row) => row.bars.length)).toEqual(runs.seeds.map(() => 5));
  });

  it("orders clock margin ≥ smallest margin on both halves, as the averaging argument requires", () => {
    for (const run of runs.seeds) expect(run.clock.margin).toBeGreaterThanOrEqual(Math.max(run.minMargin.train, run.minMargin.held));
  });

  it("balances seed 11's lifts: n_train × training lift + n_held × hidden lift = 0 for the a, b and rest parts", () => {
    let train = 0;
    for (let a = 1; a < modulus; a++) for (let b = 1; b < modulus; b++) if (runs.held[a * order + b - 1] === "0") train++;
    const held = order * order - train;
    expect([train, held]).toEqual([4612, 4604]);
    for (let part = 0; part < 3; part++) {
      const total = train * runs.seeds[0].lift.train[part] + held * runs.seeds[0].lift.held[part];
      expect(Math.abs(total)).toBeLessThan(0.5 * 1e-4 * (train + held));
    }
  });
});

describe("Figure 8 and the certificate", () => {
  it("sets the threshold at ln 2 / 4,656: a wrong hidden cell alone costs ln 2, so the mean over 4,656 is at least that", () => {
    expect(runs.certificate).toBeCloseTo(Math.LN2 / 4656, 9);
    expect(scientific(5.6e-4)).toBe("5.6 × 10⁻⁴");
  });

  it("counts the same lapses before each stop as the exporter, and none after it but seed 23's single cells", () => {
    for (const run of runs.seeds) {
      const { before, after } = lapses(run);
      expect(before.epochs).toBe(run.lapsesAfter);
      expect(before.last).toBe(run.lastMiss);
      expect(run.stop - run.lastMiss).toBe(1000);
      if (run.seed !== 23) expect(after.epochs).toBe(0);
    }
    const late = lapses(runs.seeds.find((run) => run.seed === 23)!).after;
    expect(late).toMatchObject({ runs: 56, epochs: 119, most: 1, first: 1763, last: 2627 });
  });

  it("finds three seeds below the threshold at every epoch to the end: 53, 43 and 31", () => {
    expect(runs.seeds.filter((run) => run.curve.belowFrom !== null).map((run) => [run.seed, run.curve.belowFrom])).toEqual([[31, 2367], [43, 1964], [53, 1783]]);
    expect(lossView(23).readout).toHaveLength(3);
  });
});
