import { describe, expect, it } from "vitest";
import { adamTrace, budget, decayOnly, peak, rate, schedule, toyGradients, toyTrace } from "./adamw-steps.ts";

describe("AdamW as Capri-Centi runs it", () => {
  it("follows the schedule the trainer and Lean check", () => {
    expect(rate(1, 1000, 1)).toBeCloseTo(0.1, 12);
    expect(rate(1, 1000, 10)).toBe(1);
    expect(rate(1, 1000, 900)).toBe(1);
    expect(rate(1, 1000, 950)).toBeCloseTo(0.5, 12);
    expect(rate(1, 1000, 1000)).toBe(0);
    expect(rate(1, 9, 9)).toBe(1);
  });

  it("warms up over 16 updates, holds to 1,485 and cools over 165 in two-pass-w64-both", () => {
    expect(schedule[14]).toBeLessThan(peak);
    expect(schedule[15]).toBe(peak);
    expect(schedule[1484]).toBe(peak);
    expect(schedule[1485]).toBeLessThan(peak);
    expect(schedule[budget - 1]).toBe(0);
    expect(decayOnly[budget - 1]).toBeCloseTo(0.626, 3);
  });

  it("makes the first step exactly the learning rate, whatever the gradient's size", () => {
    for (const g of [1e-3, 0.5, 2, 1e4]) expect(adamTrace([g])[0].stepOverRate).toBeCloseTo(1, 4);
    expect(adamTrace([-3])[0].stepOverRate).toBeCloseTo(-1, 6);
  });

  it("ignores a constant factor on every gradient", () => {
    const scaled = adamTrace(toyGradients.map((g) => 1000 * g));
    scaled.forEach((state, i) => expect(state.stepOverRate).toBeCloseTo(toyTrace[i].stepOverRate, 6));
  });

  it("takes long steps while the sign holds and short ones in noise", () => {
    expect(Math.min(...toyTrace.slice(0, 30).map((s) => s.stepOverRate))).toBeGreaterThan(0.7);
    expect(Math.max(...toyTrace.slice(40).map((s) => Math.abs(s.stepOverRate)))).toBeLessThan(0.4);
  });
});
