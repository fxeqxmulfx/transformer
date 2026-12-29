import { describe, expect, it } from "vitest";
import { initialState, transition } from "../core.ts";
import { replayPoint, replayView } from "./selective-replay.ts";

describe("four answers on a frozen group", () => {
  it("keeps the root preference and slows down only after one", () => {
    for (const [branch, first, later] of [
      ["root", 1 / 3, 1 / 3],
      ["zero", 1 / 6, 1 / 6],
      ["one", 1 / 3, 7 / 30],
    ] as const) {
      expect(replayPoint({ branch, logit: 0 }).slope).toBeCloseTo(first, 12);
      const point = replayPoint({ branch, logit: Math.log(4) });
      expect(point.probability).toBeCloseTo(4 / 5, 12);
      expect(point.slope).toBeCloseTo(later, 12);
      expect(point.penalty).toBeCloseTo(branch === "zero" ? Math.log(5 / 4) / 3 : 0, 12);
    }
  });

  it("plots the selected score with the stated derivative and KL gap", () => {
    for (const branch of ["root", "zero", "one"] as const) {
      for (const logit of [-3, -1.25, 0, 0.25, 3]) {
        const point = replayPoint({ branch, logit });
        const offset = 0.00001;
        const left = replayPoint({ branch, logit: logit - offset });
        const right = replayPoint({ branch, logit: logit + offset });
        expect((right.selective - left.selective) / (2 * offset)).toBeCloseTo(point.slope, 9);
        expect(left.slope).toBeGreaterThanOrEqual(right.slope);
        const divergence = -Math.log(4 * point.probability * (1 - point.probability)) / 2;
        expect(point.ordinary - point.selective).toBeCloseTo(branch === "zero" ? divergence / 3 : 0, 12);
        expect(point.selective).toBeCloseTo(Math.min(point.centered, point.ordinary), 12);
      }
    }
  });

  it("keeps the slider position across branch changes and resets on navigation", () => {
    const initial = initialState("#/notes/capri-rl-v2/ru");
    const moved = transition(initial, { type: "set-replay-logit", logit: 0.5 });
    const changed = transition(moved, { type: "set-replay-branch", branch: "root" });
    expect(changed.selectiveReplay).toEqual({ branch: "root", logit: 0.5 });
    expect(replayView(changed.selectiveReplay, "ru").plot.comparison).toBeUndefined();
    expect(replayView(changed.selectiveReplay, "ru").logit).toContain("0,500");
    expect(transition(changed, { type: "set-replay-logit", logit: Number.NaN })).toBe(changed);
    expect(transition(changed, { type: "set-replay-logit", logit: -7 }).selectiveReplay.logit).toBe(-3);
    expect(transition(changed, { type: "show-journal", filter: "all" }).selectiveReplay).toEqual(initial.selectiveReplay);
  });
});
