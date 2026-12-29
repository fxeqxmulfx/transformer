import { describe, expect, it } from "vitest";
import { initialState, transition } from "../core.ts";
import { continuationView } from "./replay-continuation.ts";

describe("continuing Fork training from round 64", () => {
  it("draws only the measured schedules and gives all copies a shared starting point", () => {
    const schedules = [];
    for (const { method } of continuationView("selective").options) {
      const view = continuationView(method);
      for (const path of view.continuations) {
        expect(path.points.split(" ")[0]).toBe([view.start.horizontal, view.start.vertical].join(","));
        expect(path.end.horizontal - path.middle.horizontal).toBe(2 * (path.middle.horizontal - view.start.horizontal));
        schedules.push([method, path.method, view.start.label, path.middle.label, path.end.label]);
      }
    }
    expect(schedules).toEqual([
      ["selective", "selective", "60.15%", "61.52%", "61.79%"],
      ["selective", "full", "60.15%", "58.43%", "58.48%"],
      ["selective", "ordinary", "60.15%", "55.62%", "55.79%"],
      ["ordinary", "selective", "51.32%", "56.31%", "57.95%"],
      ["ordinary", "ordinary", "51.32%", "52.41%", "53.30%"],
      ["full", "selective", "52.03%", "56.44%", "58.45%"],
      ["full", "full", "52.03%", "53.96%", "55.06%"],
    ]);
  });

  it("changes the starting policy independently of the logit slider and resets on navigation", () => {
    const initial = initialState("#/notes/capri-rl-v2");
    expect(initial.initialReplayMethod).toBe("selective");
    const moved = transition(initial, { type: "set-replay-logit", logit: 0 });
    const changed = transition(moved, { type: "set-initial-replay-method", method: "ordinary" });
    expect(changed.selectiveReplay).toBe(moved.selectiveReplay);
    expect(continuationView(changed.initialReplayMethod).description).toContain("REINFORCE reaches 51.32%");
    expect(transition(changed, { type: "show-journal", filter: "all" }).initialReplayMethod).toBe("selective");
  });
});
