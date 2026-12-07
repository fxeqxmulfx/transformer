import { describe, expect, it } from "vitest";
import { reachedAt, sd19Pool, splitFrames, splitWalk, toyWalk, validationTarget } from "./writer-split.ts";

describe("whole-writer validation split", () => {
  it("rounds 20% of the pool as the loader does", () => {
    expect(validationTarget(95)).toBe(19);
    expect(validationTarget(sd19Pool.images)).toBe(68_861);
    expect(sd19Pool.images - validationTarget(sd19Pool.images)).toBe(275_446);
  });

  it("stops the toy walk at the first writer that reaches the target and traces back whole writers", () => {
    expect(toyWalk.target).toBe(19);
    expect(toyWalk.reached).toHaveLength(6);
    expect(toyWalk.reached[5]).toContain(19);
    expect(toyWalk.reached[4]).not.toContain(19);
    expect(toyWalk.heldOut).toEqual(["A", "H"]);
    expect(toyWalk.trace.map((step) => [step.writer.name, step.to, step.from])).toEqual([["H", 19, 9], ["A", 9, 0]]);
  });

  it("marks the totals each writer adds", () => {
    const walk = splitFrames.filter((frame) => frame.kind === "walk");
    expect(walk).toHaveLength(6);
    expect(reachedAt(walk[0]).fresh).toEqual([11]);
    expect(reachedAt(walk[1]).fresh).toEqual([5, 16]);
    expect(reachedAt(walk[5]).fresh).toContain(19);
  });

  it("refuses a pool with no exact whole-writer subset", () => {
    expect(() => splitWalk([{ name: "A", images: 7 }, { name: "B", images: 8 }])).toThrow();
  });
});
