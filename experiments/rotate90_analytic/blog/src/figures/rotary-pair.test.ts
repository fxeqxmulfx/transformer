import { describe, expect, it } from "vitest";
import { clampRotary, rotaryAngles, rotaryDefault } from "./rotary-pair.ts";

describe("rotary pair geometry", () => {
  it("scores the default pair at cos(0.9 + (9 − 2) × 0.5)", () => {
    expect(rotaryAngles(rotaryDefault).score).toBeCloseTo(Math.cos(4.4), 12);
  });

  it("keeps the score when both positions move by the same amount", () => {
    const shifted = { ...rotaryDefault, s: rotaryDefault.s + 5, t: rotaryDefault.t + 5 };
    expect(rotaryAngles(shifted).score).toBeCloseTo(rotaryAngles(rotaryDefault).score, 12);
  });

  it("rounds positions to whole numbers and clamps the angles to their range", () => {
    expect(clampRotary("s", 3.4)).toBe(3);
    expect(clampRotary("theta", 0)).toBe(0.05);
  });
});
