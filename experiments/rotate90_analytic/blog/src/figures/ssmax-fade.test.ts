import { describe, expect, it } from "vitest";
import { maxKeys, multiplier, softmaxWeight, ssmaxWeight } from "./ssmax-fade.ts";

describe("SSMax with ln(n + e)", () => {
  it("starts at exactly s on row 0 and tracks ln of the key count", () => {
    expect(multiplier(0)).toBe(1);
    expect(multiplier(1)).toBeCloseTo(1.3133, 4);
    expect(multiplier(0, 0.5)).toBe(0.5);
    expect(multiplier(maxKeys - 1) - Math.log(maxKeys)).toBeLessThan(0.006);
  });

  it("lets softmax fade the standout key and SSMax keep it when s times the gap exceeds 1", () => {
    expect(softmaxWeight(1, 1.5)).toBe(1);
    expect(softmaxWeight(maxKeys, 1.5)).toBeCloseTo(0.0130, 4);
    expect(ssmaxWeight(maxKeys, 1.5)).toBeCloseTo(0.949, 3);
    expect(ssmaxWeight(maxKeys, 1)).toBeCloseTo(0.5, 2);
    expect(ssmaxWeight(maxKeys, 0.5)).toBeLessThan(0.06);
    expect(ssmaxWeight(maxKeys, 0.5)).toBeGreaterThan(softmaxWeight(maxKeys, 0.5));
  });

  it("matches the paper's form n^(s·gap) / (n^(s·gap) + n − 1) up to the +e", () => {
    const keys = 200, gap = 1.5, power = Math.pow(keys - 1 + Math.E, gap);
    expect(ssmaxWeight(keys, gap)).toBeCloseTo(power / (power + keys - 1), 12);
  });
});
