import { describe, expect, it } from "vitest";
import { groupDraws, histogram, initFrames, normals, outputRms, parameterGroups, parameterTotal, runningTotal } from "./init-draws.ts";

describe("initialization of the width-64 profile", () => {
  it("counts 148,952 parameters across the six groups", () => {
    expect(parameterGroups.map((group) => group.count)).toEqual([17_856, 65_536, 32_768, 32_768, 16, 8]);
    expect(parameterTotal).toBe(148_952);
    expect(runningTotal(initFrames[initFrames.length - 1])).toBe(parameterTotal);
  });

  it("draws normals whose spread matches the law", () => {
    const draws = normals(20_000, 3);
    const mean = draws.reduce((sum, value) => sum + value, 0) / draws.length;
    expect(Math.abs(mean)).toBeLessThan(0.03);
    expect(histogram(draws.map((value) => value / 8)).sd).toBeCloseTo(0.125, 2);
    for (const group of parameterGroups) {
      if (group.law.kind === "normal") expect(histogram(groupDraws(group)).sd).toBeCloseTo(group.law.sd, 2);
    }
  });

  it("keeps a unit-RMS row near unit RMS through variance 1/fan-in, and not through variance 1", () => {
    const kept = outputRms(64, 1 / 8);
    expect(kept).toBeGreaterThan(0.8);
    expect(kept).toBeLessThan(1.2);
    expect(outputRms(64, 1) / kept).toBeCloseTo(8, 6);
  });
});
