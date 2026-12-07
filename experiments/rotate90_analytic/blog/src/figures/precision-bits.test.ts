import { describe, expect, it } from "vitest";
import { fields, gapAbove, lateUpdate, peakUpdate, productError, roundTo, storedStep } from "./precision-bits.ts";

describe("FP32, TF32 and BF16", () => {
  it("rounds 0.1 to the values of each format", () => {
    expect(roundTo("fp32", 0.1)).toBe(Math.fround(0.1));
    expect(roundTo("tf32", 0.1)).toBe(0.0999755859375);
    expect(roundTo("bf16", 0.1)).toBe(0.10009765625);
    expect(fields("fp32", 0.1)).toEqual({ sign: "0", exponent: "01111011", mantissa: "10011001100110011001101" });
  });

  it("rounds ties to even and carries into the exponent", () => {
    expect(roundTo("bf16", 1 + 2 ** -8)).toBe(1);
    expect(roundTo("bf16", 1 + 3 * 2 ** -8)).toBe(1 + 2 ** -6);
    expect(roundTo("bf16", 2 - 2 ** -9)).toBe(2);
    expect(roundTo("tf32", -1.5)).toBe(-1.5);
  });

  it("spaces numbers near 0.1 by 2^-27, 2^-14 and 2^-11", () => {
    expect(gapAbove("fp32", 0.1)).toBe(2 ** -27);
    expect(gapAbove("tf32", 0.1)).toBe(2 ** -14);
    expect(gapAbove("bf16", 0.1)).toBe(2 ** -11);
  });

  it("keeps products about as accurate as their operands", () => {
    expect(productError("fp32")).toBeLessThan(1e-6);
    expect(productError("tf32")).toBeGreaterThan(1e-4);
    expect(productError("tf32")).toBeLessThan(1e-3);
    expect(productError("bf16")).toBeGreaterThan(1e-3);
    expect(productError("bf16")).toBeLessThan(4e-3);
  });

  it("loses a late-cooldown step unless the weight is stored in FP32", () => {
    expect(peakUpdate.rate).toBe(0.003);
    expect(lateUpdate.rate).toBeCloseTo(2.32e-5, 7);
    expect(Math.abs(storedStep("fp32", lateUpdate.rate).kept - lateUpdate.rate)).toBeLessThan(gapAbove("fp32", 0.1));
    expect(storedStep("tf32", lateUpdate.rate).kept).toBe(0);
    expect(storedStep("bf16", lateUpdate.rate).kept).toBe(0);
    expect(storedStep("bf16", peakUpdate.rate).kept).toBeGreaterThan(0.0028);
  });
});
