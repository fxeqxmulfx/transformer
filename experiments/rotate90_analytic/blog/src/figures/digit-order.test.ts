import { describe, expect, it } from "vitest";
import { clampDigitStep, digitStream, pictureBeforeDigit, streamLength } from "./digit-order.ts";

describe("SD19 digit stream orders", () => {
  it("reads the picture before the digit when recognizing, and the digit before the picture when drawing", () => {
    expect(pictureBeforeDigit("recognize")).toBe(true);
    expect(pictureBeforeDigit("draw")).toBe(false);
  });

  it("lists the markers the README names, in order", () => {
    expect(digitStream("recognize").map((token) => token.label)).toEqual(["IMAGE", "256 tile rows", "END_IMAGE", "TEXT", "digit", "END_TEXT"]);
    expect(digitStream("draw").map((token) => token.label)).toEqual(["TEXT", "digit", "END_TEXT", "IMAGE", "256 tile rows", "END_IMAGE"]);
  });

  it("clamps the step to the length of the chosen stream", () => {
    expect(streamLength("recognize")).toBe(6);
    expect(clampDigitStep(9, "recognize")).toBe(6);
    expect(clampDigitStep(9, "draw")).toBe(6);
    expect(clampDigitStep(-1, "draw")).toBe(0);
    expect(clampDigitStep(Number.NaN, "draw")).toBe(0);
  });
});
