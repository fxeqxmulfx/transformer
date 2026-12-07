import { describe, expect, it } from "vitest";
import { bandAngle, bandAxis, bandSpeed, frameAngles, leropeFrames, radians } from "./lerope-dials.ts";

describe("two-axis LeRoPE bands", () => {
  it("gives each row band and its column partner the same four base speeds", () => {
    const speeds = Array.from({ length: 8 }, (_, band) => bandSpeed(band));
    [1, 1, 0.1, 0.1, 0.01, 0.01, 0.001, 0.001].forEach((speed, band) => expect(speeds[band]).toBeCloseTo(speed, 12));
    expect([0, 1, 2, 3].map(bandAxis)).toEqual(["row", "column", "row", "column"]);
  });

  it("matches the native check at head width 8: positions (7, 7) and (8, 7)", () => {
    [7, 7, 0.07, 0.07].forEach((angle, band) => expect(bandAngle(band, { rows: 7, columns: 7 }, 0, 8)).toBeCloseTo(angle, 12));
    expect(bandAngle(2, { rows: 8, columns: 7 }, 0, 8)).toBeCloseTo(0.08, 12);
    expect(bandAngle(1, { rows: 7, columns: 7 }, Math.log(2), 8)).toBeCloseTo(14, 12);
  });

  it("turns only the column bands for a horizontal step and scales one learned band", () => {
    expect(frameAngles(leropeFrames[1]).map((angle) => Number(angle.toFixed(6)))).toEqual([0, 1, 0, 0.1, 0, 0.01, 0, 0.001]);
    const learned = frameAngles(leropeFrames.at(-1)!);
    expect(learned[3]).toBeCloseTo(0.6, 12);
    expect(learned[1]).toBe(3);
  });

  it("prints dial values briefly", () => {
    expect(radians(64)).toBe("64");
    expect(radians(0.6000000000000001)).toBe("0.6");
    expect(radians(0.0639999)).toBe("0.064");
  });
});
