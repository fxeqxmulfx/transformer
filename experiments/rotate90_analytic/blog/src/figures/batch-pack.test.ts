import { describe, expect, it } from "vitest";
import { axisWindows, digitWindows, lastBatch, pipelineLanes, slotCounts, toyDistinct, updatesPerEpoch, windowsPerDigit } from "./batch-pack.ts";

describe("SD19 batch preparation", () => {
  it("walks an epoch in 1,076 slices, the last of 246 digits", () => {
    expect(updatesPerEpoch).toBe(1076);
    expect(lastBatch).toBe(246);
  });

  it("cuts 128 pixels into 19 windows of 7 or 8 that share an edge", () => {
    expect(windowsPerDigit).toBe(361);
    expect(new Set(digitWindows.map((window) => window.width))).toEqual(new Set([7, 8]));
    expect(digitWindows.at(-1)).toEqual({ start: 120, width: 8 });
    for (let i = 1; i < digitWindows.length; ++i) expect(digitWindows[i].start).toBe(digitWindows[i - 1].start + digitWindows[i - 1].width - 1);
    expect(axisWindows(16, 2, 1)).toEqual([{ start: 0, width: 8 }, { start: 7, width: 9 }]);
  });

  it("counts pixel and Pad slots of one digit", () => {
    expect(slotCounts()).toEqual({ covered: 146 * 146, pad: 361 * 64 - 146 * 146, total: 23_104 });
  });

  it("stores the blank toy windows once", () => {
    expect(toyDistinct()).toEqual({ windows: 64, distinct: 29, inked: 28 });
  });

  it("leaves the GPU idle only while the first batch is built", () => {
    expect(pipelineLanes(1).gpu).toMatch(/waits/);
    expect(pipelineLanes(3)).toEqual({ cpu: "build batch 3", gpu: "trains on batch 2" });
  });
});
