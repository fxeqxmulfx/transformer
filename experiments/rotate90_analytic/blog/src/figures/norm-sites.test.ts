import { describe, expect, it } from "vitest";
import { afterSite, attentionMask, capriNorm, jointDivisor, maskBits, normSites, residualGain, rmsOf } from "./norm-sites.ts";

describe("normalization sites of masks 675 and 12290", () => {
  it("decomposes both masks into their switches", () => {
    expect(maskBits(capriNorm)).toEqual([512, 128, 32, 2, 1]);
    expect(maskBits(attentionMask)).toEqual([8192, 4096, 2]);
  });

  it("brings a normalized row to RMS 1 and leaves raw sites alone", () => {
    for (const site of normSites) {
      const after = afterSite(site);
      if (site.mode === "row") after.forEach((row) => expect(rmsOf(row)).toBeCloseTo(1, 12));
      if (site.mode === "raw") expect(after).toEqual(site.rows);
    }
  });

  it("keeps the query-to-key length ratio under the joint divisor", () => {
    const joint = normSites.find((site) => site.mode === "joint")!;
    const [q, k] = afterSite(joint);
    expect(rmsOf([...q, ...k])).toBeCloseTo(1, 12);
    expect(rmsOf(q) / rmsOf(k)).toBeCloseTo(rmsOf(joint.rows[0]) / rmsOf(joint.rows[1]), 12);
    expect(jointDivisor([2, 0], [0, 0])).toBeCloseTo(1, 12);
  });

  it("gives four blocks visited once the gain 1/√8", () => {
    expect(residualGain(4)).toBeCloseTo(1 / Math.sqrt(8), 12);
    expect(residualGain(4, 2)).toBeCloseTo(1 / Math.sqrt(12), 12);
  });

  it("starts the toy table row near the initial RMS of 1/8", () => {
    expect(rmsOf(normSites[0].rows[0])).toBeCloseTo(0.136, 3);
  });
});
