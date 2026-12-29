import { describe, expect, it } from "vitest";
import { findArticle } from "./articles.ts";
import { initialState, transition } from "./core.ts";
import { readGeometry } from "./figures/read-geometry.ts";
import { normalizeOnWrite } from "./normalize-on-write.ts";
import attentionKernel from "../../../capri_milli_v7/src/kernels/attention.kernite?raw";

const text = JSON.stringify(normalizeOnWrite);
const route = "#/notes/" + normalizeOnWrite.id;

describe("Normalize on write, scale on read", () => {
  it("registers a methods note with a summary and a working diagram", () => {
    expect(findArticle(normalizeOnWrite.id)).toBe(normalizeOnWrite);
    expect(normalizeOnWrite.sections[0].title).toBe("TL;DR");
    expect(normalizeOnWrite.sections.filter(section => section.readGeometry)).toHaveLength(1);
    expect(text).not.toMatch(/NaN|undefined|Infinity|\[object|\$\{/);
  });

  it("recovers both coordinates of the two-layer residual with a zero query", () => {
    const weights = [1, 1 / Math.sqrt(2 * 2)];
    const mass = weights[0] + weights[1];
    const shares = weights.map(weight => Math.exp(Math.log(weight)) / mass);
    const read = [(shares[0] + shares[1]) * mass, (shares[0] - shares[1]) * mass];
    expect(text).toContain(`(${read.join(", ")})`);
    expect(text).toContain((1 + 8 / Math.sqrt(8)).toFixed(2));
  });

  it("distinguishes doubling the scores from doubling the weighted mean", () => {
    const firstShare = (scale: number) => 1 / (1 + Math.exp(scale * Math.log(1 / 2)));
    expect(firstShare(1)).toBeCloseTo(2 / 3, 14);
    expect(firstShare(2)).toBeCloseTo(4 / 5, 14);
    expect(text).toContain("⅘ and ⅕");
    expect(text).toContain("dot(scale × query, key)");
  });

  it("tracks the same two vectors as token values and projection columns", () => {
    const lengths = [3, 1];
    const mean = lengths.map(length => length / 2);
    expect(text).toContain(`(${mean.join(", ")})`);
    const head = mean.map((coordinate, index) => coordinate / (lengths[index] / Math.sqrt(2)));
    const projection = mean.map((coordinate, index) => coordinate / lengths[index]);
    expect(head).toEqual([Math.SQRT1_2, Math.SQRT1_2]);
    expect(projection).toEqual([0.5, 0.5]);
    expect(text).toContain("(√2/2, √2/2)");
    expect(text).toContain("24 + 8 × 2 = 40 projections");
    expect(text).toContain("gain × expand(hidden)");
    expect(text).toContain("√(outputWidth / inputWidth)");
  });

  it("matches the article’s natural-log scale to the head kernel’s base-two logarithm", () => {
    const coefficient = Number(attentionKernel.match(/mul\.rn\.f32\(scale,scale,([\d.]+)\)/)?.[1]);
    for (const position of [0, 1, 31, 143]) {
      expect(Math.log2(position + Math.E) * coefficient).toBeCloseTo(Math.log(position + Math.E) / Math.sqrt(32), 14);
    }
  });

  it("keeps the two unit writes on the circle and the mean at their midpoint", () => {
    for (let degrees = 0; degrees <= 180; degrees++) {
      const view = readGeometry(degrees);
      expect(Math.hypot(view.tipHorizontal, view.readVertical)).toBeCloseTo(132, 10);
      expect(view.readHorizontal).toBeCloseTo(132 + view.tipHorizontal, 10);
      expect(Math.hypot(view.readHorizontal, view.readVertical) / 132).toBeCloseTo(view.length, 10);
      expect(view.mean).toBeCloseTo(Math.cos(degrees * Math.PI / 360), 10);
      expect(view.length).toBeCloseTo(2 * view.mean, 10);
    }
    expect(readGeometry(0).length).toBe(2);
    expect(readGeometry(120).length).toBeCloseTo(1, 14);
    expect(readGeometry(180).length).toBe(0);
  });

  it("checks the inputs to the two controllers before complete cancellation", () => {
    for (const angle of [170, 179]) {
      const { mean, length } = readGeometry(angle);
      const normalized = mean / Math.sqrt(mean * mean + 0.00001);
      expect(text).toContain(length.toFixed(3));
      expect(text).toContain(normalized.toFixed(3));
    }
  });

  it("matches the twelve pairs of original final checkpoints", () => {
    const percent = (correct: number) => (100 * correct / (12 * 40960)).toFixed(2) + "%";
    const table = normalizeOnWrite.sections.find(section => section.table)?.table;
    expect(table?.rows).toEqual([
      ["5", percent(472458), percent(470751)],
      ["7", percent(474857), percent(482055)],
      ["10", percent(466393), percent(482400)],
    ]);
  });

  it("keeps the paired KL0 results separate from the historical controller study", () => {
    const percent = (correct: number) => (100 * correct / (3 * 40960)).toFixed(4) + "%";
    const table = normalizeOnWrite.sections.find(section => section.table?.headings.includes("v7 · Norm-E"))?.table;
    expect(table?.rows).toEqual([
      ["5", ...[100580, 106510, 122878].map(percent)],
      ["7", ...[112701, 107492, 122503].map(percent)],
      ["10", ...[122587, 118847, 120616].map(percent)],
    ]);
    expect(text).toContain("five passes as the v7 default");
    expect(text).toContain("from 2 to 15");
    expect(text).toContain("raised it to 377");
  });

  it("counts only visible writes when setting the depth scale", () => {
    expect(text).toContain(`2 + 5 × 4 + 2 = ${2 + 5 * 4 + 2}`);
    expect(text).toContain(`2 + 4 + 2 = ${2 + 4 + 2}`);
    expect(text).toContain("γ stays at 1/√8");
  });

  it("compares the same three modular division splits at five passes", () => {
    const table = normalizeOnWrite.sections.find(section => section.table?.headings[0] === "Seed")?.table;
    const counts = [[48000, 47971], [47666, 561], [22108, 47174]];
    expect(table?.rows).toEqual(counts.map((pair, index) =>
      [String(100 + index), ...pair.map(count => count.toLocaleString("en-US"))]));
    for (const column of [0, 1]) {
      const correct = counts.reduce((sum, pair) => sum + pair[column], 0);
      expect(text).toContain((100 * correct / (3 * 48000)).toFixed(2) + "%");
    }
    expect(text).toContain((100 * 561 / (500 * 96)).toFixed(2) + "%");
    expect(text).toContain((100 * 68622 / 451632).toFixed(2) + "%");
    expect(text).toContain((100 * 33351 / 48000).toFixed(2) + "%");
  });

  it("updates only through the reducer and resets the angle on returning", () => {
    const initial = initialState(route);
    const change = (degrees: number) => transition(initial, { type: "set-write-angle", degrees });
    expect(initial.writeAngle).toBe(90);
    expect(change(-10).writeAngle).toBe(0);
    expect(change(250).writeAngle).toBe(180);
    expect(change(Number.NaN)).toBe(initial);
    const edited = change(120);
    expect(edited.writeAngle).toBe(120);
    const journal = transition(edited, { type: "show-journal" });
    expect(transition(journal, { type: "location-changed", hash: route })).toEqual(initial);
  });
});
