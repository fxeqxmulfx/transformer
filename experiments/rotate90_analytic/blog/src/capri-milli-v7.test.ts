import { describe, expect, it } from "vitest";
import { findArticle } from "./articles.ts";
import { capriMilliV7 } from "./capri-milli-v7.ts";
import { initialState, transition } from "./core.ts";
import { compareDivision, divisionPasses, divisionSeeds } from "./figures/paired-division.ts";
import experiment from "../../../capri_milli_v7/README.md?raw";
import divisionProof from "../../../../src/Transformer/CapriMilli/V7/Division.lean?raw";

const route = "#/notes/" + capriMilliV7.id;
const text = JSON.stringify(capriMilliV7);

describe("Paired Capri-Milli v7 division study", () => {
  it("publishes an English experiment with the figure and the methods link", () => {
    expect(findArticle(capriMilliV7.id)).toBe(capriMilliV7);
    expect(capriMilliV7.sections[0].title).toBe("TL;DR");
    expect(capriMilliV7.sections.filter(section => section.pairedDivision)).toHaveLength(1);
    for (const section of capriMilliV7.sections) {
      if (section.relatedArticle) expect(findArticle(section.relatedArticle)).toBeDefined();
    }
  });

  it("agrees with every frozen checkpoint count in the pass sweep", () => {
    for (const seed of divisionSeeds) {
      for (const [index, label] of ["B3", "Norm-E"].entries()) {
        const counts = divisionPasses.map(passes =>
          compareDivision([seed], passes).combined.bars[index].correct.toLocaleString("en-US"));
        expect(experiment).toContain(`| ${label} | ${seed} | ${counts.join(" | ")} |`);
      }
    }
  });

  it("uses the Lean observations and agrees on all fifteen single-seed omissions", () => {
    const names = ["one", "three", "five", "seven", "ten"];
    for (const [index, passes] of divisionPasses.entries()) {
      const { rows, combined } = compareDivision(divisionSeeds, passes);
      const pairs = rows.map(row => "⟨" + row.bars.map(bar => bar.correct).join(", ") + "⟩");
      expect(divisionProof).toContain("| ." + names[index] + " => ⟨" + pairs.join(", ") + "⟩");
      expect(combined.difference).toBeGreaterThan(0);
      for (const omitted of divisionSeeds) {
        const remaining = divisionSeeds.filter(seed => seed !== omitted);
        const result = compareDivision(remaining, passes).combined;
        expect(Math.sign(result.difference)).toBe(omitted === 101 ? -1 : 1);
      }
    }
  });

  it("counts the learned numbers of the pseudocode for both tasks", () => {
    const controls = 16 * 128 + 16 + 16 + 8;
    const count = (vocabulary: number) => vocabulary * 128 + 4 * 6 * 128 ** 2 + 8 * 2 * 256 * 64 + controls;
    const appendix = capriMilliV7.sections.filter(section => section.pseudocode).map(section => section.pseudocode).join();
    for (const vocabulary of [68, 97]) {
      const label = count(vocabulary).toLocaleString("en-US");
      expect(experiment).toContain(label);
      expect(appendix).toContain(label);
      expect(text).toContain(label);
    }
  });

  it("reverses the lead when the middle seed is omitted", () => {
    const all = compareDivision(divisionSeeds, 5).combined;
    expect(all.total).toBe(144000);
    expect(all.bars.map(bar => bar.correct)).toEqual([117774, 95706]);
    expect(all.difference).toBe(22068);
    expect(compareDivision([100, 102], 5).combined.difference).toBe(-25037);
    expect(compareDivision([100, 101], 5).combined.difference).toBe(47134);
    for (const bar of all.bars) expect(text).toContain(bar.percent.toFixed(2) + "%");
    expect(text).toContain((100 * (108650 - 68622) / 451632).toFixed(2) + " percentage points");
    expect(text).toContain((33351 - 22108).toLocaleString("en-US"));
  });

  it("keeps at least one seed, changes depth independently and resets on navigation", () => {
    const initial = initialState(route);
    const pair = transition(initial, { type: "toggle-division-seed", seed: 101 });
    const single = transition(pair, { type: "toggle-division-seed", seed: 100 });
    expect(single.pairedDivision.seeds).toEqual([102]);
    expect(transition(single, { type: "toggle-division-seed", seed: 102 })).toBe(single);
    const deeper = transition(single, { type: "set-division-passes", passes: 7 });
    expect(deeper.pairedDivision).toEqual({ seeds: [102], passes: 7 });
    const restored = transition(deeper, { type: "toggle-division-seed", seed: 100 });
    expect(restored.pairedDivision.seeds).toEqual([100, 102]);
    const journal = transition(restored, { type: "show-journal" });
    expect(transition(journal, { type: "location-changed", hash: route })).toEqual(initial);
  });
});
