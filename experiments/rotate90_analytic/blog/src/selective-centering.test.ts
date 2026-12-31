import { describe, expect, it } from "vitest";
import { findArticle } from "./articles.ts";
import { selectiveCentering } from "./selective-centering.ts";

const appendices = selectiveCentering.sections.filter(section => section.title.startsWith("Appendix"));
const rewards = [1, 0, 0, 0];
const answers = ["11", "10", "00", "00"];

/** Steps 2 and 3 of the update in the first appendix. */
function addUp(): Map<string, [number, number]> {
  const count = answers.length;
  const average = rewards.reduce((sum, reward) => sum + reward, 0) / count;
  const weights = new Map<string, [number, number]>();
  for (const [index, answer] of answers.entries()) {
    const advantage = 2 * count * (rewards[index] - average) / (count - 1);
    for (const [position, token] of [...answer].entries()) {
      const prefix = answer.slice(0, position);
      const row = weights.get(prefix) ?? [0, 0];
      row[Number(token)] += advantage / count;
      weights.set(prefix, row);
    }
  }
  return weights;
}

const softmax = (logits: readonly number[]) => {
  const total = logits.reduce((sum, logit) => sum + Math.exp(logit), 0);
  return logits.map(logit => Math.exp(logit) / total);
};

describe("the pseudocode of Capri-RL v2", () => {
  it("is published as two appendices", () => {
    expect(findArticle("capri-rl-v2")).toBe(selectiveCentering);
    expect(appendices.map(section => Boolean(section.pseudocode))).toEqual([true, true]);
  });

  it("reproduces the table of the four answers", () => {
    const weights = addUp();
    for (const [prefix, zero, one] of [["", -1 / 3, 1 / 3], ["1", -1 / 6, 1 / 2], ["0", -1 / 3, 0]] as const) {
      expect(weights.get(prefix)![0]).toBeCloseTo(zero, 12);
      expect(weights.get(prefix)![1]).toBeCloseTo(one, 12);
    }
  });

  it("gives the push of step 4 as the derivative of the objective", () => {
    const sampled = softmax([0.3, -0.2]);
    const logits = [-0.4, 0.9];
    for (const row of [[-1 / 3, 0], [-1 / 6, 1 / 2]]) {
      const mass = row[0] + row[1];
      const objective = (current: readonly number[]) => mass < 0
        ? current.reduce((sum, logit, token) => sum + (row[token] - mass * sampled[token]) * logit, 0)
        : current.reduce((sum, logit, token) => sum + row[token] * logit, 0)
          - mass * Math.log(current.reduce((sum, logit) => sum + Math.exp(logit), 0));
      const reference = mass < 0 ? sampled : softmax(logits);
      for (const token of [0, 1]) {
        const moved = (step: number) => logits.map((logit, index) => index === token ? logit + step : logit);
        const slope = (objective(moved(1e-5)) - objective(moved(-1e-5))) / 2e-5;
        expect(slope).toBeCloseTo(row[token] - mass * reference[token], 8);
      }
    }
  });

  it("counts the weights of the decoder", () => {
    expect((6 + 4) * 8 + 4 * 8 * 8 + 2 * 8 * 16 + 8).toBe(600);
    expect(appendices[1].pseudocode).toContain("600 in all");
  });
});
