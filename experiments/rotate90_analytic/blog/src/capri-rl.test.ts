import { describe, expect, it } from "vitest";
import { capriRL } from "./capri-rl.ts";
import { articles } from "./articles.ts";

const text = JSON.stringify(capriRL);
const fixed = (value: number, digits: number) => value.toFixed(digits);
const softmax = (logits: readonly number[]) => {
  const exponentials = logits.map(Math.exp);
  const partition = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / partition);
};
const logits = [1, 0, -1];
const policy = softmax(logits);
const partition = logits.map(Math.exp).reduce((sum, value) => sum + value, 0);
const others = Math.exp(0) + Math.exp(-1);
const hot = softmax(logits.map((logit) => logit / 2));

describe("the note", () => {
  it("opens with a TL;DR, prints every number, and is listed", () => {
    expect(capriRL.sections[0].title).toBe("TL;DR");
    expect(text).not.toMatch(/NaN|undefined|Infinity|\[object|\$\{/);
    expect(articles).toContain(capriRL);
  });

  it("says nothing about where the method was used", () => {
    expect(text).not.toMatch(/\b(game|games|win|wins|winning|player|players|turn|turns|board|opponent|self-play)\b/i);
  });

  it("names the sections the Lean files cite", () => {
    const titles = capriRL.sections.map((section) => section.title);
    for (const title of [
      "The log-partition cancels",
      "A push that does not fade",
      "Why the push climbs",
      "The baseline, and the distribution that drew the action",
      "KL0: zero mismatch between the sampler and the trainer",
      "Where the advantage comes from",
    ]) expect(titles).toContain(title);
  });
});

describe("the numbers of the example", () => {
  it("computes the policy, the log-probabilities and the centered score", () => {
    expect(text).toContain(`Z = e¹ + e⁰ + e⁻¹ = 2.7183 + 1 + 0.3679 = ${fixed(partition, 4)}`);
    expect(text).toContain(`p = (${policy.map((value) => fixed(value, 4)).join(", ")})`);
    expect(text).toContain(`(${fixed(1 - policy[0], 4)}, −${fixed(policy[1], 4)}, −${fixed(policy[2], 4)})`);
    const logProbabilities = logits.map((logit) => logit - Math.log(partition));
    expect(text).toContain(`(${logProbabilities.map((value) => "−" + fixed(-value, 4)).join(", ")})`);
    const mean = policy.reduce((sum, value, index) => sum + value * logProbabilities[index], 0);
    expect(fixed(mean, 4)).toBe("-0.8324");
    const meanLogit = policy.reduce((sum, value, index) => sum + value * logits[index], 0);
    expect(fixed(meanLogit, 4)).toBe("0.5752");
    expect(fixed(logProbabilities[0] - mean, 4)).toBe("0.4248");
    expect(fixed(1 - meanLogit, 4)).toBe("0.4248");
  });

  it("prints the fading table as computed", () => {
    expect(fixed(others, 4)).toBe("1.3679");
    expect(fixed(others / Math.E, 4)).toBe("0.5032");
    const rows = capriRL.sections.find((section) => section.title === "A push that does not fade")!.table!.rows;
    for (const [step, probability, push, bound, centered] of rows) {
      const t = Number(step);
      const drawn = Math.exp(1 + t) / (Math.exp(1 + t) + others);
      const scientific = (value: number) => (value < 1e-3 ? value.toExponential(1).replace(/e-(\d+)/, "·10⁻$1").replace("10⁻5", "10⁻⁵") : fixed(value, 4));
      expect(probability).toBe(t === 10 ? fixed(drawn, 5) : fixed(drawn, 4));
      expect(push).toBe(scientific(1 - drawn));
      expect(bound).toBe(scientific((others / Math.E) * Math.exp(-t)));
      expect(centered).toBe(fixed(1 - policy[0], 4));
      expect(1 - drawn).toBeLessThanOrEqual((others / Math.E) * Math.exp(-t));
    }
  });

  it("computes the gradient of the expected return and the zero mean", () => {
    const gradient = [policy[0] * (1 - policy[0]), -policy[0] * policy[1], -policy[0] * policy[2]];
    expect(text).toContain(`(${fixed(gradient[0], 4)}, −${fixed(-gradient[1], 4)}, −${fixed(-gradient[2], 4)})`);
    expect(gradient.reduce((sum, value) => sum + value, 0)).toBeCloseTo(0, 12);
  });

  it("computes the hot sampler, its divergence and the drift", () => {
    expect(text).toContain(`s = softmax(z/2) = (${hot.map((value) => fixed(value, 4)).join(", ")})`);
    const gap = hot.map((value, index) => value - policy[index]);
    expect(text).toContain(`s − q = (−${fixed(-gap[0], 4)}, ${fixed(gap[1], 4)}, ${fixed(gap[2], 4)})`);
    const shift = gap.map((value) => -0.5 * value);
    expect(text).toContain(`(${fixed(shift[0], 4)}, −${fixed(-shift[1], 4)}, −${fixed(-shift[2], 4)})`);
    const divergence = hot.reduce((sum, value, index) => sum + value * Math.log(value / policy[index]), 0);
    expect(text).toContain(`KL(s‖q) = ${fixed(divergence, 4)} nats`);
    expect(text).toContain(`(${hot.map((value, index) => fixed(value / policy[index], 3)).join(", ")})`);
    const drift = gap.map((value) => 0.2 * value);
    expect(text).toContain(`0.2·(s − q) = (−${fixed(-drift[0], 4)}, ${fixed(drift[1], 4)}, ${fixed(drift[2], 4)})`);
  });

  it("computes the mass a rounded q loses", () => {
    const rounded = policy.map((value) => Math.floor(value * 65536) / 65536);
    const lost = 1 - rounded.reduce((sum, value) => sum + value, 0);
    expect(lost.toExponential(1)).toBe("1.5e-5");
    expect(text).toContain("δ = 1.5·10⁻⁵");
  });

  it("computes the λ-returns, their split and the advantage", () => {
    const decay = 0.99;
    for (const [count, weight] of [[10, "0.904"], [50, "0.605"], [100, "0.366"], [300, "0.049"]] as const)
      expect(fixed(decay ** count, 3)).toBe(weight);
    const next = 0.01 * 0.7 + decay * 1;
    const current = 0.01 * 0.6 + decay * next;
    expect(fixed(next, 3)).toBe("0.997");
    expect(fixed(current, 5)).toBe("0.99303");
    const split = 0.1 + decay * 0.1 + decay ** 2 * 0.3;
    expect(split).toBeCloseTo(current - 0.5, 12);
    expect(fixed(2 * (current - 0.5), 5)).toBe("0.98606");
    expect(fixed((1 + current) / 2, 6)).toBe("0.996515");
    expect(0.5 * 0.6 + 0.5 * (0.5 * 0.7 + 0.5 * 1)).toBeCloseTo(0.725, 12);
  });
});
