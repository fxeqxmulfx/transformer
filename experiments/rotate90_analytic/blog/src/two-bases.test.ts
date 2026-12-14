import { describe, expect, it } from "vitest";
import { initialState, transition } from "./core.ts";
import { routeView } from "./figures/two-bases-route.ts";
import { unitsView } from "./figures/two-bases-units.ts";
import { spectraView } from "./figures/two-bases-spectra.ts";
import { twoBases } from "./two-bases.ts";
import {
  byBoth,
  byCharacters,
  byWaves,
  held,
  liftImbalance,
  missed,
  noiseLearned,
  noiseTop,
  randomBestWave,
  restCosts,
  restFacts,
  restHelps,
  restHelpsHeld,
  restMore,
  seed1Moves,
  unitMedians,
} from "./two-bases-facts.ts";
import { basisFunction, gaussSize, inCharacters, inWaves } from "./two-bases-math.ts";
import { runs } from "./two-bases-runs.ts";

describe("the two bases", () => {
  it("gives every Gauss sum of a nontrivial character and a nonconstant wave the size √97", () => {
    for (const [k, m] of [[1, 1], [5, 43], [48, 2], [95, 96], [32, 17]]) expect(gaussSize(k, m)).toBeCloseTo(Math.sqrt(97), 10);
    expect(gaussSize(0, 3)).toBeCloseTo(1, 10);
  });

  it("spreads a wave over the characters, 97/9,216 each and 1/9,216 to the trivial one", () => {
    for (const m of [1, 43, 96]) {
      const shares = inCharacters(basisFunction("wave", m));
      expect(shares[0]).toBeCloseTo(1 / 9216, 12);
      for (const share of shares.slice(1)) expect(share).toBeCloseTo(97 / 9216, 12);
      expect(inWaves(basisFunction("wave", m))[m]).toBeCloseTo(1, 12);
    }
  });

  it("spreads a character over the 96 nonconstant waves, 1/96 each", () => {
    for (const k of [1, 5, 48]) {
      const shares = inWaves(basisFunction("character", k));
      expect(shares[0]).toBeCloseTo(0, 12);
      for (const share of shares.slice(1)) expect(share).toBeCloseTo(1 / 96, 12);
      expect(inCharacters(basisFunction("character", k))[k]).toBeCloseTo(1, 12);
    }
  });
});

describe("the figures", () => {
  it("reads out Figure 1 in words", () => {
    expect(spectraView("wave", 1).readout).toBe("ψ₁: all of its power in one wave; 95 characters with 1.05% each, and 0.01% in χ₀.");
    expect(spectraView("character", 5).readout).toBe("χ₅: 96 waves with 1.04% each, and none in ψ₀; all of its power in one character.");
    expect(spectraView("wave", 7).waves.bars.filter((bar) => bar.chosen)).toHaveLength(1);
  });

  it("draws Figure 2 from the runs, one bar per frequency", () => {
    const view = routeView(1);
    expect(view.characters).toHaveLength(48);
    expect(view.waves).toHaveLength(48);
    expect(view.waves[42].title.startsWith("43:")).toBe(true);
    expect(view.readout).toContain("ψ43");
    expect(routeView(-1).seed).toBe(runs.seeds[0].seed);
  });

  it("keeps the figures' choices in the store", () => {
    let state = initialState("");
    expect(state.twoBases).toEqual({ kind: "wave", k: 1, seed: 1, unitsSeed: 0 });
    state = transition(state, { type: "set-two-bases-function", kind: "character" });
    state = transition(state, { type: "set-two-bases-function", k: 60 });
    expect(state.twoBases).toMatchObject({ kind: "character", k: 48 });
    state = transition(state, { type: "set-two-bases-function", k: 0.2 });
    expect(state.twoBases.k).toBe(1);
    expect(transition(state, { type: "set-two-bases-seed", seed: 3 }).twoBases.seed).toBe(3);
    expect(transition(state, { type: "set-two-bases-units-seed", seed: 1 }).twoBases.unitsSeed).toBe(1);
  });
});

describe("the runs", () => {
  it("has ten seeds, nine of them stopped by the hold", () => {
    expect(runs.seeds).toHaveLength(10);
    expect(held).toHaveLength(9);
    expect(missed.map((run) => run.seed)).toEqual([7]);
    expect(runs.certificate).toBeCloseTo(Math.LN2 / runs.half, 9);
  });

  it("sorts the seeds by road as the note tells it", () => {
    expect(byWaves.map((run) => run.seed)).toEqual([1]);
    expect(byBoth.map((run) => run.seed)).toEqual([2]);
    expect(byCharacters).toHaveLength(8);
  });

  it("tells the counts the text spells out", () => {
    const text = JSON.stringify(twoBases);
    expect(text).toContain("In nine seeds the characters win at the position of b.");
    expect(text).toContain("Three of the nine favour χ₄₈");
    expect(text).toContain("Seed 9 began its streak only after epoch 1,800");
  });

  it("balances the lifts of the two halves", () => {
    expect(liftImbalance).toBeLessThan(1e-3);
  });
});

describe("the note", () => {
  it("opens with a TL;DR and prints every number", () => {
    expect(twoBases.sections[0].title).toBe("TL;DR");
    const text = JSON.stringify(twoBases);
    expect(text).not.toMatch(/NaN|undefined|Infinity|\[object|\$\{/);
  });
});

describe("the rest", () => {
  it("computes the noise baselines it compares with", () => {
    // Every term of a table of noise: the whole power. A tenth, beyond t = 1.645: 2 (t φ(t) + 0.05) = 0.439.
    expect(noiseTop(97 ** 3, 97 ** 3)).toBeCloseTo(1, 4);
    expect(noiseTop(97 ** 3 / 10, 97 ** 3)).toBeCloseTo(0.4393, 3);
    // Every learned function holds everything; a square-ish noise spreads, a thin one barely.
    expect(noiseLearned(97, 97, 97 * 97)).toBeCloseTo(1, 3);
    expect(noiseLearned(32, 97, 97 * 97)).toBeGreaterThan(32 / 97);
    expect(noiseLearned(32, 97, 97 * 97)).toBeLessThan(0.4);
    // H₄₈ / 48: the mean largest share of 48 uniform spacings.
    expect(randomBestWave).toBeCloseTo(0.0929, 4);
  });

  it("is more than noise and less than simple in every character seed", () => {
    expect(restFacts.top1000[0]).toBeGreaterThan(restFacts.noise1000);
    expect(restFacts.top10000[1]).toBeLessThan(0.5);
    expect(restFacts.learnedC[1]).toBeLessThan(0.6);
  });

  it("splits the character seeds by what taking it away does, as the text tells", () => {
    // Every character seed changes one way or the other, and the seed that never held is among those it helps.
    expect(restHelps.length + restCosts.length).toBe(byCharacters.length);
    expect(restHelps).toContain(missed[0]);
    expect(restHelpsHeld).toHaveLength(restHelps.length - 1);
    expect(restCosts.length).toBeGreaterThan(0);
    // The parts of one variable cost every character seed, the Dirichlet part helps every one, seed 1 hardly moves.
    expect(restFacts.inputsCost[0]).toBeGreaterThan(0);
    expect(restFacts.dirichletGain[0]).toBeGreaterThan(0);
    expect(seed1Moves).toBeLessThan(0.001);
    expect(restMore.gain[0]).toBeGreaterThan(0);
  });

  it("is written by the last feed-forward layer, whose units read c in no basis", () => {
    for (const run of byCharacters) {
      const writes = run.rest.writes.writes;
      const largest = writes.reduce((a, b) => (b.rest > a.rest ? b : a));
      expect(largest).toBe(writes[writes.length - 1]);
      expect(unitMedians(run).xCharacter).toBeGreaterThan(unitMedians(run).xWave);
    }
    expect(restFacts.lastOwn[0]).toBeGreaterThan(0.5);
    expect(restMore.pairCoverage[0]).toBeGreaterThan(0);
  });

  it("draws Figure 3 with one dot per unit", () => {
    const view = unitsView(0);
    expect(view.dots).toHaveLength(128);
    expect(view.readout).toMatch(/^Seed 0: /);
    for (const dot of view.dots) {
      expect(dot.cx).toBeGreaterThanOrEqual(8);
      expect(dot.cy).toBeLessThanOrEqual(92);
    }
  });
});
