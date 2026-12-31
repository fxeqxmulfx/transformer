import { describe, expect, it } from "vitest";
import { initialState, transition } from "./core.ts";
import { routeView } from "./figures/two-bases-route.ts";
import { unitsView } from "./figures/two-bases-units.ts";
import { pairsView } from "./figures/two-bases-pairs.ts";
import { compositionGroups, compositionView } from "./figures/two-bases-composition.ts";
import { waitChoices, waitView } from "./figures/two-bases-waits.ts";
import { entropyReadings, entropyView } from "./figures/two-bases-entropy.ts";
import { logs } from "./dirichlet.ts";
import { pairs } from "./two-bases-pairs.ts";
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
  endRoad,
  learned,
  pairsCharacters,
  pairsFacts,
  pairsPartial,
  pairsPhase,
  pairsRoad,
  pairsRunOf,
  pairsSettings,
  rateFraction,
  runsOf,
  scheduleUpdates,
  bestAtPeak,
  choose,
  cooldownStart,
  fisherNoneOther,
  guessBand,
  largestSpacingBelow,
  precisionGap,
  randomBestWaveMedian,
  randomBestEither,
  randomBestShares,
  unitC,
} from "./two-bases-facts.ts";
import { basisFunction, gaussSize, inCharacters, inWaves, wave } from "./two-bases-math.ts";
import { runs } from "./two-bases-runs.ts";
import pytorch from "../../../capri_milli_mixed/python/two_bases.py?raw";
import project from "../../../capri_milli_mixed/python/pyproject.toml?raw";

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
    expect(state.twoBases).toEqual({
      kind: "wave", k: 1, seed: 1, unitsSeed: 0, pairsSetting: "0.01/0",
      waitExperiment: "decay", compositionGroup: "both", crossingCriterion: "first", showPairingGrid: false,
    });
    state = transition(state, { type: "set-two-bases-function", kind: "character" });
    state = transition(state, { type: "set-two-bases-function", k: 60 });
    expect(state.twoBases).toMatchObject({ kind: "character", k: 48 });
    state = transition(state, { type: "set-two-bases-function", k: 0.2 });
    expect(state.twoBases.k).toBe(1);
    expect(transition(state, { type: "set-two-bases-seed", seed: 3 }).twoBases.seed).toBe(3);
    expect(transition(state, { type: "set-two-bases-units-seed", seed: 1 }).twoBases.unitsSeed).toBe(1);
    expect(transition(state, { type: "set-two-bases-pairs-setting", setting: "0.003/0.1" }).twoBases.pairsSetting).toBe("0.003/0.1");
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

describe("the paired interventions and the stricter split", () => {
  it("recovers the two unpermuted entropies from the spectra in Figure 1", () => {
    function meanEntropy(name: (quotient: number) => number) {
      let total = 0;
      for (let frequency = 1; frequency <= 48; frequency++) {
        const shares = inCharacters(quotient => wave(frequency, name(quotient)));
        for (const share of shares) if (share > 0) total -= share * Math.log(share);
      }
      return total / 48;
    }
    expect(meanEntropy(quotient => logs[quotient] + 1)).toBeCloseTo(entropyReadings[0].entropy, 10);
    expect(meanEntropy(quotient => quotient)).toBeCloseTo(entropyReadings[4].entropy, 10);
  });

  it("keeps the fifth observation that breaks the ordering of the first four", () => {
    const start = initialState("");
    const changed = transition(start, { type: "set-two-bases-crossing", criterion: "sustained" });
    const first = entropyView(start.twoBases.crossingCriterion);
    const sustained = entropyView(changed.twoBases.crossingCriterion);
    expect(first.points.map(point => point.update)).toEqual([11250, 84500, 88250, 52500, 115000]);
    expect(first.points[3].entropy).toBeGreaterThan(first.points[2].entropy);
    expect(first.points[3].update).toBeLessThan(first.points[1].update);
    expect(sustained.points.map(point => point.update)).toEqual([29500, 84500, 88250, 52500, 115000]);
    expect([first.ratio, sustained.ratio]).toEqual(["10.2", "3.9"]);
    for (const view of [first, sustained]) {
      for (const [index, point] of view.points.entries()) {
        expect(point.update % 250).toBe(0);
        if (index > 0) {
          expect(point.position).toBeGreaterThan(view.points[index - 1].position);
          expect(point.height < view.points[index - 1].height).toBe(point.name !== "Shuffle 72");
        }
      }
    }
    expect(changed.twoBases.compositionGroup).toBe("both");
  });

  it("keeps the pairing grid visible when changing the crossing criterion", () => {
    const shown = transition(initialState(""), { type: "toggle-two-bases-grid" });
    const changed = transition(shown, { type: "set-two-bases-crossing", criterion: "sustained" });
    expect(changed.twoBases.showPairingGrid).toBe(true);
    expect(entropyView(shown.twoBases.crossingCriterion).discrepancy).toEqual({ score: "0.04866", count: "28 of 120" });
    expect(entropyView(changed.twoBases.crossingCriterion).discrepancy).toEqual({ score: "0.03943", count: "44 of 120" });
    expect(transition(changed, { type: "toggle-two-bases-grid" }).twoBases.showPairingGrid).toBe(false);
  });

  it("selects each figure independently and keeps the thresholds with the correct runs", () => {
    const original = initialState("");
    const selected = transition(original, { type: "set-two-bases-composition-group", group: "addition" });
    for (const choice of waitChoices) {
      const changed = transition(selected, { type: "set-two-bases-wait-experiment", experiment: choice.experiment });
      expect(changed.twoBases.compositionGroup).toBe("addition");
      expect(changed.twoBases.waitExperiment).toBe(choice.experiment);
      const view = waitView(changed.twoBases.waitExperiment);
      const transplant = choice.experiment === "transplant";
      expect(view.threshold).toBe(transplant ? 10 : 50);
      expect(view.rows).toHaveLength(transplant ? 7 : 6);
      expect(view.rows.every(row => row.changed < row.reference)).toBe(true);
    }
    expect(original.twoBases.compositionGroup).toBe("both");
    expect(selected.twoBases.waitExperiment).toBe("decay");
    expect(waitView("decay").median).toBeCloseTo((6000 / 21750 + 5500 / 19000) / 2, 8);
    expect(waitView("transplant").median).toBeCloseTo(11500 / 28500, 8);
    expect(waitView("interaction").rows.find(row => row.seed === 107)?.changed).toBe(1000);
  });

  it("accounts for all triples and keeps the six tasks in the same order", () => {
    const groups = compositionGroups.map(compositionView);
    expect(groups.map(group => group.total)).toEqual([357281, 44160, 43680, 2400]);
    expect(groups.reduce((sum, group) => sum + group.total, 451632 + 4111)).toBe(97 * 96 * 97);
    for (const group of groups) {
      expect(group.rows.map(row => row.label)).toEqual(["Original", "Logarithm", "Shuffle 24", "Shuffle 48", "Shuffle 72", "Shuffle 96"]);
      expect(group.rows.every(row => row.correct >= 0 && row.correct <= group.total)).toBe(true);
    }
    expect(compositionView("both").rows.map(row => row.correct)).toEqual([3, 2386, 542, 0, 2, 5]);
    expect(compositionView("addition").rows[2].percent).toBeCloseTo(92.26, 2);
    expect(compositionView("division").rows[2].percent).toBeCloseTo(26.65, 2);
  });

  it("distinguishes the early readings, endpoint and matched-energy controls", () => {
    expect(twoBases.sections.flatMap(section => section.twoBases ?? [])).toEqual(["spectra", "route", "units", "pairs", "waits", "composition", "entropy"]);
    const tables = twoBases.sections.flatMap(section => section.table ?? []);
    const composition = tables.find(table => table.headings.includes("Correct at 441,047"))!;
    const readCount = (cell: string) => Number(cell.replaceAll(",", ""));
    expect(composition.rows.map(row => readCount(row[1]))).toEqual(compositionGroups.map(group => compositionView(group).rows[0].correct));
    expect(composition.rows.reduce((errors, row) => errors + readCount(row[4]) - readCount(row[3]), 0)).toBe(2);
    expect(composition.rows[3]).toEqual(["Both", "3", "115,000", "2,400", "2,400"]);
    const recovery = tables.find(table => table.headings.includes("Characters at equal energy"))!;
    expect(recovery.rows).toHaveLength(4);
    const total = 96 * 8 * 97;
    expect(Math.min(...recovery.rows.map(row => 100 * readCount(row[3]) / total))).toBeCloseTo(92.94, 2);
    expect(Math.max(...recovery.rows.map(row => 100 * readCount(row[4]) / total))).toBeCloseTo(5.37, 2);
  });
});

describe("the note", () => {
  it("gives each shortcut a unique native anchor outside the legacy hash routes", () => {
    const shortcuts = twoBases.sections.flatMap(section => section.jump ?? []);
    expect(twoBases.sectionNavigationTitle).toBeTruthy();
    expect(shortcuts.map(shortcut => shortcut.anchor)).toEqual([
      "bases", "weight-decay", "two-routes", "interventions", "mechanism", "composition", "spectral-entropy", "proofs", "cooldown",
    ]);
  });

  it("opens with a TL;DR and prints every number", () => {
    expect(twoBases.sections[0].title).toBe("TL;DR");
    const text = JSON.stringify(twoBases);
    expect(text).not.toMatch(/NaN|undefined|Infinity|\[object|\$\{/);
  });

  it("ends with the PyTorch seed and its dependencies, each file in full", () => {
    const listings = twoBases.sections.flatMap(({ listing }) => (listing ? [listing] : []));
    expect(listings.map((listing) => listing.text)).toEqual([pytorch, project]);
    expect(twoBases.sections.slice(-2).map((section) => section.listing?.text)).toEqual([pytorch, project]);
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

  it("gives the best wave of a random function its median and mean", () => {
    expect(largestSpacingBelow(1 / 48)).toBeCloseTo(0, 9);
    expect(largestSpacingBelow(1)).toBeCloseTo(1, 12);
    expect(largestSpacingBelow(randomBestWaveMedian)).toBeCloseTo(0.5, 9);
    // The mean is the integral of 1 − F, which must give H₄₈ / 48.
    const steps = 200000;
    let mean = 0;
    for (let i = 0; i < steps; i++) mean += (1 - largestSpacingBelow((i + 0.5) / steps)) / steps;
    expect(mean).toBeCloseTo(randomBestWave, 4);
    expect(randomBestWaveMedian).toBeGreaterThan(0.085);
    expect(randomBestWaveMedian).toBeLessThan(randomBestWave);
    // The units' c parts sit near that level in waves, and lower in characters, in every character seed.
    expect(unitC.wave[0]).toBeGreaterThan(0.08);
    expect(unitC.wave[1]).toBeLessThan(0.11);
    expect(unitC.character[1]).toBeLessThan(unitC.wave[1]);
  });

  it("draws the random baseline of Figure 3, best wave or character, and checks the draws on the best wave", () => {
    const { wave, either } = randomBestShares(4000);
    // The draws reproduce the exact mean of the best wave, H₄₈ / 48, within about three standard errors.
    expect(Math.abs(wave - randomBestWave)).toBeLessThan(0.001);
    expect(Math.abs(either - randomBestEither)).toBeLessThan(0.001);
    expect(randomBestEither).toBeGreaterThan(randomBestWave);
    const view = unitsView(0);
    expect(view.random.x).toBeCloseTo(8 + 88 * randomBestEither, 9);
  });

  it("scores every seed higher in binary64 than the training program in BF16", () => {
    for (const run of runs.seeds) expect(precisionGap(run)).toBeGreaterThan(0);
    expect(precisionGap(missed[0])).toBeGreaterThan(0.002);
    for (const run of runs.seeds.filter((r) => r !== missed[0])) expect(precisionGap(run)).toBeLessThan(0.0005);
    // Every stop is the first report 22,250 updates, 100.9 epochs, after its streak's start.
    for (const run of held) expect(run.log.hold!.to - run.log.hold!.from).toBe(22250);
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

describe("the hidden pairs", () => {
  const onClock = pairs.runs.filter((run) => pairsRoad(run) === "waves");
  const onCharacters = pairs.runs.filter((run) => pairsRoad(run) === "characters");

  it("puts weight decay first, with the shrink per update that each setting makes", () => {
    expect(twoBases.title.startsWith("With weight decay")).toBe(true);
    // A Hacker News title is at most 80 characters; the site adds its " (WIP)".
    expect(twoBases.title.replace(/ \(WIP\)$/, "").length).toBeLessThanOrEqual(80);
    expect(twoBases.sections[0].paragraphs![0].startsWith("With weight decay")).toBe(true);
    // The note names the clock settings by 10⁻⁴ and 3 · 10⁻⁴ per update, the failing ones by 10⁻³ or more.
    const shrink = (run: (typeof pairs.runs)[number]) => run.rate * run.decay;
    for (const run of [...runsOf("0.01/0.01"), ...runsOf("0.003/0.1")]) expect([1e-4, 3e-4]).toContainEqual(Number(shrink(run).toPrecision(6)));
    const strong = [...runsOf("0.01/0.1"), ...runsOf("0.01/1")];
    expect(strong.length).toBeGreaterThan(0);
    for (const run of strong) {
      expect(shrink(run)).toBeGreaterThanOrEqual(1e-3);
      expect(pairsRoad(run)).not.toBe("waves");
      expect(run.log.end.held.accuracy).toBeLessThan(0.3);
    }
    // Without decay no run takes the clock, and every one that learned took characters.
    const plain = pairs.runs.filter((run) => run.decay === 0);
    expect(plain.length).toBeGreaterThan(10);
    for (const run of plain) expect(pairsRoad(run)).not.toBe("waves");
    for (const run of plain.filter(learned)) {
      expect(pairsRoad(run)).toBe("characters");
      expect(run.log.bestPairs).toBeLessThan(0.03);
    }
  });

  it("hides 500 pairs, just over 5% of the 9,409, in every run", () => {
    expect(pairs.runs.every((run) => run.hide === 500)).toBe(true);
    expect(500 / 9409).toBeGreaterThan(0.05);
    expect(500 / 9409).toBeLessThan(0.055);
    expect(pairsFacts.hiddenTriples).toBe(48000);
  });

  it("separates the two roads by the clock, as the text tells", () => {
    expect(Math.min(...onClock.map((run) => endRoad(run).clock))).toBeGreaterThan(0.75);
    expect(Math.max(...onCharacters.map((run) => endRoad(run).clock))).toBeLessThan(0.15);
    // The four-wave rule of Figure 2 would not call every clock run waves.
    expect(pairsFacts.waves.waves4[0]).toBeLessThan(0.75);
  });

  it("answers the hidden pairs on the clock and guesses them on characters", () => {
    for (const run of onClock) {
      expect(run.log.end.pairs.accuracy).toBeGreaterThanOrEqual(pairsFacts.waves.pairs[0]);
      expect(endRoad(run).wrong).toBeLessThanOrEqual(pairsFacts.waves.wrong);
    }
    expect(pairsFacts.waves.pairs[0]).toBeGreaterThan(0.999);
    expect(pairsFacts.waves.wrong).toBeLessThan(0.001 * 451632);
    for (const run of onCharacters) expect(run.log.bestPairs).toBeLessThan(0.03);
    expect(pairsCharacters.length).toBeGreaterThan(0);
    expect(pairsPartial.length).toBeGreaterThan(0);
  });

  it("finds the clock only with weight decay", () => {
    for (const run of onClock) expect(run.decay).toBeGreaterThan(0);
    const decayed = [...runsOf("0.01/0.01"), ...runsOf("0.003/0.1")];
    expect(2 * decayed.filter((run) => pairsRoad(run) === "waves").length).toBeGreaterThan(decayed.length);
  });

  it("has the recipe's seeds stuck or on characters, none at 99%", () => {
    const recipe = runsOf("0.01/0");
    expect(recipe).toHaveLength(10);
    expect(Math.max(...recipe.map((run) => run.log.end.held.accuracy))).toBeLessThan(0.99);
    for (const run of recipe.filter((r) => pairsRoad(r) === "none")) expect(run.log.end.held.accuracy).toBeLessThan(0.05);
    expect(recipe.filter((r) => pairsRoad(r) === "characters" && !learned(r))).toHaveLength(1);
  });

  it("has runs with decay that learned late on characters", () => {
    const late = [...runsOf("0.01/0.01"), ...runsOf("0.003/0.1")].filter((run) => pairsRoad(run) === "characters");
    expect(late.length).toBeGreaterThan(0);
    for (const run of late) {
      expect(run.rate).toBe(0.003);
      expect(run.log.end.held.accuracy).toBeGreaterThan(0.95);
      expect(run.log.end.pairs.accuracy).toBeLessThan(0.02);
      // In the last tenth of 441,047 updates, where the rate falls.
      expect(run.log.first.held90!).toBeGreaterThan(0.9 * 441047);
    }
    // Seed 8 reached 90% with the rate still at about half its peak, seed 5 at about a tenth.
    expect(late.map((run) => Math.round(100 * rateFraction(run.log.first.held90!)))).toEqual([11, 54]);
  });

  it("had the late learners short of 90% and near chance on the pairs at the full shrink", () => {
    const late = [...runsOf("0.01/0.01"), ...runsOf("0.003/0.1")].filter((run) => pairsRoad(run) === "characters");
    expect(cooldownStart).toBe(396942);
    for (const run of late) {
      const [update, other, hiddenPairs] = bestAtPeak(run);
      expect(update).toBeLessThanOrEqual(cooldownStart);
      expect(other).toBeLessThan(0.9);
      expect(hiddenPairs).toBeLessThan(0.02);
    }
  });

  it("answers every hidden triple on twelve clock runs", () => {
    expect(pairs.runs.filter((run) => pairsRoad(run) === "waves" && endRoad(run).wrong === 0)).toHaveLength(12);
  });

  it("tells a uniform guess from the runs on characters", () => {
    // 1.96 · √(1/97 · 96/97 / 48,000) = 0.000904.
    expect(guessBand(48000)).toBeCloseTo(0.000904, 6);
    const recipe = runsOf("0.01/0").filter((run) => pairsRoad(run) === "characters");
    const outside = recipe.filter((run) => Math.abs(run.log.end.pairs.accuracy - 1 / 97) > guessBand(48000));
    expect(outside.map((run) => run.seed).sort()).toEqual([4, 5, 7, 9]);
    // One guess per hidden pair, as a function of the pair would make: 1.96 · √(1/97 · 96/97 / 500) = 0.00885, and all five inside.
    expect(guessBand(500)).toBeCloseTo(0.00885, 5);
    for (const run of recipe) expect(Math.abs(run.log.end.pairs.accuracy - 1 / 97)).toBeLessThan(guessBand(500));
  });

  it("counts the stalled seeds against a random half with Fisher's exact test", () => {
    const stalled = runsOf("0.01/0").filter((run) => run.log.end.seen.accuracy < 0.5);
    expect(stalled).toHaveLength(5);
    for (const run of stalled) {
      expect(run.log.end.seen.accuracy).toBeGreaterThan(0.2);
      expect(run.log.end.seen.accuracy).toBeLessThan(0.3);
    }
    expect(runs.seeds.filter((run) => run.log.end.seen.accuracy < 0.5)).toHaveLength(0);
    // 2 · C(10, 5) / C(20, 5) = 2 · 252 / 15,504.
    expect(choose(20, 5)).toBeCloseTo(15504, 9);
    expect(fisherNoneOther(5, 10)).toBeCloseTo((2 * 252) / 15504, 12);
  });

  it("follows the trainer's schedule", () => {
    expect(scheduleUpdates).toBe(441047);
    expect(rateFraction(1)).toBeCloseTo(1 / 4410, 12);
    expect(rateFraction(4410)).toBe(1);
    expect(rateFraction(396942)).toBe(1);
    expect(rateFraction(396943)).toBeLessThan(1);
    expect(rateFraction(396942 + 22052.5)).toBeCloseTo(0.5, 12);
    expect(rateFraction(441047)).toBeCloseTo(0, 12);
  });

  it("follows seed 3 from characters to the clock", () => {
    const run = pairsRunOf("0.01/0.01", 3);
    expect(pairsPhase).toContain(run);
    // The other hidden triples at 90% from update 64,250, the hidden pairs at 10% only from 153,000.
    expect(run.log.first.pairs10! - run.log.first.held90!).toBeGreaterThan(80000);
    const at = (update: number) => run.roads.find((r) => r.update === update)!;
    expect(at(100000).characters6).toBeGreaterThan(at(100000).waves4);
    expect(at(100000).clock).toBeLessThan(0.2);
    expect(at(100000).pairs!).toBeLessThan(0.02);
    expect(at(150000).clock).toBeLessThan(0.5);
    expect(at(200000).clock).toBeGreaterThan(0.5);
    expect(at(200000).pairs!).toBeGreaterThan(0.99);
  });

  it("draws Figure 4 with one path per run, the chosen setting on top", () => {
    const view = pairsView("0.01/0.01");
    expect(view.paths).toHaveLength(pairs.runs.length);
    expect(view.paths[view.paths.length - 1].chosen).toBe(true);
    expect(view.paths.filter((p) => p.chosen)).toHaveLength(runsOf("0.01/0.01").length);
    expect(view.readout).toMatch(/^Rate 10⁻², decay 0.01: /);
    expect(pairsView("nonsense").setting).toBe(pairsSettings[0]);
    for (const path of view.paths) expect(path.points).toMatch(/^[\d.]+,[\d.]+( [\d.]+,[\d.]+)*$/);
  });
});
