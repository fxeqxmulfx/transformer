import { describe, expect, it } from "vitest";
import { aim, bounds, chains, clearedByPass, clearedTables, clearsOneAPass, divisions, fullRuns, hidden, isAimed, learnedAt, pairRun, pairsPass, past, slowReports, stopped, stoppedAimed, stoppedBlind, unrelatedRms } from "./capri-milli-v3-facts.ts";
import { accuracy, divisionRuns, lookupRun, lookupRuns, pairRuns, reach, runsWith, testAt, v3Runs } from "./capri-milli-v3-runs.ts";
import { capriMilliV3 } from "./capri-milli-v3.ts";
import { initialState, transition } from "./core.ts";
import { accuracyView, percent, seedLabels, shade } from "./figures/lookup-accuracy.ts";
import { ladderView } from "./figures/lookup-ladder.ts";
import { waveView } from "./figures/lookup-wave.ts";

describe("the runs", () => {
  it("holds five seeds of v3, each tested at 1, 2, 3, 5 and 10 passes on 4,096 questions a length", () => {
    expect(v3Runs.map((run) => run.seed)).toEqual([0, 1, 2, 3, 4]);
    for (const run of v3Runs) {
      expect(run.test.map((test) => test.passes)).toEqual([1, 2, 3, 5, 10]);
      for (const test of run.test) {
        expect(test.asked).toBe(4096);
        expect(test.right).toHaveLength(10);
        expect(test.rms).toHaveLength(test.passes + 1);
      }
      expect([run.layers, run.width, run.heads, run.feedForward, run.least, run.most]).toEqual([2, 128, 4, 512, 1, 5]);
    }
  });

  it("has five seeds of each compared activation, two on one seed, and the same size throughout", () => {
    for (const activation of ["bounded-silu", "silu", "gated-6", "gated", "squared"]) expect(runsWith(activation)).toHaveLength(5);
    for (const activation of ["tied-swiglu", "capped-tied-swiglu"]) expect(runsWith(activation).map((run) => run.seed)).toEqual([1]);
    const [least, most] = bounds(fullRuns.map((run) => run.parameters));
    expect(most / least).toBeLessThan(1.01);
    expect(lookupRuns.length - fullRuns.length).toBe(3);
  });

  it("counts the longest chain with every shorter one above the cut", () => {
    const test = { passes: 1, asked: 10, right: [10, 9, 8, 10], rms: [], rmsAtAnswer: [] };
    expect(reach(test as never)).toBe(2);
    expect(reach({ ...test, right: [8] } as never)).toBe(0);
    expect(reach({ ...test, right: [9, 9] } as never)).toBe(2);
    expect(clearedTables([[0.2, 0.2, 1], [0.95, 0.2, 1], [0.95, 0.91, 0.2]])).toEqual([0, 1, 2]);
  });
});

describe("what the text says of the runs", () => {
  const [seed0, seed1, seed2, seed3, seed4] = v3Runs;

  it("has two seeds at ten hops, two at eight just short of nine, and one at four", () => {
    expect(v3Runs.map((run) => reach(testAt(run, 5)))).toEqual([10, 8, 10, 8, 4]);
    for (const run of [seed1, seed3]) {
      const nine = testAt(run, 5).right[8] / 4096;
      expect(nine).toBeGreaterThan(0.88);
      expect(nine).toBeLessThan(0.9);
      expect(chains(run).slice(0, 3)).toEqual([1, 3, 5]);
      expect(clearedByPass(run, 5)).toEqual([1, 3, 5, 7, 9]);
    }
    expect(testAt(seed4, 5).right.slice(0, 4)).toEqual([4096, 4096, 4096, 4096]);
    expect(accuracy(testAt(seed4, 5))).toBeCloseTo(0.52, 2);
  });

  it("has half of the runs stop at R − 1, clearing one table a pass, and no run between", () => {
    expect([fullRuns.length, stopped.length, past.length]).toEqual([30, 15, 15]);
    expect(stopped.every(clearsOneAPass)).toBe(true);
    expect(Math.min(...past.map((run) => reach(testAt(run, 5))))).toBe(6);
    expect(hidden.map((run) => reach(testAt(run, 5)))).toHaveLength(2);
  });

  it("separates heads that are aimed at the next row from heads that are not", () => {
    expect([stoppedBlind.length, stoppedAimed.length]).toEqual([12, 3]);
    expect(past.every(isAimed)).toBe(true);
    expect(Math.max(...stoppedBlind.map((run) => aim(run)))).toBeLessThan(0.12);
    expect(Math.min(...[...stoppedAimed, ...past].map((run) => aim(run)))).toBeGreaterThan(0.93);
    const atTen = (run: (typeof past)[number]) => reach(testAt(run, 10));
    expect(Math.max(...stoppedBlind.map(atTen))).toBeLessThan(5);
    expect(Math.min(...stoppedAimed.map(atTen))).toBeGreaterThanOrEqual(5);
  });

  it("has seeds 1 and 3 slow in every report of their wait, and telling at ten passes", () => {
    for (const run of [seed1, seed3]) {
      const [four, five] = [learnedAt(run, 4)!, learnedAt(run, 5)!];
      const wait = run.climb.filter(([at]) => at > four && at < five);
      expect(wait.length).toBeGreaterThan(10);
      expect(slowReports(run)).toEqual(wait);
      expect(Math.min(...wait.map((report) => report[5]))).toBeGreaterThan(Math.max(...slowReports(seed4).map((report) => report[5])));
    }
    for (const run of [seed0, seed2]) expect(learnedAt(run, 5)! - learnedAt(run, 4)!).toBeLessThan(1000);
    expect(learnedAt(seed4, 5)).toBeUndefined();
  });

  it("looks ahead only from block 2 in seeds 1 and 3", () => {
    for (const run of [seed1, seed3]) {
      const ahead = run.traces["5"].ahead;
      expect(Math.max(...ahead.filter((_, visit) => visit % 2 === 0).flat())).toBeLessThan(0.3);
      expect(Math.min(...ahead.filter((_, visit) => visit % 2 === 1).map((shares) => shares[0]))).toBeGreaterThan(0.8);
    }
  });

  it("shrinks the stream in the first pass and ends above the estimate at ten", () => {
    expect(unrelatedRms(5, 5)).toBeCloseTo(Math.SQRT2, 10);
    for (const run of v3Runs) {
      expect(testAt(run, 5).rms[1]).toBeLessThan(0.75);
      expect(testAt(run, 10).rms[10]).toBeGreaterThan(unrelatedRms(10, 10));
      for (const test of run.test) for (const rms of test.rms) expect(Math.max(rms, 1 / rms)).toBeLessThan(3);
    }
  });

  it("reads the losses of the early runs as guesses on a half and on a quarter of the questions", () => {
    for (const loss of lookupRun("shuffled-answer-L2").trainLoss) expect(Math.abs(loss - Math.log(5) / 2)).toBeLessThan(0.02);
    for (const loss of lookupRun("anywhere-source-L2").trainLoss) expect(Math.abs(loss - Math.log(5) / 4)).toBeLessThan(0.02);
    for (const label of ["anywhere-answer-L2", "shuffled-answer-L2", "anywhere-source-L2"]) {
      const run = lookupRun(label);
      expect([run.seed, run.activation, run.decay, run.updates]).toEqual([0, "silu", 0.0001, 10000]);
    }
  });

  it("solves the division once in 21 runs at the high rate, and counts seven activations at the low one", () => {
    expect(divisionRuns.filter((run) => run.rate === 0.01)).toHaveLength(21);
    expect(divisionRuns.filter((run) => run.rate === 0.01 && run.held > 0.99).map((run) => [run.activation, run.seed])).toEqual([["silu", 0]]);
    expect(divisionRuns.filter((run) => run.rate === 0.003)).toHaveLength(7);
    expect(divisions("bounded-silu", 0.003)[0].first[2]).toBeLessThan(divisions("silu", 0.003)[0].first[2]!);
  });

  it("answers pairs never met only in the long run, after the other held-out triples", () => {
    expect(pairRuns.map((run) => [run.seed, run.updates]).sort()).toEqual([[0, 100000], [0, 441047], [1, 100000]]);
    for (const run of pairRuns) expect([run.activation, run.rate, run.decay, run.hide, run.hiddenTriples]).toEqual(["bounded-silu", 0.003, 0.01, 500, 500 * 96]);
    expect(pairRun(0, 100000).held).toBeGreaterThan(0.999);
    expect(pairRun(0, 100000).hidden).toBeLessThan(0.0104);
    expect(pairRun(1, 100000).held).toBeLessThan(0.02);
    const long = pairRun(0, 441047);
    expect(long.hidden).toBeGreaterThan(0.999);
    for (const [update, held, hidden] of long.path) {
      if (update >= 100000) expect(held).toBeGreaterThan(0.99);
      if (update <= 130000) expect(hidden).toBeLessThan(0.02);
    }
    expect(pairsPass(long, 0.9) - pairsPass(long, 0.1)).toBeLessThan(20000);
  });

  it("moves the activation by less than the change of its bound", () => {
    const [before, after] = [6.07676355567, 6];
    for (let x = -50; x <= 50; x += 0.01) {
      const at = (bound: number) => (bound * Math.tanh(x / bound)) / (1 + Math.exp(-x));
      expect(Math.abs(at(before) - at(after))).toBeLessThan(before - after);
    }
  });

  it("counts the example of one pair twice: 68 / 52 = 61 / 1 = 61", () => {
    expect([(52 * 61) % 97, (61 + 1) % 97]).toEqual([68, 62]);
  });
});

describe("the note", () => {
  it("opens with a TL;DR, prints every number, and has a title that fits a Hacker News line", () => {
    expect(capriMilliV3.sections[0].title).toBe("TL;DR");
    const text = JSON.stringify(capriMilliV3);
    expect(text).not.toMatch(/NaN|undefined|Infinity|\[object|\$\{/);
    expect(text).not.toMatch(/RESULTS|PLACEHOLDER|TODO/);
    expect(capriMilliV3.title.replace(/ \(WIP\)$/, "").length).toBeLessThanOrEqual(80);
  });

  it("shows each figure once, in reading order", () => {
    expect(capriMilliV3.sections.flatMap((section) => section.lookup ?? [])).toEqual(["accuracy", "wave", "ladder"]);
  });

  it("keeps every table's rows as wide as its headings", () => {
    for (const { table } of capriMilliV3.sections) for (const row of table?.rows ?? []) expect(row).toHaveLength(table!.headings.length);
  });
});

describe("the figures", () => {
  it("draw every seed at every number of passes", () => {
    for (const label of seedLabels) {
      expect(accuracyView(label).rows.map((row) => row.cells.length)).toEqual([10, 10, 10, 10, 10]);
      for (const passes of [1, 2, 3, 5, 10]) {
        const view = waveView(label, passes);
        expect(view.rows).toHaveLength(11);
        expect(view.rows.every((row) => row.cells.length === 2 * passes + 1)).toBe(true);
      }
      const ladder = ladderView(label);
      expect(ladder.paths).toHaveLength(5);
      expect(ladder.paths.at(-1)!.chosen).toBe(true);
      expect(ladder.paths.map((path) => path.points).join()).not.toMatch(/NaN|undefined/);
    }
  });

  it("leave a guess white, fill a sure answer, and print 100 only when nothing was missed", () => {
    expect([shade(0.2), shade(0.1), shade(1)]).toEqual([0, 0, 1]);
    expect([percent(1), percent(4095 / 4096), percent(0.9487)]).toEqual(["100", ">99", "95"]);
  });

  it("fall back to a known seed and number of passes", () => {
    expect(accuracyView("no such run").label).toBe(seedLabels[0]);
    expect(waveView(seedLabels[2], 4).passes).toBe(5);
  });

  it("open on runs that exist and follow the messages of their controls", () => {
    let state = initialState("");
    expect(seedLabels).toEqual(expect.arrayContaining([state.lookup.accuracyRun, state.lookup.waveRun, state.lookup.ladderRun]));
    state = transition(state, { type: "set-lookup-accuracy-run", label: seedLabels[3] });
    state = transition(state, { type: "set-lookup-wave", passes: 10 });
    state = transition(state, { type: "set-lookup-wave", label: seedLabels[2] });
    state = transition(state, { type: "set-lookup-ladder-run", label: seedLabels[4] });
    expect(state.lookup).toEqual({ accuracyRun: seedLabels[3], waveRun: seedLabels[2], wavePasses: 10, ladderRun: seedLabels[4] });
  });
});
