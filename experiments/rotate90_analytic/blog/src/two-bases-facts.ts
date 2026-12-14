import { runs } from "./two-bases-runs.ts";
import type { Reading, SeedRun } from "./two-bases-runs.ts";
import { pairs } from "./two-bases-pairs.ts";
import type { PairsRun } from "./two-bases-pairs.ts";

/**
 * The numbers the two-bases note reads off the runs. Each is computed from the exported data, so
 * the text cannot drift from it.
 */

export const span = (values: readonly number[]) => [Math.min(...values), Math.max(...values)] as const;
const sum = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);

/** The seeds that stopped after 100 epochs above 99%, and those that ran out of epochs. */
export const held = runs.seeds.filter((run) => run.log.hold !== null);
export const missed = runs.seeds.filter((run) => run.log.hold === null);
export const seedOf = (seed: number) => runs.seeds.find((run) => run.seed === seed)!;

export const streakStart = span(held.map((run) => run.log.hold!.fromEpoch));
export const stopEpoch = span(held.map((run) => run.log.hold!.toEpoch));
export const endHeld = span(held.map((run) => run.log.end.held.accuracy));
export const endLoss = span(held.map((run) => run.log.end.held.loss));
/** The share of hidden triples a held seed still gets wrong at its stop. */
export const endWrong = span(held.map((run) => 1 - run.log.end.held.accuracy));
export const zeroHeld = span(runs.seeds.map((run) => run.final.quotientZero.held));

/** The sum of the `n` largest of `shares`. */
export const largestSum = (shares: readonly number[], n: number) => sum([...shares].sort((p, q) => q - p).slice(0, n));
/** The frequencies of the `n` largest of `shares`, which run from frequency 1. */
export const largestFrequencies = (shares: readonly number[], n: number) =>
  shares.map((share, i) => ({ k: i + 1, share })).sort((p, q) => q.share - p.share).slice(0, n).map(({ k }) => k);

/** The road a seed takes: the quotient reaches the scores mostly through waves, or through characters. */
export function road(reading: Reading): "waves" | "characters" | "both" {
  const waves = largestSum(reading.through.waves, 4);
  const characters = largestSum(reading.through.characters, 6);
  if (waves > 0.75) return "waves";
  if (waves < 0.25) return "characters";
  return characters > 0.2 ? "both" : "waves";
}
export const byWaves = runs.seeds.filter((run) => road(run.final) === "waves");
export const byBoth = runs.seeds.filter((run) => road(run.final) === "both");
export const byCharacters = runs.seeds.filter((run) => road(run.final) === "characters");

/** The mirror of a character frequency: k and 96 − k carry the same real power. */
const fold = (k: number) => {
  const r = ((k % 96) + 96) % 96;
  return r > 48 ? 96 - r : r;
};
/** Whether a seed's six largest characters are the first six multiples of its largest one. */
export function harmonics(run: SeedRun) {
  const top = largestFrequencies(run.final.through.characters, 6);
  const multiples = new Set(Array.from({ length: 6 }, (_, j) => fold((j + 1) * top[0])));
  return top.every((k) => multiples.has(k));
}
export const harmonicSeeds = byCharacters.filter(harmonics);

/** For the character seeds: shares of the scores. */
const characterFinals = byCharacters.map((run) => run.final);
export const characterShares = {
  waves: span(characterFinals.map((r) => largestSum(r.through.waves, 4))),
  characters: span(characterFinals.map((r) => largestSum(r.through.characters, 6))),
  allCharacters: span(characterFinals.map((r) => sum(r.through.characters))),
  clockShape: span(characterFinals.map((r) => r.clock.shapeShare)),
  dirichletShape: span(characterFinals.map((r) => r.dirichlet.shapeShare)),
  quotient: span(characterFinals.map((r) => r.profiles.quotient)),
  quotientShift: span(characterFinals.map((r) => r.profiles.quotientShift)),
  scaled: span(characterFinals.map((r) => r.profiles.scaled)),
  /** Of each seed's largest character, the share of its table of (c, q) that is a function of q − c. */
  shifted: span(characterFinals.map((r) => r.through.shifted[largestFrequencies(r.through.characters, 1)[0] - 1])),
  rest: span(characterFinals.map((r) => r.partShares[8])),
};
export const clockMargins = span(runs.seeds.map((run) => run.final.clock.margin));

/** At the position of b after the last block: the share of the stream that is a function of x, and its best character and wave. */
export const lastAtB = (run: SeedRun) => run.final.positionB[run.final.positionB.length - 1];
const others = runs.seeds.filter((run) => run.seed !== 1);
export const bestCharacterAtB = span(others.map((run) => lastAtB(run).character![1]));
export const bestWaveAtB = span(others.map((run) => lastAtB(run).wave![1]));

/** Seed 1's snapshots before and after it changed basis, and seed 3's first one after epoch 0. */
export const seed1 = seedOf(1);
export const seed1Before = seed1.snapshots!.find((r) => r.update === 20000)!;
export const seed1After = seed1.snapshots!.find((r) => r.update === 30000)!;
export const seed3 = seedOf(3);
export const seed3Early = seed3.snapshots!.find((r) => r.update === 40000)!;

/** The weakest hidden triple of each seed, and the spans of its clock lead and its rest. */
export const weakestClock = span(runs.seeds.map((run) => run.final.weakest.parts[0]));
export const weakestRest = span(runs.seeds.map((run) => run.final.weakest.parts[8]));
export const weakestMargin = span(runs.seeds.map((run) => run.final.weakest.margin));

/** The largest |seen lift + held lift| of the a, b, c and x parts over the seeds: the halves are equal, so the two lifts cancel. */
export const liftImbalance = Math.max(
  ...runs.seeds.flatMap((run) => [3, 4, 5, 6].map((i) => Math.abs(run.final.seen.lift[i] + run.final.held.lift[i]))),
);
export const liftLargest = Math.max(...runs.seeds.flatMap((run) => [3, 4, 5, 6].map((i) => Math.abs(run.final.held.lift[i]))));

/** The cells of a function of (x, c, q): 97³. */
export const cells = 97 ** 3;

/** The standard normal tail P(Z > t), by the complementary error function of Abramowitz and Stegun 7.1.26 (error below 1.5 · 10⁻⁷). */
function upperTail(t: number) {
  const x = t / Math.SQRT2;
  const k = 1 / (1 + 0.3275911 * x);
  const poly = k * (0.254829592 + k * (-0.284496736 + k * (1.421413741 + k * (-1.453152027 + k * 1.061405429))));
  return (poly * Math.exp(-x * x)) / 2;
}

/**
 * The share of the power that the largest `k` of `n` independent standard normal terms hold, for
 * large `n`: with t the level that `k / n` of the |Z| exceed, E[Z²; |Z| > t] = 2 (t φ(t) + P(Z > t)).
 */
export function noiseTop(k: number, n: number) {
  let [low, high] = [0, 40];
  for (let i = 0; i < 200; i++) {
    const t = (low + high) / 2;
    if (2 * upperTail(t) > k / n) low = t;
    else high = t;
  }
  const t = low;
  return 2 * ((t * Math.exp((-t * t) / 2)) / Math.sqrt(2 * Math.PI) + upperTail(t));
}

/** The rest readings of the character seeds, and their spans. */
const characterRests = byCharacters.map((run) => run.rest);
const last = (r: (typeof characterRests)[number]) => r.writes.writes[r.writes.writes.length - 1];
export const restFacts = {
  top1000: span(characterRests.map((r) => r.restWritings.top1000.share)),
  top10000: span(characterRests.map((r) => r.restWritings.top10000.share)),
  noise1000: noiseTop(1000, cells),
  noise10000: noiseTop(10000, cells),
  /** The best 32 learned functions of each coordinate (index 5 of 1, 2, 4, 8, 16, 32, 64). */
  learnedC: span(characterRests.map((r) => r.restLearned.c[5])),
  learnedX: span(characterRests.map((r) => r.restLearned.x[5])),
  learnedQ: span(characterRests.map((r) => r.restLearned.q[5])),
  /** What taking away the parts of a, b, c, x and s costs the hidden half, and what taking away the Dirichlet part gains. */
  inputsCost: span(characterRests.map((r) => r.needs.accuracy[0] - r.needs.accuracy[3])),
  dirichletGain: span(characterRests.map((r) => r.needs.accuracy[4] - r.needs.accuracy[0])),
  /** The last write, FFN 4: its share of the scores and of the rest, and its own rest. */
  lastScores: span(characterRests.map((r) => last(r).scores)),
  lastRest: span(characterRests.map((r) => last(r).rest)),
  lastOwn: span(characterRests.map((r) => last(r).own)),
  /** Its units' input: a function of (x, c), and additive. */
  quotient: span(characterRests.map((r) => r.units.quotient)),
  additive: span(characterRests.map((r) => r.units.additive)),
  top16: span(characterRests.map((r) => r.units.top16)),
};

/** The median of a list. */
export const median = (values: readonly number[]) => {
  const sorted = [...values].sort((p, q) => p - q);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};

/** A seed's units: the median share of a unit's function of x in its best character and in its best wave, and the same of its function of c. */
export function unitMedians(run: SeedRun) {
  const column = (name: string) => run.rest.units.units.map((u) => u[run.rest.units.columns.indexOf(name)]);
  return { xCharacter: median(column("xCharacter")), xWave: median(column("xWave")), cCharacter: median(column("cCharacter")), cWave: median(column("cWave")) };
}
export const characterUnits = {
  xCharacter: span(byCharacters.map((run) => unitMedians(run).xCharacter)),
  xWave: span(byCharacters.map((run) => unitMedians(run).xWave)),
  cBest: span(byCharacters.map((run) => Math.max(unitMedians(run).cCharacter, unitMedians(run).cWave))),
};
export const seed1Units = unitMedians(seedOf(1));
export const seed1Last = seedOf(1).rest.writes.writes[seedOf(1).rest.writes.writes.length - 1];

/**
 * The share of the power that the best `k` of `n` learned functions of one coordinate would hold
 * if the table were Gaussian noise of `n` by `m` cells: by the Marchenko–Pastur law of the
 * eigenvalues of its Gram matrix, ratio γ = n / m, the largest `k / n` of them.
 */
export function noiseLearned(k: number, n: number, m: number) {
  const gamma = n / m;
  const [low, high] = [(1 - Math.sqrt(gamma)) ** 2, (1 + Math.sqrt(gamma)) ** 2];
  const density = (x: number) => Math.sqrt(Math.max(0, (high - x) * (x - low))) / (2 * Math.PI * gamma * x);
  const steps = 200_000;
  const width = (high - low) / steps;
  let [mass, power] = [0, 0];
  for (let i = steps - 1; i >= 0 && mass < k / n; i--) {
    const x = low + (i + 0.5) * width;
    mass += density(x) * width;
    power += x * density(x) * width;
  }
  return power;
}

/** The character seeds whose hidden accuracy rises when the rest is taken away, and those whose accuracy falls; the first without the seed that never held. */
const change = (run: SeedRun) => run.rest.needs.accuracy[1] - run.rest.needs.accuracy[0];
export const restHelps = byCharacters.filter((run) => change(run) > 0);
export const restCosts = byCharacters.filter((run) => change(run) < 0);
export const restHelpsHeld = restHelps.filter((run) => run.log.hold !== null);

export const restMore = {
  noiseLearned32: noiseLearned(32, 97, 97 * 97),
  /** The gain of the seeds that gain, among those that held, and the cost of those that lose. */
  gain: span(restHelpsHeld.map(change)),
  cost: span(restCosts.map((run) => -change(run))),
  /** The fewest and the most training triples of one pair (x, c) over every seed. */
  pairCoverage: [Math.min(...runs.seeds.map((run) => run.pairCoverage[0])), Math.max(...runs.seeds.map((run) => run.pairCoverage[1]))] as const,
};
/** How much seed 1's hidden accuracy moves under the three ablations, at most. */
export const seed1Moves = Math.max(...[1, 3, 4].map((i) => Math.abs(seedOf(1).rest.needs.accuracy[i] - seedOf(1).rest.needs.accuracy[0])));

/**
 * The mean share of a random real function of one remainder in its best wave: its power splits
 * over the 48 pairs ψₘ, ψ₉₇₋ₘ in shares distributed as the spacings of 47 uniform points, and the
 * largest of n such spacings has mean Hₙ / n, here H₄₈ / 48.
 */
export const randomBestWave = Array.from({ length: 48 }, (_, i) => 1 / (i + 1)).reduce((a, b) => a + b, 0) / 48;
/**
 * The mean share of a random real function of one remainder in its best wave or character,
 * whichever holds more, as Figure 3 places a unit: 10.5%, from 20,000 draws of
 * `randomBestShares` (10.498% ± 0.016%). It has no closed form; the test draws it again.
 */
export const randomBestEither = 0.105;
/**
 * Draws `n` random real functions of one remainder, Gaussian at each of the 97 points and
 * centered, and returns the mean of their best wave's share and of their best wave or character's,
 * the shares as `best_frequencies` of `bases.rs` computes them: a wave pair's power over the
 * centered function's, a character pair's over the 96 nonzero points.
 */
export function randomBestShares(n: number, seed = 12345) {
  const p = 97, order = 96;
  const log = new Array<number>(p).fill(-1);
  for (let k = 0, v = 1; k < order; k++, v = (v * 5) % p) log[v] = k;
  let state = seed | 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  /** For each frequency 1 to 48, its cosine and sine at every point; a point without an angle, 0. */
  const table = (angle: (f: number, v: number) => number | null) =>
    Array.from({ length: 48 }, (_, i) => {
      const angles = Array.from({ length: p }, (_, v) => angle(i + 1, v));
      return { cos: angles.map((t) => (t === null ? 0 : Math.cos(t))), sin: angles.map((t) => (t === null ? 0 : Math.sin(t))) };
    });
  const waves = table((m, v) => (2 * Math.PI * ((m * v) % p)) / p);
  const characters = table((k, v) => (v === 0 ? null : (2 * Math.PI * ((k * log[v]) % order)) / order));
  const power = (f: number[], { cos, sin }: { cos: number[]; sin: number[] }) => {
    let [re, im] = [0, 0];
    for (let v = 0; v < p; v++) {
      re += f[v] * cos[v];
      im += f[v] * sin[v];
    }
    return re * re + im * im;
  };
  let [wave, either] = [0, 0];
  for (let t = 0; t < n; t++) {
    const raw = Array.from({ length: p }, gauss);
    const mean = raw.reduce((a, b) => a + b, 0) / p;
    const f = raw.map((x) => x - mean);
    const total = f.reduce((a, b) => a + b * b, 0);
    const bestWave = Math.max(...waves.map((angles) => (2 * power(f, angles)) / p / total));
    const bestCharacter = Math.max(...characters.map((angles, i) => ((i === 47 ? 1 : 2) * power(f, angles)) / order / total));
    wave += bestWave / n;
    either += Math.max(bestWave, bestCharacter) / n;
  }
  return { wave, either };
}
/** The binomial coefficient n choose k, in floating point. */
export const choose = (n: number, k: number) => Array.from({ length: k }, (_, i) => (n - i) / (i + 1)).reduce((a, b) => a * b, 1);
/**
 * The probability that the largest of the n spacings of n − 1 uniform points is at most x:
 * Σⱼ (−1)ʲ C(n, j) (1 − j x)₊ⁿ⁻¹ (Whitworth). With n = 48 it is the law of the best wave's share.
 */
export function largestSpacingBelow(x: number, n = 48) {
  let sum = 0;
  for (let j = 0; j <= n && j * x < 1; j++) sum += (j % 2 ? -1 : 1) * choose(n, j) * (1 - j * x) ** (n - 1);
  return sum;
}
/** The median share of a random real function of one remainder in its best wave, by bisection on that law. */
export const randomBestWaveMedian = (() => {
  let [low, high] = [1 / 48, 1];
  for (let i = 0; i < 60; i++) {
    const middle = (low + high) / 2;
    if (largestSpacingBelow(middle) < 0.5) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
})();
/** The seeds' units: the median share of their function of c in its best wave, and in its best character. */
export const unitC = {
  wave: span(byCharacters.map((run) => unitMedians(run).cWave)),
  character: span(byCharacters.map((run) => unitMedians(run).cCharacter)),
};
/**
 * How far the hidden-pair accuracy of a uniform guess strays from 1/97 nineteen times in twenty:
 * 1.96 standard deviations of the mean of `draws` independent guesses, one per triple or one per pair.
 */
export const guessBand = (draws: number) => 1.96 * Math.sqrt(((1 / 97) * (96 / 97)) / draws);
/**
 * The two-sided p-value of Fisher's exact test when `k` of `n` runs fail in one group and none of
 * `n` in the other: the groups have the same size, so each tail is C(n, k) / C(2n, k).
 */
export const fisherNoneOther = (k: number, n: number) => Math.min(1, (2 * choose(n, k)) / choose(2 * n, k));
/** The gap between the accuracy the analysis finds on a seed's hidden half, in binary64, and the training program's, in BF16. */
export const precisionGap = (run: SeedRun) => run.rest.needs.accuracy[0] - run.log.end.held.accuracy;

/** The hidden-pairs runs: the road a run ends on, by its last analyzed model. */
export const endRoad = (run: PairsRun) => run.roads[run.roads.length - 1];
/**
 * A run ends on the road of waves when the additive clock makes up more than half of its scores,
 * on the road of characters when its six largest characters of x carry more than a quarter of its
 * scores, and on neither otherwise.
 */
export function pairsRoad(run: PairsRun): "waves" | "characters" | "none" {
  const r = endRoad(run);
  if (r.clock > 0.5) return "waves";
  return r.characters6 > 0.25 ? "characters" : "none";
}
/** The updates of the schedule: 2,000 epochs of 451,632 triples, 2,048 an update, rounded up as the trainer does. */
export const scheduleUpdates = Math.ceil((2000 * 451632) / 2048);
/**
 * The rate of update `step` (from 1) as a fraction of its peak, as `wsd` of the trainer's
 * `main.rs` sets it: a linear warmup over the first 1% of the updates, then 1, then a cosine to 0
 * over the last 10%. Weight decay shrinks each weight by the rate times the decay, so it falls too.
 */
export function rateFraction(step: number, updates = scheduleUpdates) {
  const warmup = Math.max(1, Math.round(0.01 * updates));
  const cooldown = updates - Math.round(0.1 * updates);
  if (step > cooldown) return 0.5 * (1 + Math.cos((Math.PI * (step - cooldown)) / (updates - cooldown)));
  return Math.min(1, step / warmup);
}
/** The last update before the cooldown, where the rate starts to fall. */
export const cooldownStart = scheduleUpdates - Math.round(0.1 * scheduleUpdates);
/** A run's best report of the other hidden triples while the rate was at its peak, `[update, held, pairs]`. */
export const bestAtPeak = (run: PairsRun) =>
  run.log.path.filter((report) => report[0] <= cooldownStart).reduce((best, report) => (report[1] > best[1] ? report : best));
/** A run learned when it ends with more than half of the other hidden triples right. */
export const learned = (run: PairsRun) => run.log.end.held.accuracy > 0.5;
/** A setting of the sweep, `rate/decay`. */
export const settingOf = (run: PairsRun) => `${run.rate}/${run.decay}`;
/** The settings in the order the note takes them: the note's recipe, a lower rate, then weight decay. */
export const pairsSettings = ["0.01/0", "0.003/0", "0.01/1", "0.01/0.1", "0.01/0.01", "0.003/0.1"].filter((s) => pairs.runs.some((run) => settingOf(run) === s));
export const runsOf = (setting: string) => pairs.runs.filter((run) => settingOf(run) === setting);
export const pairsRunOf = (setting: string, seed: number) => runsOf(setting).find((run) => run.seed === seed)!;

export const pairsWaves = pairs.runs.filter((run) => pairsRoad(run) === "waves");
export const pairsCharacters = pairs.runs.filter((run) => pairsRoad(run) === "characters" && learned(run));
/** Runs that end on characters but answer at most half of the other hidden triples. */
export const pairsPartial = pairs.runs.filter((run) => pairsRoad(run) === "characters" && !learned(run));
export const pairsNone = pairs.runs.filter((run) => pairsRoad(run) === "none");
/** The runs that end on waves after a phase of answering 90% of the other hidden triples with the hidden pairs still below 5%. */
export const pairsPhase = pairsWaves.filter((run) => run.log.first.pairsAtHeld90 !== null && run.log.first.pairsAtHeld90 < 0.05);

const hidden = pairs.runs[0].hide;
export const pairsFacts = {
  hide: hidden,
  hiddenTriples: hidden * 96,
  /** Of the note's recipe with pairs hidden. */
  recipe: runsOf("0.01/0"),
  recipeLearned: runsOf("0.01/0").filter(learned),
  waves: {
    pairs: span(pairsWaves.map((run) => run.log.end.pairs.accuracy)),
    held: span(pairsWaves.map((run) => run.log.end.held.accuracy)),
    clock: span(pairsWaves.map((run) => endRoad(run).clock)),
    waves4: span(pairsWaves.map((run) => endRoad(run).waves4)),
    waves12: span(pairsWaves.map((run) => endRoad(run).waves12)),
    characters6: span(pairsWaves.map((run) => endRoad(run).characters6)),
    /** The most triples of the whole hidden half that a run on the clock answers wrong at the end. */
    wrong: Math.max(...pairsWaves.map((run) => endRoad(run).wrong)),
  },
  characters: {
    pairs: span(pairsCharacters.map((run) => run.log.end.pairs.accuracy)),
    best: Math.max(...pairsCharacters.map((run) => run.log.bestPairs)),
    loss: span(pairsCharacters.map((run) => run.log.end.pairs.loss)),
    held: span(pairsCharacters.map((run) => run.log.end.held.accuracy)),
    clock: span(pairsCharacters.map((run) => endRoad(run).clock)),
    characters6: span(pairsCharacters.map((run) => endRoad(run).characters6)),
  },
  /** The best hidden-pair accuracy of any report of a run that never ends on waves. */
  othersBest: Math.max(...pairs.runs.filter((run) => pairsRoad(run) !== "waves").map((run) => run.log.bestPairs)),
};
