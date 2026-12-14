import type { Article } from "./articles.ts";
import { numbers } from "./i18n.ts";
import { subscript } from "./figures/two-bases-text.ts";
import { runs } from "./two-bases-runs.ts";
import {
  bestCharacterAtB,
  span,
  bestWaveAtB,
  byBoth,
  byCharacters,
  characterShares,
  clockMargins,
  endHeld,
  endLoss,
  endWrong,
  harmonicSeeds,
  held,
  largestFrequencies,
  largestSum,
  lastAtB,
  liftImbalance,
  liftLargest,
  missed,
  randomBestWave,
  restCosts,
  restFacts,
  restHelpsHeld,
  restMore,
  characterUnits,
  cells,
  seed1,
  seed1Last,
  seed1Moves,
  seed1Units,
  seed1After,
  seed1Before,
  seed3Early,
  seedOf,
  streakStart,
  weakestClock,
  weakestMargin,
  weakestRest,
  zeroHeld,
  endRoad,
  learned,
  pairsCharacters,
  pairsPartial,
  pairsFacts,
  pairsPhase,
  pairsRoad,
  pairsRunOf,
  pairsSettings,
  pairsWaves,
  rateFraction,
  runsOf,
  bestAtPeak,
  byWaves,
  fisherNoneOther,
  guessBand,
  precisionGap,
  randomBestWaveMedian,
  unitC,
} from "./two-bases-facts.ts";
import type { PairsRun } from "./two-bases-pairs.ts";
import pytorch from "../../../capri_milli_mixed/python/two_bases.py?raw";
import project from "../../../capri_milli_mixed/python/pyproject.toml?raw";

const { fixed, int, scientific } = numbers("en");
const pct = (x: number, digits = 0) => `${(100 * x).toFixed(digits)}%`;
const pcts = (s: readonly number[], digits = 0) => `${pct(s[0], digits)} to ${pct(s[1], digits)}`;
const two = (x: number) => fixed(x);
const twos = (s: readonly number[]) => `${two(s[0])} to ${two(s[1])}`;
const points = (s: readonly number[], digits = 1) => `${(100 * s[0]).toFixed(digits)} to ${(100 * s[1]).toFixed(digits)} points`;
const seedList = (runs: readonly { seed: number }[]) => list(runs.map((run) => run.seed));
const epoch = (x: number) => int(Math.round(x));
const list = (items: readonly (string | number)[]) =>
  items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
const chi = (k: number) => `χ${subscript(k)}`;
const psi = (m: number) => `ψ${subscript(m)}`;
const chars = (ks: readonly number[]) => ks.map(chi).join(", ");
const waves = (ms: readonly number[]) => ms.map(psi).join(", ");

const seven = missed[0];
/** The seeds whose quotient at the position of b, after the last block, is held more in a character than in a wave, and those of them that favour the Legendre symbol χ₄₈. */
const characterAtB = runs.seeds.filter((run) => lastAtB(run).character![1] > lastAtB(run).wave![1]);
const legendre = characterAtB.filter((run) => lastAtB(run).character![0] === 48);
const words = (n: number) => ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] ?? String(n);
const capital = (text: string) => text[0].toUpperCase() + text.slice(1);
const late = held.filter((run) => run.log.hold!.fromEpoch > 1800);
const weakestDirichlet = Math.max(...runs.seeds.map((run) => Math.abs(run.final.weakest.parts[1])));
const weakestInputs = Math.max(...runs.seeds.map((run) => Math.abs(run.final.weakest.parts.slice(3, 8).reduce((a, b) => a + b, 0))));
const seed2 = byBoth[0] ?? seedOf(2);
const seed0 = seedOf(0);
const seed3 = seedOf(3);
const seed1Waves = largestFrequencies(seed1.final.through.waves, 4);

/** The hidden-pairs runs the note reads. */
const roadAt = (run: PairsRun, update: number) => run.roads.find((r) => r.update === update)!;
const recipeRuns = runsOf("0.01/0");
const recipeLearned = recipeRuns.filter(learned);
const recipeStuck = recipeRuns.filter((run) => pairsRoad(run) === "none");
const recipePartial = recipeRuns.filter((run) => pairsRoad(run) === "characters" && !learned(run));
const decayed = [...runsOf("0.01/0.01"), ...runsOf("0.003/0.1")];
const decayedWaves = decayed.filter((run) => pairsRoad(run) === "waves");
const noDecay = pairsSettings.filter((setting) => setting.endsWith("/0")).flatMap(runsOf);
/** The runs with decay that end on characters, having learned only in the last tenth of the schedule. */
const lateCharacters = decayed.filter((run) => pairsRoad(run) === "characters");
const lateList = (f: (run: PairsRun) => string) => list(lateCharacters.map(f));
const switcher = pairsRunOf("0.01/0.01", 3);
const [switchBefore, switchDuring, switchAfter] = [100000, 150000, 200000].map((update) => roadAt(switcher, update));
const lowRateLearned = runsOf("0.003/0").filter(learned);
/** The runs without decay that answer more than half of the other hidden triples; the settings that shrink by 10⁻³ an update or more, and the most of the other hidden triples any of their runs ends with. */
const noDecayLearned = noDecay.filter(learned);
const strongDecay = [...runsOf("0.01/0.1"), ...runsOf("0.01/1")];
const strongBest = Math.max(...strongDecay.map((run) => run.log.end.held.accuracy));
const oneDecay = runsOf("0.01/1");
/** The values of c that a quotient x still meets in training, on average, and the seeds of each setting. */
const perX = 97 - pairsFacts.hide / 97;
const settingName = (setting: string) => {
  const [rate, decay] = setting.split("/").map(Number);
  return `${rate === 0.01 ? "10⁻²" : "3 · 10⁻³"} with decay ${decay}`;
};
const seedCounts = pairsSettings.map((setting) => `${settingName(setting)}, ${words(runsOf(setting).length)}`);
/** The epochs from a streak's start to its stop, the same for every stopped seed: the first report after 100 epochs. */
const streakLength = fixed(((held[0].log.hold!.to - held[0].log.hold!.from) * runs.batch) / runs.half, 1);
/** The analysis in binary64 against the training program in BF16, on the hidden half: seed 7 apart, and seed 7. */
const gaps = span(runs.seeds.filter((run) => run !== seven).map(precisionGap));
/** The hidden-pair accuracies of the recipe's runs on characters, against the band of a uniform guess. */
const recipeOnCharacters = [...recipeLearned, ...recipePartial];
const band = guessBand(pairsFacts.hiddenTriples);
const belowGuess = recipeOnCharacters.filter((run) => run.log.end.pairs.accuracy < 1 / 97 - band);
const aboveGuess = recipeOnCharacters.filter((run) => run.log.end.pairs.accuracy > 1 / 97 + band);
/** The same band for one guess per hidden pair, and the runs inside it. */
const pairBand = guessBand(pairsFacts.hide);
const insidePairBand = recipeOnCharacters.filter((run) => Math.abs(run.log.end.pairs.accuracy - 1 / 97) <= pairBand);
/** The runs on the clock that answer every triple of their hidden half. */
const flawless = pairsWaves.filter((run) => endRoad(run).wrong === 0);
/** The recipe's runs that fit less than half of their training half; on a random half no seed does, as the tests check. */
const stalled = recipeRuns.filter((run) => run.log.end.seen.accuracy < 0.5);

const HOLD_TABLE = {
  caption:
    `How each seed trained: the epoch at which its last streak of reports above 99% held-out began, the stop at the first report 100 epochs later (reports come every 250 updates, so ${streakLength} epochs after the start), and both whole halves at the end of the run, as the training program scores them in BF16. Seed 7 never held 99% and ran all 2,000 epochs.`,
  headings: ["Seed", "Streak from epoch", "Stop epoch", "Held-out accuracy", "Held-out loss", "Training accuracy"],
  rows: runs.seeds.map((run) => [
    String(run.seed),
    run.log.hold ? epoch(run.log.hold.fromEpoch) : "—",
    run.log.hold ? epoch(run.log.hold.toEpoch) : `${epoch(run.log.end.epoch)}, no stop`,
    pct(run.log.end.held.accuracy, 2),
    fixed(run.log.end.held.loss, 4),
    pct(run.log.end.seen.accuracy, 2),
  ]),
};

const B_TABLE = {
  caption:
    "At the position of b, after the last block: the share of the stream that is a function of the quotient x = a / b, and that function's largest character and largest additive wave with their shares of its power.",
  headings: ["Seed", "Function of x", "Largest character", "Largest wave"],
  rows: runs.seeds.map((run) => {
    const b = lastAtB(run);
    return [String(run.seed), pct(b.explained), `${chi(b.character![0])}: ${pct(b.character![1])}`, `${psi(b.wave![0])}: ${pct(b.wave![1])}`];
  }),
};

const ROAD_TABLE = {
  caption:
    "How the quotient reaches each seed's scores (Figure 2): the share of the scores carried by the four largest waves of x and by the six largest characters of x, and those characters; the additive clock's share of the scores without the answer's own value, and its margin; the same of the Dirichlet clock; and the share of the scores that is a function of x, c and q.",
  headings: ["Seed", "4 waves", "6 characters", "Largest characters", "Additive clock: shape / margin", "Dirichlet clock: shape / margin", "Function of (x, c, q)"],
  rows: runs.seeds.map((run) => {
    const r = run.final;
    return [
      String(run.seed),
      pct(largestSum(r.through.waves, 4)),
      pct(largestSum(r.through.characters, 6)),
      largestFrequencies(r.through.characters, 6).join(", "),
      `${pct(r.clock.shapeShare)} / ${two(r.clock.margin)}`,
      `${pct(r.dirichlet.shapeShare)} / ${two(r.dirichlet.margin)}`,
      pct(r.profiles.quotient),
    ];
  }),
};

const MARGIN_TABLE = {
  caption:
    "The weakest hidden triple of each seed at its end: its answer and strongest rival, and its margin split into the parts of the ledger. Every one is answered wrong.",
  headings: ["Seed", "Triple (a, b, c)", "Answer / rival", "Clock", "Dirichlet part", "Bias", "a, b, c, x, s parts", "Rest", "Margin"],
  rows: runs.seeds.map((run) => {
    const w = run.final.weakest;
    const inputs = w.parts.slice(3, 8).reduce((a, b) => a + b, 0);
    return [String(run.seed), `(${w.a}, ${w.b}, ${w.c})`, `${w.answer} / ${w.rival}`, two(w.parts[0]), two(w.parts[1]), two(w.parts[2]), two(inputs), two(w.parts[8]), two(w.margin)];
  }),
};

const PROVED = "Proved in Lean";
const CHECKED = "Proved in Lean, checked on the runs";
const MEASURED = "Measured on the ten seeds";
const SUPPOSED = "Working hypothesis";
const STATUS_TABLE = {
  caption: "What this note proves, what it measures and what it supposes.",
  headings: ["Statement", "Status"],
  rows: [
    ["Every Gauss sum of a nontrivial character and a nonconstant wave modulo 97 has size √97", PROVED],
    ["A nontrivial character holds the 96 nonconstant waves in amounts of size 1/√97, and a nonconstant wave holds the 95 nontrivial characters in amounts of size √97/96", PROVED],
    ["An additive clock, and a Dirichlet clock on the triples with a ≠ 0 and the candidates q ≠ c, is right on one triple exactly when it is right on all", CHECKED],
    ["The parts of a, b, c and x, the bias, and a part of the answer whose diagonal sums to 0, lift the answers by exactly 0 over the table", CHECKED],
    [`With weight decay shrinking the table and the matrices by 10⁻⁴ (decay 0.01 at the rate 10⁻²) or 3 · 10⁻⁴ (0.1 at 3 · 10⁻³) per update at the peak, ${decayedWaves.length} of ${decayed.length} runs with pairs hidden end with an additive clock; without decay, none of ${noDecay.length}; at 10⁻³ or more, no run ends above ${Math.ceil(100 * strongBest)}% of the other hidden triples`, "Measured on the hidden-pairs runs"],
    [`H1's prediction: with every triple of ${int(pairsFacts.hide)} pairs (x, c) hidden, the ${pairsCharacters.length} runs that end on characters with more than half of the other hidden triples right answer those pairs near chance, ${pcts(pairsFacts.characters.pairs, 1)}, and the ${pairsWaves.length} runs that end with an additive clock answer at least ${pct(pairsFacts.waves.pairs[0], 1)} of them`, "Measured on the hidden-pairs runs"],
    [`${held.length} of 10 seeds hold more than 99% of a sample of 16,384 hidden triples right for 100 epochs`, MEASURED],
    ["After the last block, the largest character of the quotient at the position of b outweighs its largest wave in every seed but seed 1", MEASURED],
    ["Seed 1 turns the quotient into additive waves in block 3 and answers with an additive clock; the character seeds answer with neither clock", MEASURED],
    ["In the character seeds, no writing of the rest in waves, characters or values over five coordinate systems, and no learned basis of one coordinate, holds most of it in few terms", MEASURED],
    ["The character seeds' last feed-forward layer writes most of the rest, and its units read x in characters and c in no basis", MEASURED],
    ["H2: weight decay puts these runs on the additive clock because the clock needs fewer weights than a function of every pair (x, c)", SUPPOSED],
  ],
};

export const twoBases: Article = {
  id: "capri-milli-two-bases",
  title: "With weight decay, a transformer solves (a/b + c) mod 97 for pairs it never saw (WIP)",
  lead: "Division wants Dirichlet's characters, addition wants Fourier's waves, and apart from the constant ones, each character is spread evenly over the waves and each wave over the characters. Trained on (a / b + c) mod 97 with a little weight decay, a four-block network pays for the change of basis and adds on a clock that answers pairs it never saw. Without decay it mostly keeps the characters, seems to learn the addition pair by pair, and misses a pair hidden whole about as often as a guess would.",
  topic: "experiments",
  createdAt: "2026-12-14T02:09:57Z",
  updatedAt: "2026-12-14T14:27:00Z",
  minutes: 40,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        `With weight decay, Capri-Milli, four blocks of width 128, computes (a / b + c) mod 97 on an additive clock and answers pairs it has never seen. We hid every triple of ${int(pairsFacts.hide)} random pairs of a quotient x = a / b and a shift c, trained on half of the table, none of it from those pairs, and asked about the hidden pairs. With decay shrinking the table and the matrices by 10⁻⁴ or 3 · 10⁻⁴ per update at the peak rate, ${decayedWaves.length} of ${decayed.length} runs end on the clock and answer at least ${pct(pairsFacts.waves.pairs[0], 1)} of the hidden pairs. Without decay none of ${noDecay.length} runs does: the ${words(noDecayLearned.length)} that answer more than half of the other hidden triples take the road of Dirichlet characters and answer the hidden pairs about as often as a guess, near 1 time in 97. A shrink of 10⁻³ per update or more left every run below ${Math.ceil(100 * strongBest)}% of the other hidden triples.`,
        `Why two roads? Division is simple in characters and addition in waves, and every Gauss sum has size √97, so each nontrivial character is spread evenly over the 96 nonconstant waves, and each nonconstant wave over the 95 nontrivial characters; that is proved in Lean. Without decay the networks avoid this change of basis: on a random half of the table ${words(byWaves.length)} seed of ten pays for it, and the ${words(byCharacters.length)} that keep the characters seem to add c pair by pair (x, c), which a random half allows and hidden pairs do not. Decay alone may not be enough: ${words(lateCharacters.length)} runs with decay that learned late, with the rate and so the shrink already falling, took the characters and missed the hidden pairs too. Why decay favours the clock we have not tested.`,
      ],
    },
    {
      title: "Divide, then add",
      paragraphs: [
        "Here is a question in two steps. Divide a by b modulo 97, then add c. Take the triple (68, 52, 1). First 68 / 52 = 61, because 52 × 61 = 3,172 = 32 × 97 + 68. Then 61 + 1 = 62. With a from 0 to 96, b from 1 to 96 and c from 0 to 96 there are 97 × 96 × 97 = 903,264 triples. Shuffle them, hide half, train a network on the other half, and ask it about the hidden half.",
        "An earlier note followed a one-block network trained on division alone and found it computing through Dirichlet characters, waves read on the discrete logarithm. Networks trained on addition compute through ordinary waves, as Nanda et al. found. So what does a network do when one question asks for both?",
        `Before reading on, think about what the hidden half can be learned from. Each pair (a, b) comes with 97 values of c, about half of them in training, so almost every pair is seen dozens of times. So is every pair of a quotient x and a c: it has 96 triples, one for each b, and in the training half of every seed we ran it has between ${restMore.pairCoverage[0]} and ${restMore.pairCoverage[1]} of them. What is hidden is the combination. The network can learn to divide from the training half, and to add, and has to put the two together.`,
      ],
      relatedArticle: "capri-micro-dirichlet-clocks",
      sources: [{ label: "Nanda et al., Progress measures for grokking via mechanistic interpretability (arXiv 2301.05217)", href: "https://arxiv.org/abs/2301.05217" }],
    },
    {
      title: "Two kinds of arrows",
      paragraphs: [
        "Two families of functions will do the work, one for each operation. The first is the additive wave of frequency m, ψₘ(v) = exp(2πi · m · v / 97). Read it as an arrow on the unit circle that turns m/97 of a full turn each time v grows by 1. Shift the input by c and the arrow only turns: ψₘ(v + c) = ψₘ(c) · ψₘ(v). These are the coordinates of addition modulo 97.",
        "The second is the Dirichlet character of frequency k, χₖ(v) = exp(2πi · k · log v / 96), with χₖ(0) = 0. Here log v is the discrete logarithm to the base 5: the n with 5ⁿ ≡ v (mod 97). Read it as an arrow at the notch of v on a circle of 96 notches, turning k times as fast. Multiply the input by u and the arrow only turns: χₖ(uv) = χₖ(u) · χₖ(v). These are the coordinates of multiplication; the earlier note builds them from scratch.",
        "So division is simple in characters: χₖ(a / b) = χₖ(a) · χ̄ₖ(b), the arrow of a turned back by the arrow of b. And addition is simple in waves: ψₘ(x + c) = ψₘ(x) · ψₘ(c). Pause here and try the crossed cases. What does a product do to a wave, and what does a shift do to a character?",
        "A product only renames a wave: ψₘ(uv) = ψₘᵤ(v), the wave of frequency mu, at v. That is why the quotient is awkward for waves. The wave of a / b is the wave of a at the frequency m / b, which depends on b, so it is not a function of a times a function of b. A shift is worse for a character: for c ≠ 0, χₖ(v + c) is not χₖ(v) times anything that depends on c alone, since at v = −c the left side is 0 and χₖ(v) is not. To see how bad it is, write each basis in the other.",
      ],
    },
    {
      title: "Can one wave be simple in both bases?",
      paragraphs: [
        "Every function of a remainder is a sum of the 97 waves ψ₀, …, ψ₉₆ in exactly one way, and every function of a nonzero remainder is a sum of the 96 characters χ₀, …, χ₉₅ in exactly one way. The amount of a basis element in a function is their overlap: the sum of the function times the conjugate of the element, divided by the number of points. So take the simplest function of one basis, a single element, and write it in the other.",
        "Before you open Figure 1, guess. How many characters does the wave ψ₁ need, and in what amounts? Then try other frequencies, and the characters.",
      ],
      twoBases: "spectra",
      closingParagraphs: [
        "All of them, and in equal amounts. The amount of χₖ in ψₘ is (1/96) Σᵥ ψₘ(v) χ̄ₖ(v). Up to the factor 1/96 this sum is a Gauss sum, named after Gauss, who studied the quadratic ones. For every nontrivial character and every nonconstant wave its size is exactly √97. So the 95 nontrivial characters each get √97/96 of the wave, about 0.103, and the trivial character χ₀ gets −1/96. In shares of the power: 97/9,216 ≈ 1.05% for each of the 95, and 1/9,216 ≈ 0.01% for χ₀. Going the other way, a nontrivial character holds each of the 96 nonconstant waves in an amount of size 1/√97, a share of 1/96 each, and the constant wave not at all.",
        "We proved all of this in Lean, from one identity in Mathlib, G(χ, ψ) · G(χ⁻¹, ψ⁻¹) = 97, whose second factor is the complex conjugate of the first. Figure 1 uses these complex functions. The network's numbers are real, and a real function pairs each frequency with its mirror, ψₘ with ψ₉₇₋ₘ and χₖ with χ₉₆₋ₖ, which is how we read the network below.",
        "It is a cousin of the uncertainty principle, by which a sound that is short in time is spread out in frequency: what is simplest in one basis is as spread out as it can be in the other. We proved it only for single basis functions, which is all this note needs. For our question it means that there is no cheap way across. Suppose a network holds the quotient x as one character. To add c in waves it needs the wave of x, and every character to build it. Or it can bring c over to the side of the characters. Then for each candidate q it needs χₖ(q − c), a table of c and q that is a sum of the 96 nonconstant waves in equal amounts, each a function of q times a function of c. Whichever way it goes, one of the two operations has to be done the hard way.",
      ],
      sources: [
        { label: "Lean: norm_gaussSum, chi_eq_sum_addWave, norm_chi_amount, chi_amount_zero, addWave_eq_sum_chi, norm_addWave_amount and addWave_amount_zero, each basis in the other", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/TwoBases/Gauss.lean" },
        { label: "Lean: chi_sub_eq_sum, the shifted character as a sum over the waves of a function of q times a function of c", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/TwoBases/Gauss.lean" },
      ],
    },
    {
      title: "Meet Capri-Milli",
      paragraphs: [
        "The network reads the three numbers as three tokens, a, b and c, at three positions. Each number from 0 to 96 owns a row of a table, 128 numbers that training is free to change, rescaled to a root mean square of 1 before use. The rows of the three tokens start three streams of 128 numbers each.",
        "Four blocks follow, and each makes two writes into every stream. First attention: each position reads itself and the positions before it, so b reads a, and c reads a and b, through 4 heads of 32 numbers. Then a feed-forward layer bends each position on its own through 128 SiLU units. Each write is rescaled to a root mean square of 1 and added to the stream with a factor 1/√8. (Attention also normalizes its queries and keys, turns them by rotary positions and scales them with a learned factor; we will not need these details.) At the position of c, every candidate q gets a score, the dot product of the stream with q's normalized row of the same table. In all there are 405,664 numbers to train.",
        `The training follows one recipe on every seed: AdamW with β = (0.9, 0.98), ε = 10⁻⁸ and no weight decay, ${int(runs.batch)} triples an update drawn from the training half with replacement, a learning rate that warms up to 10⁻² over the first 1% of 2,000 epochs and falls along a cosine over the last 10%, from epoch 1,800, and weights in BF16 with FP32 masters. An epoch is ${int(runs.half)} triples, about 220 updates. Every 250 updates the program scores the same 16,384 triples of each half, and it stops a seed once every report for 100 epochs has had more than 99% of those hidden triples right. The seed fixes the initial weights, the split and the batches, but the GPU adds some of its sums in a varying order, so two runs of one seed are not the same run: in an earlier pair of runs of one seed, on a longer schedule, one answered 99.1% of the hidden sample at update 59,750 and the other 40.5%. Read the seeds as ten samples of how this recipe trains. One choice in it will matter more than it looks: it has no weight decay. We come back to it once we have seen what the network does without.`,
        `${capital(words(held.length))} of the ten seeds stop. Their streaks begin anywhere from epoch ${epoch(streakStart[0])} to epoch ${epoch(streakStart[1])}, and at the stop they answer ${pcts(endHeld, 1)} of the whole hidden half. ${list(late.map((r) => `Seed ${r.seed}`))} ${late.length === 1 ? "began its streak" : "began their streaks"} only after epoch 1,800, once the rate was falling. Seed ${seven.seed} never holds 99% and ends its 2,000 epochs at ${pct(seven.log.end.held.accuracy, 1)}. These numbers are the training program's, which scores in BF16. Everything else this note reads off these ten seeds comes from evaluating their saved FP32 weights in binary64, which answers ${(100 * precisionGap(seven)).toFixed(2)} points more of seed ${seven.seed}'s hidden half and ${points(gaps, 2)} more of the other seeds'. In binary64 the triples with a = 0, whose quotient is 0 and whose answer is c, are answered at ${pcts(zeroHeld, 2)} on the hidden half.`,
      ],
      table: HOLD_TABLE,
    },
    {
      title: "Where does the quotient live?",
      paragraphs: [
        `Start where the quotient first exists, the position of b, which has read a through attention. Its stream is a function of a and b. Average it over the 96 pairs with the same quotient x, and what is left is the part of the stream that depends on x alone. That part is a function of one remainder, so it can be written in waves and in characters. Expect it to be small: the stream also carries a and b apart, and after the last block the part that depends on x alone is ${pcts(span(runs.seeds.map((run) => lastAtB(run).explained)))} of it, depending on the seed.`,
        "Which basis would you bet on? Division is a product, so the characters are the natural guess. But the next step is an addition, and the network has three more blocks to prepare for it.",
      ],
      closingParagraphs: [
        `In ${words(characterAtB.length)} seeds the characters win at the position of b. After the last block the largest character holds ${pcts(bestCharacterAtB)} of the function of x, the largest wave at most ${pct(bestWaveAtB[1])}, where a function spread evenly over the 48 mirrored pairs of either basis would give each about 2%. ${capital(words(legendre.length))} of the ${words(characterAtB.length)} favour χ₄₈, the Legendre symbol, which only says whether x is a square; the others take characters of larger order. Seed 1 is the exception. Its quotient is the character χ₁ after the second block (${pct(seed1.final.positionB[4].character![1])} of the function of x), a character that gives every nonzero remainder its own notch, and after the third block it is the wave ψ₄₃: ${pct(lastAtB(seed1).wave![1])} of the function of x at the end, with its largest character, ${chi(lastAtB(seed1).character![0])}, down to ${pct(lastAtB(seed1).character![1])}.`,
      ],
      table: B_TABLE,
    },
    {
      title: "Two roads to the answer",
      paragraphs: [
        "At the position of c the network has to turn x and c into scores for the 97 candidates. There are two clean ways to do it, one per basis, and both are clocks in the sense of the earlier note: a score that depends on the triple and the candidate only through one number, which is 0 at the answer.",
        "The additive clock scores q by a function F(q − s) of the distance from the answer s = x + c. It is what you get from waves: ψₘ(q) · ψ̄ₘ(x) · ψ̄ₘ(c) = ψₘ(q − s). The Dirichlet clock scores q by a function M of the notch log(q − c) − log x, which is 0 when q − c = x. It is what you get from characters, χₖ(q − c) · χ̄ₖ(x), if the network can make χₖ(q − c). Both have the property that made clocks generalize in the earlier note: the candidates of a triple sit at every distance, or every notch, once each, so a clock that is right on one triple is right on all of them, seen or hidden. The Dirichlet clock has two exceptions: the candidate q = c has no notch, since 0 has no logarithm, and neither has any candidate of a triple with a = 0, whose quotient is 0. We proved this in Lean for both clocks, for the Dirichlet clock on the triples with a ≠ 0 and the candidates q ≠ c.",
        "Which clock is in the scores? Rather than fit either one, ask how the scores depend on x. Average them over the pairs (a, b) with the same quotient, and you get a function G(x, c, q). Write its dependence on x in characters and in waves. Figure 2 gives the shares for each seed. Before you look, guess which seeds will be different.",
      ],
      twoBases: "route",
      closingParagraphs: [
        `Seed 1 takes the road of waves: four waves of x, ${waves(seed1Waves)}, carry ${pct(largestSum(seed1.final.through.waves, 4))} of its scores. Written in characters, the same dependence on x is spread thin, as Figure 1 says a wave must be: no character of x carries more than ${pct(Math.max(...seed1.final.through.characters), 1)}. Its scores are an additive clock, ${pct(seed1.final.clock.share)} of their mean square, and ${pct(seed1.final.clock.shapeShare)} without the answer's own value.`,
        `The change of basis is visible in training, in the snapshots saved every 10,000 updates. At update 20,000, epoch ${epoch(seed1Before.epoch)}, seed 1 answered ${pct(seed1Before.held.accuracy, 1)} of the hidden half, and the largest character of its quotient at the position of b was ${chi(seed1Before.positionB[8].character![0])}, with ${pct(seed1Before.positionB[8].character![1])} of the function of x. By update 30,000, epoch ${epoch(seed1After.epoch)}, it answered ${pct(seed1After.held.accuracy, 1)}, the quotient after its third block was the wave ψ₄₃ (${pct(seed1After.positionB[6].wave![1])} of the function of x), and the four waves carried ${pct(largestSum(seed1After.through.waves, 4))} of the scores. Generalization and the change of basis came within the same 10,000 updates.`,
        `Seed ${seed2.seed} goes part of the way: four waves carry ${pct(largestSum(seed2.final.through.waves, 4))} of its scores and six characters ${pct(largestSum(seed2.final.through.characters, 6))}.`,
      ],
      sources: [
        { label: "Lean: addClock_right_iff_right and dirichletClock_right_iff_right, a clock right on one triple is right on all", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/TwoBases/Clocks.lean" },
      ],
    },
    {
      title: "The road of characters",
      paragraphs: [
        `The other ${byCharacters.length} seeds take the road of characters. The six largest characters of x carry ${pcts(characterShares.characters)} of their scores, all the characters together ${pcts(characterShares.allCharacters)}, and no wave stands out: the four largest waves together carry ${pcts(characterShares.waves)}. The characters are not random. In seeds ${list(harmonicSeeds.map((r) => r.seed))} the six largest are exactly the first six multiples of one character, folded onto 1 to 48: seed 0 has ${chars(largestFrequencies(seed0.final.through.characters, 6))}, the multiples of χ₄₅; seed 3 has ${chars(largestFrequencies(seed3.final.through.characters, 6))}. A function of the single arrow χₖ(x) is a sum of its powers χₖ(x)ʲ = χⱼₖ(x), so these seeds read the quotient mostly as one arrow and score through a function of its angle.`,
        "Before reading on: if these seeds used the Dirichlet clock, what would their scores have to look like? Think of two things the clock cannot see.",
      ],
      table: ROAD_TABLE,
      closingParagraphs: [
        `It depends on c and q only through q − c, and it does not change when x, c and q are all multiplied by one number. Their scores are almost all a function of the quotient: ${pcts(characterShares.quotient)} of the mean square is a function of x, c and q. But only ${pcts(characterShares.quotientShift)} is a function of x and q − c, as either clock would be, and only ${pcts(characterShares.scaled)} is unchanged by a common scaling. Each character χₖ(x) pairs with a table Tₖ(c, q) of the shift and the candidate. For a Dirichlet clock it would be a function of q − c; for the largest character of each of these seeds, only ${pcts(characterShares.shifted)} of it is.`,
        `Call a clock's margin its value at the answer less its largest value anywhere else: a positive margin means the clock alone answers every triple right. The additive clock's margin is ${twos(clockMargins)} on every seed, so each network does lift the answer above every other distance. But that is the answer's own value, which any network that answers well must have. Without it the additive clock explains only ${pcts(characterShares.clockShape)} of the character seeds' scores, ${pcts(span(byCharacters.map((run) => run.final.clock.share)))} with it, and the Dirichlet clock ${pcts(characterShares.dirichletShape)} without it.`,
        `So the road of characters ends in something that is neither clock, and seed 3 shows that the characters came early. At epoch ${epoch(seed3Early.epoch)}, with ${pct(seed3Early.held.accuracy, 1)} of the hidden half right, its six characters already carried ${pct(largestSum(seed3Early.through.characters, 6))} of the scores. The Dirichlet clock then held ${pct(seed3Early.dirichlet.shapeShare)} of them, and it faded to ${pct(seed3.final.dirichlet.shapeShare)} by the stop while the answers kept improving. What took its place is not a clock at all, and finding it needs the scores split into parts.`,
      ],
      footnotes: [
        `Seed 1's Dirichlet clock has a margin of ${two(seed1.final.dirichlet.margin)} and a shape of ${pct(seed1.final.dirichlet.shapeShare)}: notch 0 is the answer of every triple, so M(0) holds the answer's own value, the same spike the additive clock holds, and M is flat elsewhere. A margin alone does not tell which clock a network uses; the shape does.`,
      ],
      sources: [
        { label: "Lean: ratioNotch_mul, scaling x, c and q together keeps every notch of the Dirichlet clock", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/TwoBases/Clocks.lean" },
      ],
    },
    {
      title: "What eats the clock's lead?",
      paragraphs: [
        `Every stopped seed still answers some hidden triples wrong: at the stop, ` + `${pcts(endWrong, 2)} of the hidden half. To see why, split the scores the way the earlier note did. Take each triple's scores less their mean. The additive clock F(q − s) is the average at each distance from the answer; it takes the whole lift of the answer on average. Then come a Dirichlet part, the average of what the clock leaves at each notch of the Dirichlet clock; a bias h(q) of the candidate alone; parts of a, of b, of c, of x and of s, each with the candidate; and a rest. This is bookkeeping, not mechanism: the parts are averages of the network's outputs, not pieces of its wiring.`,
        "A part lifts the answer of a triple by its value at the answer. Before reading on: over the whole table, what is the total lift of the part of a?",
        `Zero. Hold a and b fixed and let c run over its 97 values: the answer x + c runs over all 97 candidates once, and the part averages to 0 over the candidates. The same argument holds for b and for x, and for c with a running, since a / b + c runs over every candidate as a does. We proved these in Lean, and that the bias lifts by 0 too, and so does the part of s, whose mean lift at the answer the clock has already taken. The two halves have the same size, so on every seed the mean lifts of each part on the training half and on the hidden half are opposite: the largest is ${fixed(liftLargest, 3)}, and the two cancel to ${liftImbalance === 0 ? "every digit we export" : scientific(liftImbalance)}. Whatever a part fits on the training half, it costs the hidden half the same amount.`,
        `So on average these parts neither lift nor sink the answer. That says nothing about the rivals, and what decides a single triple is its margin: the answer's score less the strongest rival's, negative when the answer is wrong. On the weakest hidden triple of each seed, the parts of one variable hardly matter and the rest decides. The clock puts the answer ${twos(weakestClock)} ahead of the strongest rival, the Dirichlet part moves it by at most ${two(weakestDirichlet)}, the parts of a, b, c, x and s together by at most ${two(weakestInputs)}, and the rest takes ${twos(weakestRest.map(Math.abs).sort((p, q) => p - q))} away, leaving a margin of ${twos(weakestMargin)}.`,
      ],
      table: MARGIN_TABLE,
      closingParagraphs: [
        `The earlier note had a one-line certificate: a held-out loss below ln 2 / N makes every held-out answer right, because one wrong answer alone costs at least ln 2. Here N = ${int(runs.half)} and the line is ${scientific(runs.certificate)}, while the stopped seeds end with held-out losses of ${fixed(endLoss[0], 3)} to ${fixed(endLoss[1], 3)}. The certificate does not apply, and none of these ten seeds answers every hidden triple; some of the runs with weight decay below will. What we can report is the criterion each stopped seed met: 100 epochs in a row with more than 99% of the hidden sample right.`,
      ],
      sources: [
        { label: "Lean: sum_lift_input, sum_lift_answer and lift_balance, the parts that lift the answers by 0 over the table", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/TwoBases/Ledger.lean" },
        { label: "Lean: forall_correct_of_mean_lt, a held-out loss below ln 2 / N makes every held-out answer right", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Certificate.lean" },
      ],
    },
    {
      title: "Is the rest a third basis?",
      paragraphs: [
        `On the character seeds the rest is ${pcts(characterShares.rest)} of the scores, and on the weakest triples it decides. Neither waves nor characters caught it. Perhaps it is simple in a third basis: in coordinates other than x, c and q, or in functions the network made for itself.`,
        `First, what simple would look like. The scores are almost all a function of x, c and q, so we average the rest over the 96 triples that share a pair (x, c) and get a table R(x, c, q) of 97³ = ${int(cells)} numbers. Pick a basis for each coordinate and the table becomes a sum of ${int(cells)} terms, each a product of three basis functions. An additive clock F(q − x − c), written in the coordinates x, c and q − x − c and in waves, needs at most 96 of them, because it is constant in the first two. A table that is simple in some basis keeps most of its power in a few terms.`,
        `We tried 135 writings: waves, characters or plain values in each coordinate, in five coordinate systems, (x, c, q), (x, c, q − c), (x, c, q − x − c), (x, c, (q − c) / x) and (x / c, c, q / c). Each system makes one clock or symmetry a single coordinate: the additive clock, the Dirichlet clock, the common scaling. Whatever the writing, the largest 1,000 terms of a seed's rest hold at most ${pcts(restFacts.top1000, 1)} of its power, depending on the seed, and the largest 10,000 at most ${pcts(restFacts.top10000)}. Gaussian noise of the same size would keep ${pct(restFacts.noise1000, 1)} and ${pct(restFacts.noise10000)}. The search can find a simple rest when there is one: seed 1's rest, ${pct(seedOf(1).rest.restShare, 1)} of its scores, keeps ${pct(seedOf(1).rest.restWritings.top1000.share)} of its power in 1,000 terms, written in ${seedOf(1).rest.restWritings.top1000.coordinates.replace(/−/g, " − ")}.`,
        `Perhaps the basis is one the network made. For one coordinate the best basis of each size can be computed: it is the leading eigenvectors of the table's Gram matrix along that coordinate, the first step of a higher-order singular value decomposition. The best 32 functions of c hold ${pcts(restFacts.learnedC)} of the rest, of x ${pcts(restFacts.learnedX)}, of q ${pcts(restFacts.learnedQ)}. For noise, the best 32 of 97 would hold about ${pct(restMore.noiseLearned32)}.`,
        "So the rest has more structure than noise, and no basis we can find makes it small. Does the network need it? The plain test is to take the rest away from the scores and ask the hidden half again. Before reading on: if the rest were only leftovers of training, unrelated to the other parts, what should the test show?",
        `It should help. The clock alone answers every triple right, and taking the leftovers away brings the scores closer to it. In seeds ${seedList(restHelpsHeld)} it does help, by ${points(restMore.gain, 2)}, and seed ${seven.seed}, which never held 99%, climbs from ${pct(seven.rest.needs.accuracy[0], 1)} to ${pct(seven.rest.needs.accuracy[1], 1)} of the hidden half. But seeds ${seedList(restCosts)} lose ${points(restMore.cost, 2)}. The test is not clean, because the parts lean on one another. Taking away the parts of a, b, c, x and s instead costs every character seed ${points(restFacts.inputsCost)}, and taking away the Dirichlet part helps every one, by ${points(restFacts.dirichletGain, 2)}. What the ledger splits apart, the network did not build apart. So instead of asking what the rest does, we ask where it is made.`,
        `Which layer writes it? The model has no final normalization: the scores are the stream at the position of c read against the table's rows, and that stream is the table row of c plus eight writes, an attention and a feed-forward layer in each of four blocks. So the scores split exactly into nine pieces, and so does the rest. We measure a piece by its projection on the whole, taken on the function of x, c and q: its dot product with the whole over the whole's own. The nine shares add up to 100%, though one of them can fall below 0 or rise above 100%. In the character seeds the last feed-forward layer makes ${pcts(restFacts.lastScores)} of the scores and ${pcts(restFacts.lastRest)} of the rest, and ${pcts(restFacts.lastOwn)} of the power of its own output is rest. Seed 1's last feed-forward layer makes ${pct(seed1Last.scores)} of its scores, and only ${pct(seed1Last.own, 1)} of the power of its output is rest.`,
        `That layer is 128 SiLU units. Each reads one direction of the stream and writes one direction back. If the layer added the way seed 1 does, each unit's input would be a function of x plus a function of c, and each of those one wave. Figure 3 places each unit by how much of its input, averaged over c, lies in a single wave or character of x, and the same for c.`,
      ],
      twoBases: "units",
      closingParagraphs: [
        `In seed 1 the units crowd the top right corner: ${pct(seedOf(1).rest.units.additive)} of their inputs' variance is a function of x plus a function of c, and the median unit holds ${pct(seed1Units.xWave)} of its x part and ${pct(seed1Units.cWave)} of its c part in one wave. That is the addition by waves Nanda et al. found in networks trained on a + b.`,
        `In the character seeds the units leave that corner. Only ${pcts(restFacts.additive)} of their inputs' variance is a function of x plus a function of c. The x part is a character: the median unit holds ${pcts(characterUnits.xCharacter)} of it in one. The c part is neither: the median unit holds ${pcts(unitC.wave, 1)} of it in its best wave and ${pcts(unitC.character, 1)} in its best character, close to what a random function of c holds in its best wave, ${pct(randomBestWaveMedian, 1)} at the median and ${pct(randomBestWave, 1)} on average. And no unit stands out: the 16 that carry the most rest, an eighth of the layer, carry ${pcts(restFacts.top16)} of it.`,
        `So no third basis turned up. What we see is division in characters, then a function of the pair (x, c) that no basis we tried simplifies, spread over the whole last layer. How could such a function answer triples it never saw? Recall the count from the start: every pair (x, c) has between ${restMore.pairCoverage[0]} and ${restMore.pairCoverage[1]} of its 96 triples in training. A function of the pair can be learned from those and be right on the hidden ones too. That is our working hypothesis, H1, and it can be put to a test: hide every triple of some pairs (x, c), and the character seeds should fail on those pairs, while a seed that adds in waves should not.`,
      ],
      footnotes: [
        `Seed ${seven.seed}'s gain needs the part of the rest that varies with a and b beyond their quotient. Taking away only the rest's average over the pairs of each quotient, R(x, c, q), lowers it to ${pct(seven.rest.needs.accuracy[2], 1)} instead. Its scores are also the least a function of the quotient: ${pct(seven.final.profiles.quotient)} of their mean square, against ${pcts(span(byCharacters.filter((run) => run !== seven).map((run) => run.final.profiles.quotient)))} for the other character seeds.`,
        `Seed 1 moves by at most ${(100 * seed1Moves).toFixed(2)} points under any of the three tests. Its rest is ${pct(seedOf(1).rest.restShare, 1)} of its scores.`,
      ],
      sources: [
        { label: "Nanda et al., Progress measures for grokking via mechanistic interpretability (arXiv 2301.05217)", href: "https://arxiv.org/abs/2301.05217" },
        { label: "Source: the bases command of the experiment, which writes and splits the rest", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/capri_milli_mixed/src/bases.rs" },
      ],
    },
    {
      title: "What if a pair is never seen?",
      paragraphs: [
        `Here is that test. Take ${int(pairsFacts.hide)} of the 9,409 pairs (x, c) at random and move every one of their triples to the hidden half, ${int(pairsFacts.hide)} × 96 = ${int(pairsFacts.hiddenTriples)} triples; to keep the halves the same size, as many ordinary hidden triples move into training. Now no triple in training has the quotient and the shift of a hidden pair together. But x and c on their own are seen as often as before: on average each quotient x still meets about ${Math.round(perX)} of the 97 values of c in training, and each c about as many quotients.`,
        "Before reading on, decide what each road predicts on these triples.",
        "An additive clock F(q − x − c) needs x and c only to add them, and the network knows both well, so a run on the road of waves should answer the hidden pairs like any other triple. A run that learns a function of each pair has nothing to learn these pairs from. It should answer them no better than chance, 1 time in 97, about 1.03%.",
        `We trained the note's recipe on such a split, ten seeds for their whole 2,000 epochs, each seed hiding its own ${int(pairsFacts.hide)} pairs. This split seems harder to learn than a random half. As before, the accuracies are the training program's, in BF16; the shares of the scores, and below the counts of wrong triples, come from binary64. ${capital(words(recipeStuck.length))} seeds never learn: they fit only ${pcts(span(recipeStuck.map((run) => run.log.end.seen.accuracy)))} of their training half and answer the other hidden triples near chance, under 2%. ${capital(words(recipeLearned.length))} answer more than half of the other hidden triples, ${pcts(span(recipeLearned.map((run) => run.log.end.held.accuracy)), 1)}, ${recipePartial.length === 1 ? `and seed ${recipePartial[0].seed} answers ${pct(recipePartial[0].log.end.held.accuracy)}` : `and ${words(recipePartial.length)} more answer less than half`}; none reaches 99%, which ${words(held.length)} seeds of ten held on a random half. All of these ${words(recipeLearned.length + recipePartial.length)} take the road of characters. On the hidden pairs they answer ${pcts(span(recipeOnCharacters.map((run) => run.log.end.pairs.accuracy)), 1)}, and no report of any of the ten seeds got more than ${pct(Math.max(...recipeRuns.map((run) => run.log.bestPairs)), 1)} of them right. That is near chance, and whether it is a guess depends on what is guessed. A uniform guess for each of the ${int(pairsFacts.hiddenTriples)} triples apart would land within ${(100 * band).toFixed(2)} points of 1.03% nineteen times in twenty; seed${belowGuess.length === 1 ? "" : "s"} ${seedList(belowGuess)} fall${belowGuess.length === 1 ? "s" : ""} below that band and seed${aboveGuess.length === 1 ? "" : "s"} ${seedList(aboveGuess)} above it. But a function of the pair answers the 96 triples of a pair together, and one guess for each of the ${int(pairsFacts.hide)} pairs would land within ${(100 * pairBand).toFixed(2)} points; ${insidePairBand.length === recipeOnCharacters.length ? `all ${words(recipeOnCharacters.length)} runs fall inside` : `${words(insidePairBand.length)} of the ${words(recipeOnCharacters.length)} runs fall inside`}. Their loss on those triples is ${span([...recipeLearned, ...recipePartial].map((run) => run.log.end.pairs.loss)).map((x) => x.toFixed(1)).join(" to ")}, where guessing uniformly would cost ln 97 ≈ 4.57. They are not unsure about the hidden pairs. They are sure, and wrong.`,
        "That is what H1 predicts, but on its own it shows little. A run on the road of waves might fail on these triples too, for some reason we have not thought of, and without one we cannot tell. On a random half one seed in ten took that road; with pairs hidden, none did.",
      ],
      sources: [{ label: "Source: Divide::hiding, the split that hides whole pairs (x, c)", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/capri_milli_mixed/src/data.rs" }],
    },
    {
      title: "What does weight decay change?",
      paragraphs: [
        `There is a knob that favours small weights. Weight decay multiplies each weight by 1 − rate × decay at every update, so a weight stays large only while the gradient keeps paying for it. Nanda et al. trained networks on a + b with it and found them ending on a few waves. Here it shrinks the table and the matrices; the attention's learned scale factors and rotary offsets are left alone. We trained more seeds, each hiding the same pairs as before, at ${words(pairsSettings.length - 1)} more settings of the peak rate and the decay. Figure 4 draws every run as a path through its training: across, how much of the other hidden triples it answers; up, how much of the hidden pairs. Before you choose a setting, guess where the two roads end.`,
      ],
      twoBases: "pairs",
      closingParagraphs: [
        `In the two right-hand corners, one above the other. With decay 0.01 at the rate 10⁻², and 0.1 at 3 · 10⁻³, ${decayedWaves.length} of ${decayed.length} runs end with an additive clock, ${pcts(pairsFacts.waves.clock)} of their scores counted with the answer's own value, as seed 1's ${pct(seed1.final.clock.share)} was, and every run of the sweep that ends with a clock answers at least ${pct(pairsFacts.waves.pairs[0], 1)} of the ${int(pairsFacts.hiddenTriples)} triples of its hidden pairs. Counted in binary64 over the whole hidden half, ${int(runs.half)} triples with the hidden pairs among them, ${words(flawless.length)} of the ${words(pairsWaves.length)} answer every one, and the worst gets ${int(pairsFacts.waves.wrong)} wrong at the end. Most of the ${words(pairsWaves.length)} spread their waves wider than seed 1's: the four largest carry ${pcts(pairsFacts.waves.waves4)} of the scores, the twelve largest ${pcts(pairsFacts.waves.waves12)}, so Figure 2's rule of four waves would call some of them both. The clock tells the roads apart more sharply. In the runs that end on characters it holds ${pcts(span([...pairsCharacters, ...pairsPartial].map((run) => endRoad(run).clock)))} of the scores, by the same count.`,
        `More decay is not better. The shrink per update is rate × decay: at the peak, 10⁻⁴ with decay 0.01 at the rate 10⁻², and 3 · 10⁻⁴ with 0.1 at 3 · 10⁻³. At 10⁻² with decay 0.1, a shrink of 10⁻³, no run ended above ${Math.ceil(100 * Math.max(...runsOf("0.01/0.1").map((run) => run.log.end.held.accuracy)))}% of the other hidden triples${oneDecay.length === 1 ? `, and the one run with decay 1 ended at ${pct(oneDecay[0].log.end.held.accuracy, 1)}` : ""}. Between no shrink and 10⁻³ per update lies a range where the clock wins, and we have sampled two points in it. The two differ in the rate as well as the decay, so whether only their product matters we have not tested.`,
        `Every run that ends on characters is near chance on the hidden pairs, with decay or without: no report of any of them has more than ${pct(Math.max(...[...pairsCharacters, ...pairsPartial].map((run) => run.log.bestPairs)), 1)} right. The plainest cases are ${lateCharacters.length === 1 ? "one run" : `${words(lateCharacters.length)} runs`} at 3 · 10⁻³ and decay 0.1, seed${lateCharacters.length === 1 ? "" : "s"} ${lateList((run) => String(run.seed))}. They learned late, at updates ${lateList((run) => int(run.log.first.held90 ?? 0))}, in the last tenth of the schedule, and ended with ${lateList((run) => pct(run.log.end.held.accuracy, 1))} of the other hidden triples right and ${lateList((run) => pct(run.log.end.pairs.accuracy, 1))} of the hidden pairs; six characters carry ${lateList((run) => pct(endRoad(run).characters6))} of their scores, the clock ${lateList((run) => pct(endRoad(run).clock))}. So these runs had decay and still missed the hidden pairs: the road, not the decay alone, decides them. The evidence is limited. They reached 90% of the other hidden triples while the rate, and with it the shrinking, was falling, at ${lateList((run) => pct(rateFraction(run.log.first.held90 ?? 0)))} of its peak. At the full shrink they had reached at most ${lateList((run) => pct(bestAtPeak(run)[1]))} of the other hidden triples, with ${lateList((run) => pct(bestAtPeak(run)[2], 1))} of the hidden pairs.`,
        `Some runs travel both roads, one after the other. ${capital(words(pairsPhase.length))} of the runs that end with a clock first went along the bottom of Figure 4. Take seed ${switcher.seed} at 10⁻² and decay 0.01. At update ${int(switcher.log.first.held90 ?? 0)} it answered 90% of the other hidden triples, and at update 100,000 ${pct(switchBefore.held ?? 0, 1)}, with ${pct(switchBefore.pairs ?? 0, 1)} of the hidden pairs. Its scores were on the road of characters then: six characters carried ${pct(switchBefore.characters6)} of them, the clock ${pct(switchBefore.clock)}. At update 150,000 the clock held ${pct(switchDuring.clock)} and the hidden pairs were at ${pct(switchDuring.pairs ?? 0, 1)}; at update 200,000 the clock held ${pct(switchAfter.clock)} and the pairs ${pct(switchAfter.pairs ?? 0, 1)}. The pairs went from 10% to 99% between updates ${int(switcher.log.first.pairs10 ?? 0)} and ${int(switcher.log.first.pairs99 ?? 0)}. We saved the weights only every 50,000 updates, so we can say that the clock and the hidden pairs came within the same stretch of training, not which came first.`,
        `Now look at that run the way a random split would. By its held-out accuracy it was nearly done at update 100,000: what came after added only ${(100 * (switcher.log.end.held.accuracy - (switchBefore.held ?? 0))).toFixed(1)} points on the other hidden triples. Of the accuracies, only the hidden pairs show plainly that the network crossed from one road to the other.`,
      ],
      footnotes: [
        `Here a run ends on the road of waves when the additive clock, counted with the answer's own value, makes up more than half of its scores, on the road of characters when its six largest characters of x carry more than a quarter of its scores, and on neither otherwise. Seeds per setting: ${seedCounts.join("; ")}. We dropped a setting from the sweep once its runs kept failing to learn; of the lower rate without decay, ${lowRateLearned.length === 1 ? `one seed learned, seed ${lowRateLearned[0].seed}, on the road of characters and near chance on the hidden pairs` : `${words(lowRateLearned.length)} seeds learned`}.`,
      ],
      sources: [
        { label: "Nanda et al., Progress measures for grokking via mechanistic interpretability (arXiv 2301.05217)", href: "https://arxiv.org/abs/2301.05217" },
        { label: "Source: pairs-figures, which reads the runs for Figure 4", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/capri_milli_mixed/src/figures.rs" },
      ],
    },
    {
      title: "What is still open?",
      paragraphs: ["The arguments of this note are proved in Lean; the numbers it reads off the runs are measurements; one statement is a working hypothesis. The table sorts them."],
      table: STATUS_TABLE,
      closingParagraphs: [
        `Division alone drew the earlier network to the characters. Here the question ends with an addition, and without weight decay the characters still win: the quotient leans to a character in ${words(characterAtB.length)} seeds of ten, and every run without decay that learned with pairs hidden ended on characters. On a random half, the seeds on that road seem to add without a basis, through a function of each pair (x, c) spread over their last layer; with pairs hidden, the runs on it miss a pair hidden whole about as often as a guess would. We have not looked inside the last layer of those runs.`,
        `To add in waves after dividing in characters, a network has to pay for a change of basis, and Gauss sums spread each character over every wave. Without decay a network can avoid paying, and most do. A little weight decay changes that: ${decayedWaves.length} runs of ${decayed.length} pay, and end on a clock that answers pairs it never saw. Why decay tips the balance we have not measured. H2, that the clock needs fewer weights, is the answer Varma et al. give for grokking in general, where weight decay favours the circuit that makes larger scores for the same size of weights; we have not checked it here. And the runs without decay leave a puzzle of their own. Hiding just over 5% of the pairs, and moving as many ordinary triples into training, left ${words(stalled.length)} of the recipe's ten seeds fitting only a quarter of their training half, where on a random half none of ten stalled. Runs of one seed differ a lot, and ${words(stalled.length)} of ten against none of ten is modest evidence (p ≈ ${fixed(fisherNoneOther(stalled.length, 10), 2)} by Fisher's exact test). If it holds, why should missing pairs make the road of characters harder to start?`,
      ],
      sources: [
        { label: "Lean: Transformer.TwoBases, the note's arguments module by module", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/TwoBases.lean" },
        { label: "Varma et al., Explaining grokking through circuit efficiency (arXiv 2309.02390)", href: "https://arxiv.org/abs/2309.02390" },
      ],
    },
    {
      title: "Appendix: one seed in PyTorch",
      paragraphs: [
        "Does the main result depend on our Rust trainer? To check, we wrote the model, the recipe and the readings again in PyTorch, in one file, and trained the hardest setting: 500 pairs (x, c) hidden, decay 0.01 at the rate 10⁻². The file draws its own split, so its hidden pairs are not those of the Rust runs. It trains in BF16 with FP32 masters, each update one CUDA graph of 0.98 ms of GPU time on an RTX 5070 Ti, and a whole run of 2,000 epochs with its readings takes about nine minutes.",
        "We trained seed 0 three times, and every run ended above 99% of its hidden pairs. The run we kept answers every one of the 903,264 triples, and the additive clock holds 90% of its scores, counted with the answer's own value. It also took the two roads one after the other: six characters of x carried up to 80% of its scores at update 20,000, and the hidden pairs went from 10% to 99% between updates 130,000 and 151,000. Its readings say where the basis changes, on this one seed: at the position of b the quotient stays a character after every write, unlike seed 1 of the random half, and the waves of s = x + c appear at the position of c only after the last feed-forward layer. Read on the last weights of a Rust run, the file's readings agree with the Rust analysis to 2 · 10⁻⁴. On this one seed, then, the result does not depend on the trainer. The file follows in full; with uv, run it as uv run two_bases.py.",
      ],
      listing: { label: "experiments/capri_milli_mixed/python/two_bases.py", text: pytorch },
      sources: [{ label: "Source: two_bases.py and its tests", href: "https://github.com/fxeqxmulfx/transformer/tree/main/experiments/capri_milli_mixed/python" }],
    },
    {
      title: "Appendix: its dependencies",
      paragraphs: ["The project file uv reads: Python 3.14, PyTorch 2.13, whose Linux wheel is built for CUDA 13.0, and matplotlib for the figures; pytest and the notebook tools come in groups of their own."],
      listing: { label: "experiments/capri_milli_mixed/python/pyproject.toml", text: project },
    },
  ],
};
