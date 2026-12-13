import type { Article } from "./articles.ts";
import { aboveSpan, answer61, answerSpan, concSpan, crossed, early, end, heldLift, main, mains, marginSpan, rowZero, mostWrong, late23, partSpan, seed23, seedOf, start, stop, takeSpan, traced, trainMarginSpan, weakest } from "./dirichlet-facts.ts";
import { runs } from "./dirichlet-runs.ts";
import { lapses } from "./figures/dirichlet-loss.ts";
import { numbers } from "./i18n.ts";

const { fixed, int, plus, scientific } = numbers("en");
const two = (x: number) => fixed(x);
const at = (n: number) => int(n);
const range = (values: readonly number[]) => `${two(Math.min(...values))} to ${two(Math.max(...values))}`;
const LIFTS = `On training cells they help. Measure each part's lift of the answer: the part's value at the answer, which says how far it raises the answer above an average candidate, since every part averages to 0 over the candidates of a cell. For seed 11, averaged over its training cells, the a, b and rest parts lift the answer by ${traced.lift.train.map((x) => plus(x)).join(", ")}. Averaged over its hidden cells, by ${traced.lift.held.map((x) => plus(x)).join(", ")}. The same numbers with the opposite sign. Is that a coincidence?`;
const BILL = `Very little. The clock's lead on these cells ranges from ${range(partSpan(0))}, and the a, b and rest parts take almost all of it: the margin left over ranges from ${two(marginSpan[0])} on seed ${seedOf((m) => Math.min(...m))} to ${two(marginSpan[1])} on seed ${seedOf((m) => Math.max(...m))}. The biggest bites come from the rest, which takes ${range(takeSpan(4))}, and the a part, ${range(takeSpan(2))}; the b part takes ${range(takeSpan(3))}, and the bias moves the margin by ${range(partSpan(1))}. Compare the training half, whose smallest margin ranges from ${range(trainMarginSpan)} over the seeds. The same parts that carry the training answers that far cost the weakest hidden answers nearly everything.`;
const SEED_23 = `Seed 23 stopped at epoch ${at(seed23.stop)} with the smallest hidden margin of the ten, ${two(seed23.weakest.margin)} (Figure 7). In its next 1,000 epochs a hidden answer went wrong again, in ${late23.epochs} epochs between ${at(late23.first!)} and ${at(late23.last!)}, never more than one cell at a time, while every training answer stayed right. Its held-out loss ended at ${scientific(end(seed23))}, ${(end(seed23) / runs.certificate).toFixed(1)} times the threshold, so the certificate never promised anything. Seed 31, continued the same way, made no mistake.`;
const CROSSED = `Three seeds crossed the line and stayed below it to the end of their runs: ${crossed
  .map((run) => `seed ${run.seed} from epoch ${at(run.curve.belowFrom!)}${run.continued > run.stop ? ", in its continuation" : ""} (first under it at ${at(run.curve.firstBelow!)})`)
  .reduce((text, item, i, all) => (i === 0 ? item : `${text}${i === all.length - 1 ? " and " : ", "}${item}`), "")}. At every one of those epochs every hidden answer of those seeds was right, and the certificate says so without looking at a single cell. The other seven ended above the line, between ${scientific(aboveSpan[0])} and ${scientific(aboveSpan[1])}.`;
const H1 = `So here is the first working hypothesis of this note. H1: with this recipe, one block of width 128 trained by Adam at learning rate 0.001 with β = (0.9, 0.98) and ε = 10⁻⁸, the held-out loss eventually falls below ln 2 / 4,656 and stays below it for good, so from then on every hidden answer is right. It cannot go all the way to 0: each normalized vector has length at most √128, so no score exceeds (2 + 1/√2) · 128 ≈ 346 in size, and the loss of every cell stays above about 10⁻²⁹⁹. The line is what matters. Three of the ten seeds got below the line and stayed there to the end of their runs, and after its first epoch with every answer right, no seed ever had more than ${mostWrong} cells wrong at once. Seed 23 shows what H1 would add to our stopping rule: 1,000 right epochs alone promise nothing. We have not proved H1, and Figure 7 shows why it is not obvious: training keeps shaping the parts that cost the hidden cells, and it never sees what they cost.`;
const HOLD_TABLE = {
  caption: "How each seed held its answers: the first epoch with every answer right; the epochs with a wrong answer after it, the most cells wrong at once and the last such epoch; the stop, 1,000 epochs later; the last epoch run, past the stop for seeds 23 and 31; the held-out loss there; and the epoch from which it stayed below ln 2 / 4,656.",
  headings: ["Seed", "First all right", "Wrong epochs after it", "Most wrong at once", "Last wrong before stop", "Stop", "End of run", "Held-out loss at end", "Below ln 2 / 4,656 from"],
  rows: runs.seeds.map((run) => {
    const { before, after } = lapses(run);
    return [
      String(run.seed),
      at(run.firstFull),
      after.epochs ? `${before.epochs} + ${after.epochs} after the stop` : String(before.epochs),
      String(Math.max(before.most, after.most)),
      at(run.lastMiss),
      at(run.stop),
      at(run.continued),
      scientific(end(run)),
      run.curve.belowFrom === null ? "—" : at(run.curve.belowFrom),
    ];
  }),
};
const MARGIN_TABLE = {
  caption: "The weakest hidden cell of each seed at its stop, a ≠ 0: its answer and strongest rival, the five parts of its margin, the margin, and the smallest margin over the training cells for comparison.",
  headings: ["Seed", "Cell", "Answer / rival", "Clock", "Bias", "a part", "b part", "Rest", "Margin", "Smallest training margin"],
  rows: runs.seeds.map((run) => [
    String(run.seed),
    `(${run.weakest.a}, ${run.weakest.b})`,
    `${run.weakest.label} / ${run.weakest.rival}`,
    ...run.weakest.parts.map(two),
    two(run.weakest.margin),
    two(run.minMargin.train),
  ]),
};

const TRAINED_CLOCK = `The button “Seed 11, trained” shows the clock that a trained network actually computes. To get it, take the network's scores on the cells with a ≠ 0, subtract each cell's mean score, and average over all cells in which the candidate sits the same number of notches d from the answer. What is left is a function of d alone. Its weights are far from equal, but its main frequencies are the same nine, its phases are within 0.01 radians of 0, and its margin is ${traced.clock.margin.toFixed(1)}.`;
const TRACED_STORY = `At epoch 0 the units are noise: the median unit puts ${Math.round(100 * start.conc[0])}% of its power on its dominant frequency, and the median alignment is ${two(start.alignMedian)}. By epoch 250 the frequencies have formed: ${Math.round(100 * early.sameK)}% of the strength sits in units whose u, v and w share one frequency, and the median alignment is ${two(early.alignMedian)}. After that the picture sharpens slowly. At the stop, epoch ${traced.stop.toLocaleString("en")}, the median concentration is ${range(stop.conc)}, and the frequencies carrying at least 5% of the strength each are ${main(stop.frequencies).sort((p, q) => p - q).join(", ")}: the same nine that Figure 4's preset “Seed 11” switched on.`;
const TABLE_INTRO = `The ten seeds tell the same story. Each settles on its own set of ${Math.min(...mains)} to ${Math.max(...mains)} main frequencies, those carrying at least 5% of the strength, and the sets differ from seed to seed, so no particular frequency is required. The median concentration ranges from ${range(runs.seeds.flatMap((run) => run.units.conc))}, so most units are a dominant wave plus a sizable remainder, and the median alignment from ${range(runs.seeds.map((run) => run.units.alignMedian))}.`;
const UNIT_TABLE = {
  caption: "The units of each seed at its stop: median concentration of u, v and w; share of strength in units whose u, v and w share a frequency; median alignment, with the strength-weighted mean in parentheses; and the main frequencies, those carrying at least 5% of the strength, largest first.",
  headings: ["Seed", "Stop epoch", "Concentration u / v / w", "Same frequency", "Alignment", "Main frequencies"],
  rows: runs.seeds.map((run) => [
    String(run.seed),
    run.stop.toLocaleString("en"),
    run.units.conc.map(two).join(" / "),
    two(run.units.sameK),
    `${two(run.units.alignMedian)} (${two(run.units.alignWeighted)})`,
    main(run.units.frequencies).join(", "),
  ]),
};

const whole = (x: number) => fixed(x, 0);
const wholes = (s: readonly number[]) => `${whole(s[0])} to ${whole(s[1])}`;
const mid = (s: readonly number[]) => (s[0] + s[1]) / 2;
const tens = (x: number) => int(10 * Math.round(x / 10));
const pct = (x: number) => `${Math.round(100 * x)}%`;
const ROW_ZERO = [
  "A remark on row 0. The remainder 0 has no logarithm, so the cells (0, b), whose answer is always 0, and the candidate q = 0 on every cell lie outside the clock. How does the network get them right? Before reading on, notice what is special about row 0: 0 / b = 0, so the answer is the numerator itself.",
  `The network has a path that votes for exactly that. The input x₀ = r_a + J r_b reaches the scores directly, and candidate q reads it through the same normalized embedding, so the term ⟨r_a, r_q⟩ puts q = a ahead of every other candidate. Call it the identity vote. At initialization, when the embeddings point in random directions of a 128-dimensional space, it is about ${whole(mid(rowZero.voteStart))}. On row 0 it is right. On every other row it is wrong, except in column b = 1.`,
  `Training answers it in two ways. The block learns to write against q = a, by about ${whole(mid(rowZero.against))} on every seed. And the 96 nonzero embeddings gather around a common axis, which carries ${pct(rowZero.axis[0])} to ${pct(rowZero.axis[1])} of their power at the stop, against about ${pct(mid(rowZero.axisStart))} at initialization; any two of them now overlap by about ${tens(mid(rowZero.overlap))}, so q = a leads the average nonzero candidate by only ${wholes(rowZero.vote)}. What is left of the vote belongs to the a part of the next section.`,
  `The embedding of 0 is left out of that axis: its cosine with it stays at most ${two(rowZero.zeroCos)}, the level of a random direction, and nothing pushes it out of the circle either, where it keeps ${pct(rowZero.share[0])} to ${pct(rowZero.share[1])} of its power, against ${pct(rowZero.random[0])} to ${pct(rowZero.random[1])} for a random direction. So on row 0 the identity vote survives almost whole. It gives candidate 0 a mean lead of ${wholes(rowZero.lead)}; the block takes back ${wholes(rowZero.takeBack)} and the term ⟨J r_b, r_q⟩ moves it by ${plus(rowZero.leadB[0], 0)} to ${plus(rowZero.leadB[1], 0)}, which leaves a smallest margin of ${wholes(rowZero.margin)} on row 0 at the stop, while the weakest hidden cells of the other rows keep ${two(marginSpan[0])} to ${two(marginSpan[1])}. Row 0 was right already at initialization, with a smallest margin of ${wholes(rowZero.marginStart)}. On the other rows, candidate 0 lacks the overlap of about ${tens(mid(rowZero.overlap))} that every nonzero candidate shares, so it stays ${wholes(rowZero.below)} below the answer and is never the strongest rival.`,
];

const PROVED = "Proved in Lean";
const CHECKED = "Proved in Lean, checked on the runs";
const MEASURED = "Measured on the ten seeds";
const SUPPOSED = "Working hypothesis";
const STATUS_TABLE = {
  caption: "What this note proves, what it measures and what it supposes.",
  headings: ["Statement", "Status"],
  rows: [
    ["5 is the smallest primitive root modulo 97, and its logarithm turns multiplication modulo 97 into addition modulo 96", PROVED],
    ["The waves on 96 points and the 96 characters are orthogonal, and χ₄₈ is the Legendre symbol", PROVED],
    ["The clock's margin is 1 − cos(2π/96) for k = 1, 0 for k = 12 and 48 for all 48 frequencies", PROVED],
    ["For |h| ≤ 1, SiLU(h) is within |h|⁶ / 100 of h/2 + h²/4 − h⁴/48, and a product of three waves of frequency k contains one wave of the clock, shifted by φu − φv − φw", PROVED],
    ["Anything that scores the candidates through a/(bq) alone is a clock", CHECKED],
    ["A clock that is right on one cell is right on all of them", CHECKED],
    ["The a, b and rest parts lift the answers by exactly 0 over the whole table", CHECKED],
    ["A held-out loss below ln 2 / 4,656 makes every hidden answer right", CHECKED],
    ["No score exceeds (2 + 1/√2) · 128 ≈ 346 in size, so the loss of every cell stays above 10⁻²⁹⁹", PROVED],
    ["Written with exp(2πi · q / 97), the table of division is flat, and the nuclear-norm method never fills it in from a part", PROVED],
    ["Written through any character, the table is filled in from the training half of seed 11", PROVED],
    ["Every seed answers every cell for 1,000 epochs in a row, and its units concentrate on a few frequencies with aligned phases", MEASURED],
    ["Row 0 is answered by the identity vote, and candidate 0 is never the strongest rival on the other rows", MEASURED],
    [`At the stop every hidden answer is right, on each seed's weakest cell by a margin of ${two(marginSpan[0])} to ${two(marginSpan[1])}`, MEASURED],
    [`Of the ten seeds, ${crossed.length} end their runs below ln 2 / 4,656, and seed 23 goes wrong again after its stop`, MEASURED],
    ["H1: the held-out loss eventually stays below ln 2 / 4,656", SUPPOSED],
    ["H2: the units approach the Dirichlet basis", SUPPOSED],
  ],
};

export const dirichletClocks: Article = {
  id: "capri-micro-dirichlet-clocks",
  title: "Capri-Micro divides with Dirichlet clocks (WIP)",
  lead: "Train a one-block network on half of the table a / b mod 97 and it fills in the other half. How can it answer 68 / 52 when it never saw that pair? The answer runs through waves that Dirichlet built in 1837 to study prime numbers.",
  topic: "experiments",
  createdAt: "2026-12-13T19:39:52Z",
  updatedAt: "2026-12-13T23:17:23Z",
  minutes: 45,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Micro, one block of width 128, is trained with plain Adam on a random half of the 9,312 cells of a / b mod 97. On each of the 10 seeds we ran, it reaches a stretch of 1,000 epochs in which it answers every cell of the other half. Inside, its hidden units respond to Dirichlet characters, waves over the discrete logarithm, and their votes add up to a clock that strikes at the answer. Every unseen answer is a quotient the model has already seen, on other pairs.",
        "Two working hypotheses are supported by these runs but not proved. H1: the held-out loss eventually falls below ln 2 / 4,656 ≈ 1.5 × 10⁻⁴ and stays there; below that line, a one-line bound, proved in Lean, shows that every held-out answer is right, and three of the ten seeds got there. H2: as training goes on, the hidden units approach exactly this basis: each comes to read one character, the same for a, b and q, with its phases lined up.",
      ],
    },
    {
      title: "Half of a table, hidden",
      paragraphs: [
        "Here is a table of 9,312 cells. Row a runs from 0 to 96, column b from 1 to 96, and the cell holds the quotient a / b mod 97: the number q from 0 to 96 with b × q ≡ a (mod 97). Shuffle the cells, hide half of them, and train a small network on the visible half. Then ask it about the hidden half.",
        "This is the experiment in which Power et al. first saw a network generalize long after fitting its training data: division modulo 97, with half of the table for training. The network in this note is Capri-Micro with a single block. On ten random seeds, each with its own random half, it learned to answer every hidden cell.",
        "Before reading on, think about what that takes. Say the cell (68, 52) is hidden. Its answer is 61, since 52 × 61 = 3,172 = 32 × 97 + 68. The network never saw 68 divided by 52. What could the visible cells have taught it about this pair?",
        "The answer we found runs through a piece of nineteenth-century number theory: waves that Peter Gustav Lejeune Dirichlet built to study prime numbers. We will build them from scratch. All it takes is the complex exponential and the idea of an average, the kind you compute with an integral.",
        "How the table itself is built, and why each cell has exactly one answer, is the subject of an earlier note.",
      ],
      relatedArticle: "modular-division-mod-97",
      sources: [
        { label: "Power et al., Grokking: generalization beyond overfitting on small algorithmic datasets (arXiv 2201.02177)", href: "https://arxiv.org/abs/2201.02177" },
      ],
    },
    {
      title: "What does a shift do to a wave?",
      paragraphs: [
        "Start on a circle. The function exp(iθ) = cos θ + i sin θ is the point at angle θ on the unit circle of the complex plane: an arrow from 0 that turns once as θ runs from 0 to 2π. For a whole number k, the function exp(ikθ) turns k times as fast. Call it the wave of frequency k.",
        "Now shift the wave by an angle φ, so that θ becomes θ + φ. Before reading on, predict how exp(ik(θ + φ)) compares with exp(ikθ).",
        "It is exp(ikφ) · exp(ikθ): the old wave times one fixed number. Every arrow of the wave has turned by the same angle kφ, and that is all. A shift scrambles the values of most functions, but a wave comes through intact, only turned.",
        "Here is a bit of jargon. When an operation only multiplies a function by a number, the function is called an eigenfunction of the operation, from the German eigen, “own”. Each wave is an eigenfunction of every shift at once.",
        "The second fact is about overlap. To measure what two functions f and g on the circle have in common, average f times the complex conjugate of g over one turn: (1/2π) ∫ f(θ) ḡ(θ) dθ, with θ from 0 to 2π. The bar means the complex conjugate, the mirror image across the real axis, which turns an arrow back by its own angle. Pause here and compute the overlap of the waves of frequency 1 and 2.",
        "The integrand is exp(iθ) · exp(−2iθ) = exp(−iθ), an arrow that turns once, backwards. Its antiderivative i·exp(−iθ) takes the same value at θ = 0 and at θ = 2π, so the integral is 0. The same happens for any two different frequencies k and m: the integrand exp(i(k − m)θ) turns a whole number of times and averages to 0. For k = m the integrand is 1, and so is the average. Waves with this property are called orthogonal, the word for perpendicular vectors, whose dot product is 0.",
        "These two facts are why Fourier analysis builds functions out of waves. The overlap of a function with the wave of frequency k says how much of that wave the function contains, and shifting the function only turns each of those amounts.",
      ],
      sources: [
        { label: "Lean: wave_shift and wave_overlap, a shift only turns a wave, and different waves have overlap 0", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Waves.lean" },
      ],
    },
    {
      title: "What if the circle has only 96 points?",
      paragraphs: [
        "Our numbers will come in a circle of 96, not a continuum. So keep only the 96 equally spaced angles θ = 2πt/96, for t = 0, 1, …, 95. The wave of frequency k becomes exp(2πi·kt/96), an arrow that turns by k/96 of a full turn at each step, and the integral over the circle becomes the average over the 96 points.",
        "A shift is now a step along the points, t → t + s, counted around the circle, so that 95 + 1 lands back on 0. This is addition modulo 96. It still only turns each wave: exp(2πi·k(t + s)/96) = exp(2πi·ks/96) · exp(2πi·kt/96).",
        "Does orthogonality survive? The overlap of the waves k and m is now the average of exp(2πi·(k − m)t/96) over the 96 points, and that is itself a wave, of frequency k − m. So the question is what one wave averages to. Guess the answer for frequency 1 before you play Figure 1.",
      ],
      dirichlet: "roots",
      closingParagraphs: [
        "Laid tip to tail, the 96 arrows of frequency 1 each turn 1/96 further than the one before. Together they trace a regular polygon with 96 sides and arrive back where they began, so their sum is exactly 0. Frequency 3 goes around a polygon of 32 sides three times, and frequency 32 points in only three directions, 32 times each, yet both come back to 0 as well. Only frequency 0, an arrow that never turns, walks off in a straight line: its 96 arrows sum to 96, and their average is 1.",
        "Here is why, for every frequency k from 1 to 95. Turn all the arrows by one more step, exp(2πi·k/96). Arrow t becomes arrow t + 1 and the last becomes the first, so the sum S of all 96 does not change: exp(2πi·k/96) · S = S. A turn by less than a full turn moves every point except the origin, so S = 0.",
        "So on 96 points the waves k = 0, 1, …, 95 are still orthogonal: each has overlap 1 with itself and 0 with every other. Orthogonal functions are independent: none of them can be built out of the others. There are as many of these as there are points, so every function on the points is a sum of waves, in exactly one way: f(t) = Σₖ cₖ exp(2πi·kt/96). To find the amount cₖ, take the overlap of f with wave k; orthogonality wipes out every other term. This is the discrete Fourier transform.",
        "Waves on 96 points are the natural coordinates for addition modulo 96. Division modulo 97 does not look like addition at all. Or does it?",
      ],
      sources: [
        { label: "Lean: sum_wave, sum_wave_mul_conj and existsUnique_wave_expansion, the waves on 96 points", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Waves.lean" },
      ],
    },
    {
      title: "What are the waves of multiplication?",
      paragraphs: [
        "Division undoes multiplication, so the waves we want should come through multiplication the way exp(ikθ) comes through a shift: multiplying the input should only turn them. On the positive real numbers you already know the tool for this. The natural logarithm turns multiplication into addition, ln(xy) = ln x + ln y.",
        "So read a wave through the logarithm: w(x) = exp(iω ln x), an arrow that turns as ln x grows, at a rate set by the real number ω. Before reading on, work out what happens to w when x is multiplied by a constant c.",
        "w(cx) = exp(iω(ln c + ln x)) = exp(iω ln c) · w(x). Multiplying the input by c only turns the arrow, by the angle ω ln c. These are the waves of multiplication, and they are nothing new: Fourier waves, read through the logarithm. (Analysts know this change of variables as the Mellin transform; we will not need it.)",
        "Our numbers are the remainders 1, …, 96, multiplied modulo 97. To copy the trick, we need a logarithm for them: some way to turn multiplying remainders into adding numbers.",
      ],
    },
    {
      title: "Is there a logarithm for remainders?",
      paragraphs: [
        "Start at 1 and keep multiplying by 5, keeping only the remainder after division by 97: 1, 5, 25, then 125, which leaves 28, then 140, which leaves 43, then 215, which leaves 21. The walk goes on 8, 40, 6, 30. What comes after 30?",
        "5 × 30 = 150, which leaves 53. Keep going and something remarkable happens: the walk visits every remainder from 1 to 96 exactly once, and only at step 96 does it return to 1. Not every starting number does this. The powers of 2 return to 1 after 48 steps, and so do the powers of 3, each having visited only half of the remainders; the powers of 4 return after 24. A number whose powers visit every nonzero remainder is called a primitive root, and 5 is the smallest primitive root modulo 97.",
        "So every remainder a has a step number, the n with 5ⁿ ≡ a (mod 97). Call it the discrete logarithm of a and write it log a: log 1 = 0, log 5 = 1, log 25 = 2, log 28 = 3. Now test the property that made ln useful, on the smallest case we have. 5 × 25 = 125 ≡ 28, and log 5 + log 25 = 1 + 2 = 3 = log 28.",
        "It holds in general, with one twist. If 5ⁿ ≡ a and 5ᵐ ≡ b, then ab ≡ 5ⁿ⁺ᵐ, so log(ab) = log a + log b, where the sum is counted modulo 96: the step numbers go around a circle of 96, because 5⁹⁶ ≡ 1 brings the walk back to its start. The remainder 0 has no logarithm, since no power of 5 is 0. Row 0 of the table, where every answer is 0, will get its own remark later.",
        "Figure 2 draws the walk. The remainders sit around a circle, first in their natural order, 1 to 96 counterclockwise from the right, like the hours on a clock face run backwards. Before you switch the order, guess what the walk will look like when each remainder is placed by its logarithm instead.",
      ],
      dirichlet: "walk",
      closingParagraphs: [
        "In the natural order the walk is a tangle of chords: multiplying by 5 throws you across the circle with no visible rule. Placed by their logarithm, the same remainders line up so that every multiplication by 5 is a step of one notch, and the tangle unwinds into a polygon.",
        "Multiplying by any remainder c is then a turn by log c notches, the same turn wherever you start. Multiplication modulo 97 has become rotation of a circle of 96 notches, which is addition modulo 96. Division is turning back: log(a/b) = log a − log b. For example, log 28 − log 5 = 3 − 1 = 2 = log 25, and indeed 28 / 5 = 25, since 5 × 25 = 125 ≡ 28.",
        "Power et al. made the same observation about their experiment: once every nonzero remainder is written as a power of a primitive root, division modulo 97 and subtraction modulo 96 are the same table with the symbols renamed. A network that sees each number only as a symbol cannot tell them apart.",
        "And a circle of 96 notches is exactly where the waves of Figure 1 live.",
      ],
      sources: [
        { label: "Lean: five_least_primitive_root, log_mul and log_div, the discrete logarithm modulo 97", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Log97.lean" },
      ],
    },
    {
      title: "What does a wave look like on the remainders?",
      paragraphs: [
        "Put the two ideas together. Figure 1 has waves on a circle of 96 notches, and Figure 2 puts every remainder on such a circle, at notch log a. So read the wave of frequency k at the notch of a: χₖ(a) = exp(2πi · k · log a / 96). Read it as: find the notch of a, go around k times as fast, and point an arrow there. (χ is the Greek letter chi.)",
        "You have met one of these already. For k = 1 the arrow χ₁(a) points at the place of a in the logarithmic order of Figure 2.",
        "Numbers first. χ₁(5) is 1/96 of a turn, χ₁(25) is 2/96 of a turn and χ₁(28) is 3/96 of a turn. Multiplying two arrows of length 1 adds their angles, so χ₁(5) · χ₁(25) is 3/96 of a turn. It equals χ₁(28), and 28 is 5 × 25 mod 97.",
        "That is the first property, and it holds at every frequency: χₖ(ab) = χₖ(a) · χₖ(b), because the logarithm turns the product into a sum of notches and the wave turns a sum of angles into a product of arrows. It is the remainder version of w(cx) = w(c) · w(x) for the waves exp(iω ln x). Multiplying the input only turns the arrow.",
        "The second and third properties come straight from Figure 1. As a runs over the 96 remainders, log a runs over all 96 notches, so the overlap (1/96) Σₐ χₖ(a) χ̄ₘ(a) is the average of the wave of frequency k − m over the 96 points: 1 if k = m and 0 otherwise. And 96 orthogonal functions on 96 remainders form a basis, so every function of a nonzero remainder is a sum of the χₖ in exactly one way.",
        "Functions with these properties are called Dirichlet characters. Dirichlet introduced them in 1837 to prove that an arithmetic progression a, a + m, a + 2m, …, whose first term and step share no common factor, contains infinitely many primes. We will call the 96 characters modulo 97 the Dirichlet basis. Choosing 5 was a convenience: another primitive root numbers the notches differently, but it yields the same 96 characters, only under different values of k.",
        "One character deserves a second look. χ₄₈(a) = exp(πi · log a) = (−1)^(log a) is +1 when log a is even and −1 when it is odd. The remainders with an even logarithm are exactly the squares modulo 97, because 5^(2j) = (5^j)², so χ₄₈ answers the question “is a a square modulo 97?” Number theorists know it as the Legendre symbol.",
      ],
      sources: [
        { label: "Lean: chi_mul, sum_chi_mul_conj and existsUnique_chi_expansion, the three properties of the characters", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Characters.lean" },
        { label: "Lean: existsUnique_chi and chi_48_eq_legendreSym, every character is some χₖ, and χ₄₈ is the Legendre symbol", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Legendre.lean" },
      ],
    },
    {
      title: "What does division do to the arrows?",
      paragraphs: [
        "Here is why characters suit our problem. Before reading on, write χₖ(a/b) in terms of χₖ(a) and χₖ(b).",
        "Since b × (a/b) ≡ a, the first property gives χₖ(b) · χₖ(a/b) = χₖ(a). So χₖ(a/b) = χₖ(a) / χₖ(b) = χₖ(a) · χ̄ₖ(b): take the arrow of a and turn it back by the angle of the arrow of b. (Dividing by an arrow of length 1 is the same as multiplying by its conjugate.) In Figure 3, pick a and b and watch the three arrows. Change k and they all spin, but the rule holds at every frequency.",
      ],
      dirichlet: "characters",
      closingParagraphs: [
        "For the hidden cell (68, 52) at k = 1, the arrow of 68 sits at 61 notches and the arrow of 52 at 93. Turning back gives 61 − 93 = −32, which is 64 notches around the circle, and the remainder at notch 64 is 61, the answer.",
        "Now turn the question around, the way a network meets it. It is given a and b and has to find q. For each candidate q, look at the arrow χₖ(a/(bq)) = χₖ(a) · χ̄ₖ(b) · χ̄ₖ(q). At the answer this arrow points straight at 1, at every frequency. Is that enough to pick out the answer?",
        "At k = 1 it is, in principle: χ₁ gives every remainder its own notch, so only the answer points at 1. But the runner-up is one notch away, where the real part is cos(2π/96) ≈ 0.998, hardly different. At k = 12 the arrow points at 1 for twelve candidates at once, because the wave of frequency 12 comes around every 8 notches. Pause: at k = 48, how many candidates point at 1?",
        "Forty-eight. χ₄₈ only knows whether a/(bq) is a square. No single character settles the question cleanly. Each one is a hint, and the next step is to combine them.",
      ],
      sources: [
        { label: "Lean: chi_div and chi_one_hidden, division turns the arrow back, and the hidden cell (68, 52)", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Characters.lean" },
        { label: "Lean: card_chi_eq_one, one character points at 1 for gcd(k, 96) candidates", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Candidates.lean" },
      ],
    },
    {
      title: "How do you combine the hints?",
      paragraphs: [
        "Let every candidate q get a score, and let the answer be the candidate with the highest score. Each character offers a score of its own, the real part of its arrow: Re χₖ(a/(bq)) = cos(2π · k · d / 96). Here d = log a − log b − log q, counted modulo 96, is the number of notches between the candidate and the answer. At the answer d = 0 and the score is cos 0 = 1, as high as a cosine goes.",
        "To combine the hints, add them up, each with a weight: f(d) = Σₖ wₖ cos(2π · k · d / 96). Every term peaks at d = 0, so the sum does too. The question is by how much. Here is a piece of jargon we will use all the way through: the margin is f(0) − max f(d), the score of the answer minus the best score of a wrong candidate, d ≠ 0. A positive margin means the right answer wins, and the larger the margin, the more noise it can absorb.",
        "Two simplifications are hiding in that formula. The frequencies run only from 1 to 48, because χ₉₆₋ₖ is the mirror image of χₖ and has the same real part, while k = 0 adds the same constant to every candidate and never changes the winner. And every term is a plain cosine. A general function of d would also allow shifted waves, cos(2π · k · d / 96 + φₖ) with a phase φₖ; in the trained networks of this note the phases of all the main frequencies are within 0.05 radians of 0, so we leave them out.",
        "Before you open Figure 4, estimate the margin of k = 1 on its own, and of k = 12 on its own.",
      ],
      dirichlet: "clock",
      closingParagraphs: [
        "On its own, k = 1 has a margin of 1 − cos(2π/96) ≈ 0.002: the answer barely beats its neighbours. On its own, k = 12 has none, because every eighth notch ties with the answer. Each frequency is blind in its own way, but they are blind in different places. Switch on more of them and the bar at d = 0 grows by 1 with every frequency, while the wrong candidates’ scores partly cancel. With all 48 at weight 1, the answer scores 48 and every wrong candidate scores 0 or −1, a margin of 48.",
        "A few frequencies already do well. The preset “Seed 11” switches on 7, 12, 22, 23, 39, 43, 45, 47 and 48, the frequencies that one of our trained networks ended up using, as we will see. At equal weights they give a margin of 6.20 out of a possible 9.",
        "We will call such a sum a clock, after the way Figure 4 draws it: a dial of 96 notches that strikes at the answer.",
        TRAINED_CLOCK,
        "Notice what we never had to assume. Suppose some machine scores the candidates, and its score depends on a, b and q only through a/(bq). Then its score is a function of the single notch number d, and every function on 96 notches is a sum of waves in exactly one way. So the scores of anything that divides this way form a clock in the Dirichlet basis, automatically. All the freedom is in the weights and phases. That is a statement about outputs only: it says nothing about how a network computes its scores inside. That is where we go next.",
      ],
      sources: [
        { label: "Lean: clockMargin_one, clockMargin_twelve and clockMargin_all, the margins of k = 1, of k = 12 and of all 48", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/ClockMargins.lean" },
        { label: "Lean: existsUnique_clock, scores of a/(bq) alone are a clock", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Notches.lean" },
      ],
    },
    {
      title: "Meet Capri-Micro",
      paragraphs: [
        "Now the network. Capri-Micro is small enough to describe completely, so let us do that, one piece at a time.",
        "Each remainder r from 0 to 96 owns a list of 128 numbers, its embedding E_r, which training is free to change. Think of it as a point in a 128-dimensional space. Before it is used, the list is rescaled to a root mean square of 1, an operation called RMSNorm: r = E / rms(E), where rms(E) is the square root of the mean of the squares of the 128 entries. (A tiny 10⁻⁵ is added under that root so that nothing is ever divided by 0; we will ignore it.)",
        "The question (a, b) becomes one point, x₀ = r_a + J r_b. Here J turns each consecutive pair of entries a quarter turn, (s, t) ↦ (−t, s), so that the network can tell the numerator from the denominator: without it, (a, b) and (b, a) would look the same.",
        "Then comes the only block. It computes 128 numbers h = Up · x₀, each a weighted sum of the entries of x₀; each of them is called a unit. Every unit is bent by the same function, SiLU(h) = h / (1 + e^(−h)), which is close to 0 for large negative h and close to h for large positive h. A second weighted sum, Down, maps the 128 bent units back to 128 entries, RMSNorm rescales the result, and a factor g = 1/√2 sets its size before it is added to x₀: x = x₀ + g · RMSNorm(Down · SiLU(Up · x₀)).",
        "Finally every candidate q gets a score, the dot product z_q = ⟨x, r_q⟩ of x with the normalized embedding of q. That is all: 97 embeddings and two 128 × 128 matrices, 45,184 numbers in total.",
        "Scores become probabilities through softmax, p_q = e^(z_q) / Σ_r e^(z_r), and on each cell the network is graded by the cross-entropy loss −ln p_label: near 0 when it is sure of the right answer, large when it is sure of a wrong one. For scores 3, 1 and 0 over three candidates, the first gets probability e³ / (e³ + e¹ + e⁰) ≈ 0.84, and if it is the right one, the loss is about 0.17.",
        "Think of the 45,184 numbers as one point θ. The average loss over the training half, L(θ), is then a function on a 45,184-dimensional space, and training walks downhill on it, roughly dθ/dt = −∇L. Our runs use a refinement called Adam, which smooths the gradient over recent steps and scales each coordinate's step by a running estimate of that coordinate's gradient size. The settings: learning rate 0.001, β = (0.9, 0.98), ε = 10⁻⁸, no weight decay, batches of 512 cells, ten steps per epoch, 32-bit floating point. Each of the ten seeds fixes its own random start, its own random half of the table and the order of its batches.",
      ],
      sources: [
        { label: "Lean: Capri-Micro as described here, card_paramIndex and softmax_example", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Model.lean" },
      ],
    },
    {
      title: "How can a sum make a product?",
      paragraphs: [
        "Look at what one unit sees. Its input is Up_k · x₀ = Up_k · r_a + Up_k · J r_b: a number that depends on a, plus a number that depends on b. Call them u(a) and v(b). Nothing before the bend multiplies anything about a by anything about b. Yet division through characters needs exactly that, χ(a) · χ̄(b). Pause here: how can a unit that only adds produce a product?",
        "The bend does it. Near 0, SiLU(h) = h/2 + h²/4 − h⁴/48 + …, and the square of a sum contains a product: (u + v)² = u² + 2uv + v². So the unit's output contains uv/2.",
        "Now suppose u and v are waves over the logarithm: u(a) = A cos(α + φ_u) with α = 2π · k · log a / 96, and v(b) = B cos(β + φ_v) with β = 2π · k · log b / 96. The product-to-sum rule of trigonometry gives uv = (AB/2) [cos(α − β + φ_u − φ_v) + cos(α + β + φ_u + φ_v)]. The first wave depends on log a − log b = log(a/b): it is a character of the quotient, which is what division needs. The second depends on log(ab), the product, which division does not need.",
        "The unit then writes into every score through Down: candidate q receives the unit's output times a number w(q) = Down_k · r_q, up to the normalization and the factor g. If w is a wave too, w(q) = C cos(γ + φ_w) with γ = 2π · k · log q / 96, then uv/2 · w contains (ABC/8) cos(2π · k · d / 96 + φ_u − φ_v − φ_w), where d is again the number of notches between q and the answer. That is one wave of the clock of Figure 4, at frequency k, shifted by the phase φ_u − φ_v − φ_w.",
        "Before reading on: for this wave to peak at the answer, d = 0, what must φ_u − φ_v − φ_w be?",
        "Zero, or a whole number of turns. Then the unit's vote is largest at the answer. If its phases are off by half a turn, it votes for every candidate except the answer. So cos(φ_u − φ_v − φ_w), which we will call the unit's alignment, says how well it votes: 1 for perfectly, −1 for perfectly wrong.",
        "This is a picture, not a derivation. The units are not small, so SiLU is more than its first two Taylor terms, and the other pieces, u², v², the wave of log(ab) and the higher powers, also land in the scores. They will come back later as noise. The hope is that training makes u, v and w waves of one frequency, with aligned phases. Whether it does, we can measure.",
      ],
      sources: [
        { label: "Lean: abs_silu_sub_taylor_le, unit_vote and forall_cos_add_le_iff, the bend, one unit's vote and its phase", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Products.lean" },
      ],
    },
    {
      title: "What do the units look like?",
      paragraphs: [
        "To read a unit, list u(a) for the 96 remainders a in the order of their logarithm, and likewise v(b) and w(q). Each list is a function on 96 notches, so the Fourier transform of Figure 1 splits it into frequencies. Three readings summarize a unit: the dominant frequency of each of u, v and w; their concentration, the dominant frequency's share of the power with the constant left out (1 for a pure wave); and the alignment, read at the dominant frequency of u. A unit's strength is rms(u) · rms(v) · rms(w), the size of its product term.",
        "Figure 5 follows the four strongest units of seed 11 through training. Before you press Play, think about what the units should look like at epoch 0, when every weight is random.",
      ],
      dirichlet: "neurons",
      closingParagraphs: [
        TRACED_STORY,
        TABLE_INTRO,
      ],
      table: UNIT_TABLE,
    },
    {
      title: "Have networks been caught doing this before?",
      paragraphs: [
        "Yes, and not only for addition. Nanda et al. reverse-engineered a one-layer transformer trained on addition modulo 113 and found it computing with sines and cosines at five key frequencies, combined through the same trigonometric identities. Chughtai, Chan and Nanda then showed that this is one case of an algorithm for composition in any finite group, and found it in networks trained on seven groups: map each input to a matrix of an irreducible representation of the group, multiply the two matrices, and score each candidate c by a character, the trace of the representation at (ab)c⁻¹. For the cyclic group of addition modulo 113, the representations are rotations by multiples of 2πk/113, and the algorithm is the Fourier algorithm of Nanda et al.",
        `Our task is of the same kind. The nonzero remainders under multiplication modulo 97 form a cyclic group of order 96, generated by 5, and its irreducible representations over the complex numbers are exactly the 96 Dirichlet characters. Among the seven groups of Chughtai et al. is the cyclic group of order 118, a composite order like ours. Chughtai et al. work over the real numbers, where for k from 1 to 47 the characters χₖ and χ₉₆₋ₖ merge into one rotation of the plane, whose character is 2 cos(2π · k · log x / 96), and χ₄₈ is the sign representation; that is why the clock needs only the frequencies 1 to 48. Division a / b is composition a · b⁻¹, which only renames the second input, so the clock of Figure 4 is what their algorithm outputs for this group, read through the logarithm.¹ They also report what they call weak universality: networks trained on one group from different seeds learn different sets of representations, and even different numbers of them. The table of units in the previous section shows the same thing here.`,
        "Our coordinates have been seen on the twin of this table, multiplication modulo 97: dividing by b is multiplying by 1/b. Xu trained two-layer transformers with AdamW on half of the multiplication table and studied the leading directions of the weight updates, read as changes of the network's function. In the plain order of the remainders these show no clear frequency. Placed by their discrete logarithm with the same primitive root, 5, all three leading directions peak at one frequency. That is a different object from our units, and a different model and optimizer, but the same coordinates.",
        "Morwani et al. proved that one-hidden-layer networks with the bend x² that reach the maximum margin, measured in a particular norm, on the whole addition table of ℤ_p for a prime p consist of units with a single frequency whose phases add up, and use every frequency; they also note that ReLU networks trained with weight decay come out nearly, but not exactly, single-frequency.",
        "Our setting differs in almost every respect: SiLU and normalization instead of x², half of the table instead of all of it, a circle of 96 notches instead of a prime, and Adam without any penalty instead of a maximum-margin problem. Their theorem does not apply here. Still, the comparison is telling. Our units match theirs in the alignment, match only partly in the single frequency, and differ in using only a handful of frequencies, as the key frequencies of Nanda et al. do.",
        `So here is the second working hypothesis of this note. H2: as training goes on, Capri-Micro's units approach the Dirichlet basis: each comes to read one character of a, the same character of b, writes the same character of q, and lines up its phases. At the stop they are not there yet: in the median unit, the dominant frequency holds ${Math.round(100 * concSpan[0])}% to ${Math.round(100 * concSpan[1])}% of the power. We have no proof.`,
      ],
      footnotes: ["¹ Zhong et al. already call the algorithm of Nanda et al. the Clock. They also found networks trained on modular addition that compute a different algorithm, which they call the Pizza; we have not looked for one in our seeds."],
      sources: [
        { label: "Nanda et al., Progress measures for grokking via mechanistic interpretability (arXiv 2301.05217)", href: "https://arxiv.org/abs/2301.05217" },
        { label: "Chughtai, Chan and Nanda, A toy model of universality: reverse engineering how networks learn group operations (arXiv 2302.03025)", href: "https://arxiv.org/abs/2302.03025" },
        { label: "Zhong et al., The clock and the pizza: two stories in mechanistic explanation of neural networks (arXiv 2306.17844)", href: "https://arxiv.org/abs/2306.17844" },
        { label: "Xu, Spectral edge dynamics reveal functional modes of learning (arXiv 2604.06256)", href: "https://arxiv.org/abs/2604.06256" },
        { label: "Morwani et al., Feature emergence via margin maximization: case studies in algebraic tasks (arXiv 2311.07568)", href: "https://arxiv.org/abs/2311.07568" },
      ],
    },
    {
      title: "How can it answer a pair it never saw?",
      paragraphs: [
        "Back to the question from the beginning. The cell (68, 52) is hidden from seed 11, and its answer is 61. We now know the shape of the network's scores: a clock, plus whatever else the units write. Set the rest aside for a moment and ask what a clock needs to know about this cell.",
        "The clock scores candidate q by f(d), with d = log a − log b − log q. Before reading on: which other cells of the table give every candidate exactly the same clock score as (68, 52) does?",
        `Every cell with the same answer. If a / b = 61, then log a − log b ≡ log 61 (mod 96) whatever a and b are, so every candidate q sits at the same notch d = log 61 − log q. There are 96 such cells, one in each column, (61b mod 97, b), and ${answer61} of them are in seed 11's training half. The network never saw 68 divided by 52, but it saw the answer 61 ${answer61} times, on other pairs, and a clock cannot tell those cells from this one.`,
        "Figure 6 draws the whole table for seed 11, with its training cells in grey and its hidden cells in white. The cells whose answer equals that of the chosen cell are colored, dark where the network trained on them and light where it did not. In the natural order they are scattered over the table. Before you switch to the order of the logarithm, the way Figure 2 rearranged the circle, guess what shape they will form.",
      ],
      dirichlet: "table",
      closingParagraphs: [
        `A diagonal. With rows and columns placed by their logarithm, the answer in a cell depends only on its row minus its column, counted around the circle of 96, so the cells with one answer form a stripe at 45 degrees that wraps around the edges of the table. This is the renaming of Power et al. made visible: the table of division has become the table of subtraction modulo 96. Every stripe is roughly half grey and half white; the random half holds ${answerSpan[0]} to ${answerSpan[1]} cells of each nonzero answer.`,
        "Now count what the training half pins down. A network that merely memorized it would know nothing about the 4,656 hidden cells: their 97 scores each, 451,632 numbers in all, could be anything without changing a single training score. A clock has no such freedom. Its score for candidate q on cell (a, b) is f(d), one function on 96 notches shared by every cell, and seed 11's clock is mostly nine frequencies, a weight and a phase each, about 18 numbers. Better still, whether a clock answers a cell correctly does not depend on the cell at all. On every cell with a ≠ 0, the 96 nonzero candidates sit at the 96 notches d = 0, 1, …, 95, once each, so the answer wins exactly when f(0) beats every other value of f. A clock that is right on one such cell is right on all of them, seen or hidden.",
        "That is how the clock carries what the network learned to cells it never saw. Notice that it took the right coordinates. A standard generic method for filling in a partly known table, completion by minimum nuclear norm, fills in the missing entries so that the whole table is as simple as possible, roughly meaning close to a sum of a few tables of the form column times row; we will not need the exact definition. Encode each answer q by the arrow exp(2πi · q / 97), the plain wave on the remainders that knows nothing of logarithms. Then the 96 columns of the table are perpendicular to each other and all of the same length, as far from simple as a table can be, and we proved in Lean that the method then prefers some other table to the true one, from any part of it that leaves out even one cell.",
        "Encode the answer through a character instead. χₖ(a/b) = χₖ(a) · χ̄ₖ(b) is a column times a row, the simplest table there is. For a ≠ 0, any entry follows from three others, χₖ(a′/b′) = χₖ(a′/b) · χₖ(a/b′) / χₖ(a/b), so chains of known cells reach all the rest. For seed 11 we proved in Lean that the nuclear-norm method then returns the true table [χₖ(a/b)] on the cells with a, b ≠ 0, for every k. What the proof takes from the training half is one chain of a particular shape: a path that alternates between columns and rows, b₀, a₀, b₁, a₁, …, visits each of the 96 nonzero columns and the 96 nonzero rows once, and steps only along training cells. Such a path connects every row with every column, and its cells (aᵢ, bᵢ) put a known cell in each row and each column; together these two facts pin the method to the true table. The data are the same in both encodings. The coordinates make the difference. The analogy has a limit, though: the theorem is about a convex method that is given the character coordinates, while the network neither runs that method nor is given the coordinates, and how it finds them is what H2 leaves open.",
        ...ROW_ZERO,
        `That would be the end of the story if the network's scores were a pure clock. They are not. Subtract the clock and what remains still contains a part that depends on a alone, a part that depends on b alone, and a rest that depends on the whole cell. Unlike the clock, those parts are fitted on the training half only, and on a hidden cell nothing holds them in check. On seed 11's weakest hidden cell, which is (68, 52) itself, the clock puts the answer ${weakest.parts[0].toFixed(1)} ahead of the strongest rival, ${weakest.rival}, and the other parts eat all of that lead but ${weakest.margin.toFixed(2)}. How much they eat, seed by seed, is the next question.`,
      ],
      sources: [
        { label: "Lean: isFlat_divKernel and not_returned_div, the flat table of exp(2πi · (a/b)ᵏ / p)", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/Grokking/FlatSpectrum/TablePart/DivFlat.lean" },
        { label: "Lean: rank_taskKernel_mul_mulChar, the character table of a × b has rank 1", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/Grokking/FlatSpectrum/CharacterBases.lean" },
        { label: "Lean: returned_chi11, the nuclear-norm method returns [χₖ(a/b)] from seed 11's training half", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Recovery.lean" },
        { label: "Lean: notch_bijOn and clock_right_iff_right, a clock right on one cell is right on all of them", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Notches.lean" },
        { label: "Lean: chi_div_of_three, any entry of a character table follows from three others", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Candidates.lean" },
      ],
    },
    {
      title: "What eats the clock's lead?",
      paragraphs: [
        "To see what happens on a hidden cell, split the network's scores into pieces. Take the cells and candidates with a, b and q all nonzero, where logarithms exist, and subtract from every score the mean score of its cell. What is left splits into five parts: the clock f(d), a function of a/(bq) alone; a bias h(q), a function of the candidate alone; an a part, a function of a and q; a b part, a function of b and q; and a rest, everything else. Each is found by averaging. The clock is the average over all cells at the same notch d, as for the trained clock of Figure 4; the bias is the average over all cells for one candidate; the a part is the average along a row, less the bias, and the b part the average down a column, less the bias. This split is bookkeeping, not mechanism: the parts are averages of the network's outputs, not pieces of its wiring.",
        "The margin of a cell splits the same way. The answer's score minus the strongest rival's score is the clock's share plus the shares of the bias, the a part, the b part and the rest. The clock's share is f(0) − f(d) at the rival's notch, so it is at least the clock's margin, on every cell alike. The other shares change from cell to cell. Before reading on: on a cell the network was trained on, would you expect the a, b and rest parts to help the answer or to hurt it? And on a hidden cell?",
        LIFTS,
        "It is not, and the reason fits in a paragraph. Take the a part. On cell (a, b) it lifts the answer by A(a, a/b). Fix a row a and let b run over the 96 columns: the answer a/b runs over all 96 nonzero remainders, once each. So the row's total lift is the sum of A(a, q) over all candidates q, which is 0, since the part averages to 0 over the candidates. Summed over the whole table, the a part lifts the answers by exactly 0. The same argument runs down the columns for the b part. For the rest, the total lift over the table is 96² times its average over the cells at d = 0, and that average is 0, because everything that depends on d alone went into the clock. So for each of the three parts, the number of training cells times their mean lift plus the number of hidden cells times theirs is 0. Off row 0, seed 11 has 4,612 training cells and 4,604 hidden ones, nearly equal numbers, so the two means are nearly opposite.",
        `So whatever the network learns beyond the clock has a price, and the hidden half pays it. Training raises every training answer by whatever means it has, and each time it uses the a, b or rest part to do so, it lowers the hidden answers by the same total. On average that is little, at most ${two(heldLift)} per part on any seed. On an unlucky cell it can be much more.`,
        "Figure 7 shows the bill on the unluckiest cell of each seed, the hidden cell with the smallest margin at the stop. The blue bar is the clock's lead of the answer over the strongest rival; each bar below it adds or takes what one more part contributes. Before you look, guess: of a clock's lead of about 25, how much is left?",
      ],
      dirichlet: "margins",
      closingParagraphs: [
        BILL,
        "Could the network get every cell right without the clock, by the other parts alone? No, and the argument is again an average. Fix a wrong notch d. The clock's lead f(0) − f(d) is the average, over all cells, of the answer's score minus the score of the candidate d notches away. On each cell that difference is at least the cell's margin, since the margin subtracts the strongest rival, the worst case. Averaging, f(0) − f(d) is at least the mean margin, for every d ≠ 0. So the clock's margin is at least the average margin of the cells, which is at least the smallest. If every cell is right, the clock is right.",
        "The picture, then, is a race between two things: the clock, shared by every cell and fitted on all the training cells together, and the parts that fit individual cells, which help the training half and cost the hidden half. At the stop the clock wins on every hidden cell of every seed. On the weakest ones, though, it wins by a hair. Does a hair last?",
      ],
      table: MARGIN_TABLE,
      sources: [
        { label: "Lean: lift_balance and mean_margin_le_clock, the zero lifts and the clock's lead over the mean margin", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Ledger.lean" },
      ],
    },
    {
      title: "Does the answer stay right?",
      paragraphs: [
        "Every seed was trained until it had answered every cell, in both halves, for 1,000 epochs in a row, and stopped there. That rule is ours, not a law of nature: nothing in it promises the next epoch. Training never looks at the hidden half, and Figure 7 showed that what it learns besides the clock pushes the hidden answers down. Some of them sit a hair above the line. So we let two seeds, 23 and 31, run 1,000 epochs past their stops.",
        "Is there one number we could watch that would vouch for all 4,656 hidden answers at once, without checking them one by one? Try to find it before reading on. A hint: think about what a single wrong cell does to an average.",
        "There is, and it is the held-out loss: the average of −ln p_answer over the hidden cells, the same cross-entropy that training minimizes on the other half. Suppose one hidden cell is wrong, so some rival scores at least as high as the answer. Softmax then gives the rival at least as much probability as the answer, so the answer gets at most 1/2, and that cell alone has a loss of at least ln 2. Every other loss is positive. So the average over the 4,656 hidden cells is at least ln 2 / 4,656 ≈ 1.49 × 10⁻⁴. Turned around: whenever the held-out loss is below ln 2 / 4,656, every hidden answer is right. That is the whole argument, and it needs nothing about the network.",
        "Figure 8 plots the held-out loss of all ten seeds, with the threshold as a dashed line; the strip underneath marks every epoch with a wrong answer in either half. It opens on seed 23. Then look at seeds 53, 43 and 31.",
      ],
      dirichlet: "loss",
      closingParagraphs: [SEED_23, CROSSED, H1],
      table: HOLD_TABLE,
      sources: [
        { label: "Lean: forall_correct_of_mean_lt, a held-out loss below ln 2 / N makes every held-out answer right", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/Certificate.lean" },
        { label: "Lean: abs_score_le and crossEntropy_score_gt, no score exceeds (2 + 1/√2) · 128 in size, so the loss of every cell stays above 10⁻²⁹⁹", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks/LossFloor.lean" },
      ],
    },
    {
      title: "What is still open?",
      paragraphs: [
        "Here is where things stand. The arguments of this note are proved in Lean; the numbers it reads off the runs are measurements, not theorems; and two statements are working hypotheses, supported by the ten seeds and not proved. The table sorts them.",
      ],
      table: STATUS_TABLE,
      closingParagraphs: [
        "The deepest gap is the one H2 papers over. Nothing in Capri-Micro knows about logarithms, primitive roots or Dirichlet. Its loss is a sum of softmax terms over 4,656 cells, and its units add an embedding of a to a turned embedding of b and bend the sum. Yet by epoch 250 most of seed 11's unit strength sits in units that read one character each, with their phases lined up. Something in the gradient of that loss prefers the characters, and we have not found what.",
        "So the question to end on is the one Figure 5 raised. When a network that can only add and bend is trained on half of a division table, why does it reach for the waves that Dirichlet built to count primes?",
      ],
      sources: [
        { label: "Lean: Transformer.DirichletClocks, the note's arguments module by module", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/DirichletClocks.lean" },
      ],
    },
  ],
};
