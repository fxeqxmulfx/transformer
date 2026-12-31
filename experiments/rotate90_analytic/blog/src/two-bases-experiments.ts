import type { Article } from "./articles.ts";
import { numbers } from "./i18n.ts";
import { medianDiscrepancy } from "./figures/two-bases-entropy.ts";

const repository = "https://github.com/fxeqxmulfx/transformer/blob/main/";
const track = (name: string, label: string) => ({
  label,
  href: repository + "experiments/capri_milli_convergence/tracks/" + name + ".md",
});
const composition = track("composition", "Composition protocol, paired counts and reproduction commands");
const basisChange = track("basis-change", "Changing the basis inside the network, including the controls that failed");
const { int } = numbers("en");

export const trainingExperiments: Article["sections"] = [
  {
    title: "Can a network add by a rule and still be looking up the answer?",
    jump: { anchor: "two-routes", label: "Which operation comes first?" },
    paragraphs: [
      "Take the opening example, 68 / 52 + 1. Hiding the sum 61 + 1 leaves the network plenty of chances to see 68 / 52 with other shifts. A network could memorize 68 / 52 = 61, then add any shift it likes. It would pass the test in Figure 4. How would you catch it?",
      "Stop showing it 68 / 52, whatever the shift. We tried this on seed 122, withdrawing all the triples of 500 nonzero divisions from update 22,500. At 62,500 it answered 97.6% of ordinary held-out triples and 90.7% of the triples of hidden sums. On the withdrawn divisions it got 1.2%. A uniform guess gets about 1.03%.",
      "How often does training go this way? We ran 32 new seeds, 100–131, with learning rate and decay both 0.01 and 500 hidden sums. We watched the first 160,000 of 441,047 updates. At the first report with 10% correct on ordinary held-out triples, we measured the loss on the hidden sums. A lower loss means the model assigns more probability to the correct answer.",
    ],
    table: {
      caption: "The cutoff of 6 was chosen on earlier runs. The first test counts triples of sums seen in training. The second asks about sums hidden whole.",
      headings: ["First rule suggested by the data", "Seeds", "Loss on hidden sums at the first test", "Which accuracy came first?"],
      rows: [
        ["Division", "30 of 32", "7.73–9.94", "90% on ordinary triples"],
        ["Addition", "115 and 122", "4.04 and 3.38", "10% on hidden sums"],
      ],
    },
    closingParagraphs: [
      "The two tests agreed on all 32 seeds. Withdrawing divisions in separate continuations gave the distinction its meaning. In seeds 101, 108 and 127, accuracy on withdrawn divisions was 28%, 19% and 12%, close to the corresponding 28%, 20% and 13% on ordinary triples. In seeds 115 and 122 it was 1.6% and 1.2%.",
      "This separates two questions that sound alike. Which operation generalizes first? Which basis carries the scores at the end? A model can start by memorizing sums and finish on the additive clock. And the withdrawn divisions had appeared earlier. To test both rules on genuinely new pairs we will hide them from the first update.",
    ],
    sources: [
      track("roads", "How the two groups were defined and what happened when divisions were withdrawn"),
      { label: "The 32 training runs and the limits of the observation window", href: repository + "experiments/capri_milli_convergence/README.md" },
    ],
  },
  {
    title: "What can a network know when it gets only two answers in a hundred?",
    paragraphs: [
      "For a nonzero quotient, guess just one bit. Is it a square modulo 97? There are 48 nonzero squares, since each of the 96 nonzero numbers has the same square as its negative and no other number does. Knowing the bit cuts 96 possible quotients down to 48. A uniform guess within the right half still succeeds only 1/48 of the time.",
      "This bit is χ₄₈. In 13 of the 32 seeds, it was all our linear readout could distinguish about the quotient just after held-out loss first fell below 4.45. The readout was fitted on half of the nonzero divisions and tested on the other half. Other information may have been present in a form the readout missed.",
      "What takes so long? Replace either input a or b with the true quotient. In eight paired seeds, all 16 variants crossed that loss threshold at update 500. With the original inputs the median was 17,000. Asking for division alone on previously unseen divisions took about 3,000 updates in four runs. Combining the operations adds a delay of its own.",
      "We can also give the network a much smaller hint. At update 7,500 we nudged the weights so that the square character contributed 0.001 to the advantage of the right answer over answers for other quotients. Five of six runs passed a stricter loss threshold of 4.3 within 1,250 updates. With an equally large nudge toward scrambled answers, none of six passed it within 1,500.",
      "Does training have to wait for a large character in the embedding? We capped each character there near the strength expected by chance. All eight runs still escaped the initial plateau. The hint is sufficient to speed up many starts. Its location in the embedding is dispensable in this test.",
    ],
    sources: [
      track("division-first", "Giving the quotient, measuring one bit and capping the embedding"),
      track("standstill", "The small change to the weights and the scrambled control"),
      track("characters", "Which character appears first and what changes its identity"),
    ],
  },
  {
    title: "Can we choose which operation it memorizes?",
    paragraphs: [
      "Imagine keeping the same number of examples and the same number of distinct sums. In one training set most examples use just 24 values of c. In the other we spread the pairs across all 97 shifts. Would you expect the same rule to emerge?",
      "With about 100,600 triples from 2,207 pairs, all three runs concentrated on 24 columns found an additive clock by update 3,250. All three scattered controls were still memorizing sums at 15,000. In five related runs on 12 or 24 columns, excluding 466 whole divisions left just 0.6–1.4% correct on them, beside 95–98% on new triples of the remaining divisions.",
      "The order of the labels matters too. Replace addition with a random Latin square. Each possible answer still appears once per row and once per column. All twelve runs learned the pairs they saw. None exceeded 0.6% on the hidden ones within 40,000 or 60,000 updates. In a separate task even rounding down the ordinary average of two numbers gave 70–81% on hidden pairs. A group law is one way to connect the missing entries to the visible ones.",
      "What if we change only the initial embedding? Amplifying four randomly chosen waves fivefold, then restoring the total norm, sent 11 of 12 seeds toward addition first. None of the twelve unchanged starts went that way. But even randomly reassigning the amplified rows to the numbers did it in five of six trials. In those six paired runs the difference was speed. Five with the waves in order reached 10% on hidden sums by update 30,000. None with the rows shuffled did.",
    ],
    sources: [
      track("data-size", "Matched counts with concentrated and scattered sums"),
      track("symmetry", "Latin squares, averages and the structure of the second operation"),
      track("clock-waves", "Amplifying waves in the embedding and shuffling the rows"),
    ],
  },
  {
    title: "Can we bring the switch forward?",
    jump: { anchor: "interventions", label: "Three ways to speed up learning" },
    paragraphs: [
      "At update 70,000, seed 106 could answer familiar sums. It would take another 21,750 updates to get half the triples of hidden sums right. Suppose we start again from those weights and turn up the decay. What happens to the wait?",
      "Raising decay from 0.01 to 0.04 cut it to 6,000 updates. We chose six seeds whose original runs eventually switched. All six sped up. When we turned decay off instead, the five seeds tested still had only 1.2–1.9% correct on hidden sums after 1.4 times their original waits, even with 99.7–100% correct on the other held-out triples.",
      "Figure 5 compares three experiments. Read each pair of bars within a seed. The upper bar gives the original wait and the lower one the wait after the change. The starting checkpoints differ between experiments. The layer transplant times the first 10% correct. The other two time 50%.",
    ],
    twoBases: "waits",
    closingParagraphs: [
      "Try “Transplant layers”. Take the first three feed-forward layers from a checkpoint 20,000 updates further along and put them into the earlier network. In seed 107 the wait fell from 25,750 to 9,000. A change of the same length toward another run of the same age left it at 25,750. The transplant helped in all seven seeds. We had that same-age control in five.",
      "The choice of checkpoints matters. The six decay comparisons use the original runs as references. Restarting can change the optimizer state and the batches. In three separate checks a restart with fresh moments and different batches came within 1,000 updates of the original switch. Eleven of the 32 cohort seeds still had a table at 160,000. The faster switches tell us what can help once a switch is approaching.",
    ],
    sources: [
      track("small-model", "Weight decay changed during the table stage of the full transformer"),
      track("table-ripening", "Layer transplants and matched changes of the same length"),
      basisChange,
    ],
  },
  {
    title: "What exactly did we take out?",
    paragraphs: [
      "Choose one coordinate of the stream at c just before block 4. Average it over all 96 ways to write each quotient x. Arrange the resulting numbers in a table H with one row per x and one column per c. If the coordinate just adds a signal for x to one for c, what should you get by subtracting its row and column means?",
      "You have subtracted the overall mean twice. Add it back once. What remains is the interaction I, the part specific to a pair. For example, if a cell is 9, its row mean 6, its column mean 5 and the overall mean 2, the interaction is 9 − 6 − 5 + 2 = 0.",
    ],
    equation: "I(x, c) = H(x, c) − row mean(x) − column mean(c) + overall mean",
    closingParagraphs: [
      "Now try “Remove the table” in Figure 5. We subtracted I in every coordinate before block 4, recomputing it every 100 updates while all the weights trained. We treated the subtraction as fixed in the backward pass. This uses the true quotient and all input triples to construct the intervention. The part of the state that still varies with the denominator stays in place.",
      "With the subtraction, the wait for 50% on hidden sums fell from 12,000–28,000 updates to 1,000–1,750 in six runs. Turn the subtraction off for evaluation and the same runs passed 50% after 1,750–3,250 updates. By 10,000 they got 98.3–99.8% unaided. Redrawing block 4 while leaving the table alone got only one of six past halfway within 6,000 updates. Adding noise to the table sometimes helped too.",
      "Perhaps a growing clock helps only by taking work away from the table in the loss. We held the clock near its initial size in the network and subtracted its contribution from the scores used for the loss. After 12,000 updates we released the constraint and measured how much sooner the model reached 10% on hidden sums. On five seeds it had gained, on average, half of those 12,000 updates. Progress survived even when the loss could not see the clock directly.",
    ],
    sources: [basisChange, track("feedback-loop", "Separating the clock in the network from the clock seen by the loss")],
  },
];

/** One row per frozen model and multiplier. Counts from the broad rotation
 * and the separate eight-frequency corrections in tracks/composition.md.
 */
const recovery = [
  { seed: 3, multiplier: 2, moved: 74496, waves: 69239, characters: 0, shuffled: 776 },
  { seed: 3, multiplier: 5, moved: 74496, waves: 73198, characters: 0, shuffled: 837 },
  { seed: 4, multiplier: 2, moved: 74494, waves: 74496, characters: 158, shuffled: 794 },
  { seed: 4, multiplier: 5, moved: 74496, waves: 74496, characters: 4001, shuffled: 1161 },
] as const;

export const mechanismExperiments: Article["sections"] = [
  {
    title: "How can a few characters turn into a wave?",
    jump: { anchor: "mechanism", label: "Inside the change of basis" },
    paragraphs: [
      "Figure 1 gives us a puzzle. A single additive wave needs every character in a linear expansion. A unit in the third feed-forward layer often reads only about six character pairs. Where could the other frequencies come from?",
      "Try squaring the sum of two arrows. Besides their squares you get twice their product. For characters the product χⱼ(x)χₖ(x) is χⱼ₊ₖ(x), a new frequency. SiLU is more complicated than a square, but bending a mixture of frequencies gives it new ones. The next matrix can add the contributions of many units, reinforcing some frequencies and canceling others.",
      "We measured this at c in 23 models where the quotient at b was concentrated in characters. To cover 90% of the dependence on x, a typical unit in feed-forward layer 3 took six character pairs before SiLU and 22 after it. Six is a median. The input counts ranged from 3 to 27. Keeping each unit’s six strongest characters retained a median 82% of its measured contribution to the downstream waves. Keeping three retained 38%.",
      "The final layer has a different job. Let θ be the angle 2πm/97 for frequency m. Suppose a unit adds cos(θx) and cos(θc). Squaring gives a cross term 2 cos(θx) cos(θc). The addition formula splits it into a wave of the sum and a wave of the difference.",
    ],
    equation: "2 cos(θx) cos(θc) = cos(θ(x + c)) + cos(θ(x − c))",
    closingParagraphs: [
      "Keep the sum term, put back the phases of the units and combine their writes with the candidate’s output row. How close does this approximation get to the actual scores? We measured the input waves and fitted a quadratic to each unit’s response. The predicted scores used no fit to the output scores.",
      "After centering each triple’s scores, subtract the squared prediction error divided by the squared size of those scores from 1. In seven finished networks with a compact character representation, this gave 79–95%, with a median of 85%. In the other three it gave 35–52%. A useful approximation in one family misses much of what the other does.",
    ],
    sources: [basisChange, { label: "Following the quotient after each attention and feed-forward write", href: repository + "experiments/capri_milli_bases/README.md" }],
  },
  {
    title: "Which arrows does the answer actually use?",
    paragraphs: [
      "A clean signal can be a dead end. In three models, three to seven characters carried 90% of the quotient signal at b after block 3. Removing the entire measured signal there left every answer correct.",
      "At c after the final block, three long runs gave a different result. Their leading 9, 11 and 13 additive frequency pairs held 90% of the quotient signal. Removing those components left 0.5–1.5% of answers right. Keeping just those components of the quotient signal left every answer right. Rotate them as if x had grown by 37 and every answer grew by 37 modulo 97.",
      "Two separately written programs checked the interventions. Neither result identifies a unique set of necessary waves. In the second check even the leading four pairs alone kept 96–99.9% of the answers right.",
    ],
    sources: [
      { label: "Removing, keeping and rotating the quotient signal", href: repository + "experiments/capri_milli_remove_waves/README.md" },
      { label: "Independent implementation and the cases where two positions cover for each other", href: repository + "experiments/capri_milli_remove_waves_check/README.md" },
    ],
  },
  {
    title: "Can we undo a multiplication one attention layer later?",
    paragraphs: [
      "Back to 68 / 52 + 1. The quotient is 61. Suppose we change the internal characters as if the quotient had doubled. Twice 61 is 122, or 25 modulo 97. The answer should move from 62 to 26. What change to the additive waves would bring 62 back?",
      "Call the wave part of the state P(x). If the network carried the change forward, it should have added P(25) − P(61). Subtract that difference. The same correction should work for every shift c.",
      "We tried this on two previously studied checkpoints, s3 and s4, trained with decay 0.01 through update 441,047. These are separate runs from the initial ten without decay. For each quotient we fitted the states on 24 denominators, then tested on eight different ones. That gives 96 nonzero quotients × 8 denominators × 97 shifts = 74,496 test triples. Both models started with every answer correct.",
      "At the end of block 3 we turned the characters carrying 99% of the measured quotient signal at b and c together. We multiplied the quotient by 2 or 5. After attention in block 4, before the last feed-forward layer, we applied the correction at c. Using enough waves to capture 90% of the clean mean took 40 frequency pairs in s3 and 29 in s4. It restored every answer. Could eight pairs do it?",
    ],
    table: {
      caption: "Each row reuses 74,496 triples. The first count is the predicted new answer after the rotation. The last three count original answers recovered by alternative corrections using eight frequency pairs.",
      headings: ["Run", "Multiply x by", "Moved as predicted", "Waves", "Characters at equal energy", "Waves shuffled across x"],
      rows: recovery.map(result => [
        "s" + result.seed, String(result.multiplier), int(result.moved), int(result.waves), int(result.characters), int(result.shuffled),
      ]),
    },
    closingParagraphs: [
      "Take the hardest case for the waves. In s3 after doubling, eight pairs restored 69,239 / 74,496 = 92.94%. The best of the character controls restored 4,001 / 74,496 = 5.37%. We chose each basis’s leading pairs on the clean fit, then rescaled the character correction to match the total squared length of the wave correction. Shuffling which quotient received which wave correction preserved that length too.",
      "This gives a specific prediction about how the earlier change reaches c. We supplied the true quotient to both corrections. The eight-pair comparison followed the broad test, and we chose two models already known to respond to rotations. The experiment leaves open whether other models carry the same signal through the same positions.",
    ],
    sources: [composition, { label: "Implementation of the two interventions and the matched controls", href: repository + "experiments/capri_milli_mixed/src/why/basis_change/compensation.rs" }],
  },
  {
    title: "What if both pairs are new?",
    jump: { anchor: "composition", label: "Two unseen operations at once" },
    paragraphs: [
      "Here is the stricter test promised by seed 122. For the quotient 61, imagine hiding denominator 52 and shift 1. That excludes every occurrence of 68 / 52 and every way of asking 61 + 1. The triple (68, 52, 1) now needs both operations to generalize.",
      "For every nonzero quotient, choose five of the 96 denominators and independently five of the 97 shifts. The overlap has 96 × 5 × 5 = 2,400 triples. Hiding only the division gives 96 × 5 × 92 = 44,160. Hiding only the addition gives 96 × 91 × 5 = 43,680. We drew 451,632 training triples from what remained, checking that every intended familiar pair occurred. We scored held-out zeros separately.",
      "Seed 200 trained with peak rate 0.01 and decay 0.01. At update 40,000 it answered 341,088 of 357,281 ordinary test triples correctly, or 95.47%. On the overlap it answered three. Would you expect more training to help both operations at once?",
    ],
    table: {
      caption: "Seed 200 on the original task. We checked for the first 90% every 250 updates on fixed samples of 16,384 or the entire overlap. The other columns use every example in each group.",
      headings: ["Pairs hidden", "Correct at 40,000", "First 90%", "Correct at 441,047", "Total"],
      rows: [
        ["Neither", "341,088", "39,500", "357,280", "357,281"],
        ["Division only", "37,328", "47,750", "44,160", "44,160"],
        ["Addition only", "56", "112,250", "43,679", "43,680"],
        ["Both", "3", "115,000", "2,400", "2,400"],
      ],
    },
    closingParagraphs: [
      "Unseen divisions crossed first. Unseen sums took another 64,500 updates. The overlap followed 2,750 updates later. Between updates 144,000 and 300,000 all 625 checks of the overlap reached 99%, and 45 were perfect. We picked that interval after seeing the curve. All 625 observations belong to one run.",
      "At the endpoint the model also got all 451,632 training triples and all 4,111 held-out zeros correct. Two errors remain in the entire table of 903,264 triples. Our advance prediction asks for at least 99% on the overlap in 24 of 32 seeds. This is the first completed original run.",
    ],
    sources: [composition, { label: "How the four disjoint tests are constructed", href: repository + "experiments/capri_milli_mixed/src/why/composition/split.rs" }],
  },
  {
    title: "Can renaming the quotient speed up learning?",
    paragraphs: [
      "Give each nonzero quotient a name one greater than its base-five discrete logarithm. Keep zero’s name at zero. For instance, 5⁶⁰ is 33 modulo 97, so the new name of 33 is 61. To keep the target 61 + 1 = 62 with denominator 52, the numerator becomes 33 × 52 = 1,716, or 67 modulo 97. We can now compare (68, 52, 1) on the original task with (67, 52, 1) on the renamed task.",
      "We did that for every example. Each batch keeps its denominators, shifts and targets in the same order. Only the numerator changes to realize each name. In the new task an additive wave of the name turns almost like a character, with 97 notches instead of 96. To break that alignment gradually we permuted subsets of 24, 48, 72 or 96 names. The subsets are nested and a permutation can leave a name in place.",
      "Try “Addition only” and “Division only” in Figure 6. Watch the row with 24 names shuffled. Which operation would you say the network has learned?",
    ],
    twoBases: "composition",
    closingParagraphs: [
      "With 24 names shuffled, the network got 92.26% on unseen additions and 26.65% on unseen divisions. Where the name actually changed, 10,742 of the 11,040 division-only tests were wrong. In 3,567 of those errors, or 33.2%, it gave the answer from before the shuffle. That leaves 7,175 errors unexplained by the old name.",
      "An earlier experiment asked a related question with only sums hidden. All six logarithmic runs met the early criterion for learning addition by a rule, against zero of six random permutations and six of 42 ordinary runs. That experiment used the logarithm itself, reserving 96 for zero. It supplies evidence about the order of learning. Only the new split tests both unseen operations together from the start.",
    ],
    sources: [
      composition,
      track("symmetry", "The earlier logarithmic names and random permutations with only sums hidden"),
      { label: "Scoring saved weights and counting answers from before the shuffle", href: repository + "experiments/capri_milli_mixed/src/why/composition.rs" },
    ],
  },
  {
    title: "Can spectral entropy predict how long learning takes?",
    jump: { anchor: "spectral-entropy", label: "Spectral entropy and learning time" },
    paragraphs: [
      "The logarithmic names reached 90% on the 2,400 cases with both pairs hidden after 11,250 updates. The original names took 115,000. Shuffling 24 names took 84,500 updates and shuffling 48 took 88,250. Where would you put a shuffle of 72 names? Figure 1 suggests a way to guess using only the arithmetic of the task.",
      "Take one additive wave of the quotient’s name. Write that wave as a sum of characters of the original quotient over its 96 nonzero values. Square the magnitude of each coefficient to get its share of the power. These 96 shares add to one. If a single character carries everything, the spread is zero. Two equal shares give ln 2. Splitting the power equally among all 96 gives ln 96, about 4.56.",
      "We can measure this spread with spectral entropy. For each positive share pₖ, multiply it by the natural logarithm of its reciprocal. Add the results to get the entropy H of one wave, in units called nats. We average H over one wave from each of the 48 conjugate pairs. This gives us a way to estimate the difficulty of changing bases before training. It captures the spread of a linear expansion. A nonlinear network can also mix frequencies, as we saw in block 3.",
    ],
    equation: "H = ∑ₖ pₖ ln(1/pₖ)",
    twoBases: "entropy",
    closingParagraphs: [
      "Read the four brown dots first. The more widely the wave spreads, the longer the wait. Following that pattern, the shuffle of 72 should fall between 88,250 and 115,000 updates. Now look at the green dot for that run. At 4.0957 nats, it reached 2,183 of 2,400 correct at update 52,500. It beat the shuffle of 48 by 35,750 updates.",
      "Figure 6 gives a clue. At 40,000 updates, the shuffle of 72 already got 93.18% on new divisions, compared with 25.25% for the shuffle of 48. On new sums both were below 1%. The two networks were at different stages of learning division even though both still failed almost every double holdout.",
      "Try the second button. The logarithmic run scored 2,348 of 2,400 at update 11,250 but fell to 1,887 at 29,250. From 29,500 through 120,000 it stayed at or above 90% at every check. The ratio between the original and the logarithm drops from 10.2 to 3.9. We chose this second check after seeing the curves.",
      "These are the first five tasks on seed 200 with 120,000 updates available. At this snapshot the shuffle of 96 had reached only 40,000 updates, with 5 of 2,400 correct. The first four tasks to finish the full schedule, the original and the shuffles of 0, 24 and 48, all got 2,400 of 2,400 at update 441,047. Renaming changes the function being learned, so the timing difference cannot tell us how many updates the original network spent changing basis.",
    ],
    sources: [
      composition,
      { label: "Computing the character powers and their entropy", href: repository + "experiments/capri_milli_mixed/src/why/composition/split.rs" },
    ],
  },
  {
    title: "What does the order of the dots leave out?",
    paragraphs: [
      "Move the first dot from 11,250 to 29,500 again. The gap shrinks by 18,250 updates, yet the order stays the same. Read the dots from left to right and rank their times from fastest to slowest. You get 1, 3, 4, 2, 5 either way. Spearman’s rank correlation fell from 1 for the four brown dots to 0.70 for all five, and it stays at 0.70 when you move that dot.",
      "What if we keep the distances too? Try “Show all 25 pairings” in Figure 7. At each of the five entropies we mark every one of the five times. This grid shows what we would get by picking an entropy and a time independently. How different is that grid from the five actual pairs?",
      "Give nearby dots a similarity close to one and distant dots a similarity close to zero. We use a Gaussian curve on each axis and multiply the two similarities. Add the average similarity within each plot, including self-pairs, then subtract twice the average across plots. The result is the squared maximum mean discrepancy, or MMD².",
      "To put the axes on comparable scales, take the ten pairwise distances on each axis and use the middle two averaged together as the width. That gives 1.5191 nats and 38,500 updates for the first crossing, or 33,875 for the sustained crossing. How unusual is the observed score among the 5 × 4 × 3 × 2 × 1 = 120 ways to assign times to entropies?",
    ],
    table: {
      caption: "For each choice of widths, count assignments with MMD² at least as large as the observed score. The 120 assignments include the one we observed.",
      headings: ["Widths", "First 90% MMD²", "Count", "Sustained 90% MMD²", "Count"],
      rows: [
        ["Half", "0.09213", "41 of 120", "0.08732", "51 of 120"],
        ["Median", medianDiscrepancy.first.score, medianDiscrepancy.first.count, medianDiscrepancy.sustained.score, medianDiscrepancy.sustained.count],
        ["Double", "0.01252", "15 of 120", "0.00972", "23 of 120"],
      ],
    },
    closingParagraphs: [
      "Look at the middle row. Moving that first dot and recalculating the time width changes the count from 28 to 44. Look down either count column to see how much the choice of width matters. Turning the plot upside down would preserve every distance, so MMD² alone cannot tell us whether a wider spread tends to mean a longer wait.",
      "We added this comparison after seeing the curves. The five tasks share a seed and matched batches, and the shuffles use nested sets of names. We have no reason to assume that all assignments are equally likely. These counts describe the plot. They give us no p-value.",
      "Our prediction before training concerned unseen additions alone. We asked whether the rank correlation would be positive across the five logarithmic variants in at least three of four seeds. Figure 7 includes the original task and requires both operations to generalize. Will the shuffle of 72 still beat the shuffle of 48 when we change the seed?",
    ],
    sources: [
      composition,
      { label: "Rust calculation of both crossing times and all 120 assignments", href: repository + "experiments/capri_milli_convergence/composition_dependence.rs" },
      { label: "Gretton et al., A Kernel Two-Sample Test, section 2", href: "https://jmlr.org/papers/v13/gretton12a.html" },
      { label: "Freidling et al., comparing a joint distribution with the product of its marginals (HSIC, Definition 18)", href: "https://proceedings.mlr.press/v139/freidling21a/freidling21a-supp.pdf#page=2" },
    ],
  },
];

export const limitsOfTheEvidence: Article["sections"] = [
  {
    title: "Do the characters predict which waves will win?",
    paragraphs: [
      "Figure 1 says each nontrivial character overlaps every nonconstant wave equally in magnitude. But a real unit combines a character with its conjugate. Two arrows of equal length can reinforce each other or cancel. The phases still matter.",
      "Take the frequency pairs that each carry at least 5% of the power of a clock’s shape. For each character χ in a unit at b, evaluate χ at those frequencies, square each complex value, then take the length of their average. A value near one means the arrows agree after squaring. Weight these numbers by the unit’s character powers. Average over the 384 feed-forward units of blocks 1–3, weighting each by its contribution to the variance. How does the model’s own clock rank against 28 others?",
      "Across ten finished models, the mean rank of the matching clock was 0.75 on a scale from 0 to 1, with 0.50 expected by chance. Even at update 40,000, in 16 other runs still below 2% on hidden sums, the later clock ranked 0.68 on average. There was information about the eventual waves well before the sums came right.",
      "A more specific prediction failed. Pairing a character with its product by the square character ranked only 0.52 against random pairings of the same parity in the ten finished models. The association for individual characters does not say which side chooses the other. One way to find out is to plant the frequencies on one side and measure the response on the other.",
    ],
    sources: [
      track("units-and-waves", "The phase calculation, its replication and the failed pairing prediction"),
      track("clock-waves", "Wave preferences and the experiment that relabels each denominator by its inverse"),
      composition,
    ],
  },
  {
    title: "How much of this depends on the training recipe?",
    paragraphs: [
      "A short warmup looked like a possible explanation for the runs that never started learning. With 500 sums hidden, all five runs tested with a 1,000-update warmup left the plateau. At a warmup of 60,000, all six tested runs first learned individual training triples. They were still on the plateau when observation stopped, between 20,000 and 60,000 updates.",
      "Larger batches can also change what gets memorized. With 8,192 triples per update instead of 2,048, four of four runs learned training triples while remaining near chance on held-out ones at 40,000. Quadrupling decay as well brought all four off the plateau between 4,250 and 5,250 updates. Changing the batch also changes how often decay is applied per example.",
      "What about four blocks? We traded depth for width at essentially the same parameter count, about 405,660. We gave both shapes 40,000 ordinary updates followed by 30,000 with decay off and twice the relative step size. Four of five two-block models with 512 feed-forward units reached 10% on hidden sums, then finished at 93–99%. Two of five four-block models with 128 units reached 10% in this window. A two-block network can learn the task. Five seeds per shape leave the relative success rates uncertain.",
    ],
    sources: [
      track("warmup", "Warmup length and the information in missing pairs"),
      track("batch-noise", "Batch size and joint changes of batch size and decay"),
      track("depth", "Width, depth and the two-stage schedule"),
    ],
  },
  {
    title: "Is a clock cheaper than a table?",
    jump: { anchor: "proofs", label: "What Lean proves" },
    paragraphs: [
      "Suppose you know the last training loss before a switch. Can you guess which seed will switch first? Within each of 19 seeds the settled clock had lower training loss than the preceding table. The median ratio of table loss to clock loss was 8.5. Yet in only a quarter of the comparable pairs of seeds did the table with higher loss switch sooner. Training loss and the size of the weights are different quantities.",
      "To ask a precise question about size, give a simpler network the quotient x directly. Each unit multiplies a function of x, a function of c and a function of the candidate q. Sum the products for a score. Require the correct candidate to lead every rival by at least 1 on each seen pair. How small can the weights be?",
      "One measure adds the squares of all the weights. Another multiplies the three factor norms in each unit and sums those products. Rescaling one factor up and another down by the same amount preserves each product. The sum of squares can change. The choice matters.",
    ],
    table: {
      caption: "Results proved in Lean for product layers. Each row specifies what the layer has to accomplish and how size is measured.",
      headings: ["Assumptions", "Measure", "What follows"],
      rows: [
        ["Complex weights, every pair seen", "Sum of squares", "An additive clock attains the minimum."],
        ["Complex weights, ten recorded splits modulo 97", "Sum of products of norms", "A clock is optimal. Even a tie at a hidden pair costs more."],
        ["One whole row of sums missing", "Sum of squares", "Every minimum gives every candidate zero on that row."],
        ["Real weights modulo 7, only (0, 0) hidden", "Sum of squares", "A layer costing about 49.55 beats every real clock, which costs at least 49.66 to two decimals."],
      ],
    },
    closingParagraphs: [
      "What does that cheaper layer predict for 0 + 0? Every wrong answer beats zero. It leads by at least 1 on the other 48 pairs. The counterexample rules out a general guarantee from weight decay alone. The minimum sum of squares with real weights on our recorded splits modulo 97 remains open.",
      "There is a further distinction between cost and training. A second simplified model can represent both orders of learning by giving one operation a table and the other separate factors. With complex weights, squared error on all questions and decay up to 100, either route alone can attain the same minimum loss. The striking 30 to 2 split in the transformer needs an explanation beyond that equality.",
    ],
    sources: [
      track("solution-price", "Comparing loss before and after the switch"),
      { label: "Lean proofs for the recorded splits under the product measure", href: repository + "src/Transformer/TwoBases/TablePrice.lean" },
      { label: "Lean proofs for squared weights and the counterexample modulo 7", href: repository + "src/Transformer/TwoBases/LeadsByDecay.lean" },
      { label: "Lean model of the two orders of learning", href: repository + "src/Transformer/TwoBases/TwoRoads.lean" },
    ],
  },
  {
    title: "When does a good approximation guarantee every answer?",
    jump: { anchor: "cooldown", label: "The last mistakes" },
    paragraphs: [
      "Imagine a clock whose correct candidate leads the runner-up by 15. An extra term can lower the correct score by 6 and raise a rival by 6. The lead is still at least 3. This is the idea behind a simple sufficient condition in Lean. If the gap exceeds twice the largest absolute residual, every answer is right.",
      "We can do better by measuring the largest advantage the residual gives any rival over the correct answer on the same triple. In a separate long Capri-Milli v3 run, this quantity was 11.7 at update 437,000, below the clock’s gap of 15.0. At 438,000 it was 15.8, then at 439,000 it was 14.8. All the answers stayed correct. A rival gaining 15.8 may have started more than 15.8 behind.",
      "Why do the last mistakes disappear at the end of training? In ten four-block runs we restarted at update 400,000, gave every branch the same 300 updates to rebuild optimizer moments, then ran 1,000 updates at three rates on matching batches. Every 50 updates we counted mistakes on 41,058 training examples per seed.",
    ],
    table: {
      caption: "Mistakes summed across ten seeds. Each check covers 410,580 training examples. The final column averages the last ten checks. The full-rate count at 50 updates was omitted from the experiment’s table.",
      headings: ["Rate after the common start", "Mistakes after 50 updates", "Mean over the last ten checks"],
      rows: [
        ["0.0099", "—", "1,281.2"],
        ["One tenth", "48", "2.0"],
        ["One hundredth", "404", "0.6"],
      ],
    },
    closingParagraphs: [
      "The smallest rate left more errors after 50 steps and fewer by the end. This tests the rate on seen examples, separately from the earlier discovery of a rule for unseen sums.",
      "Can a proof follow the optimizer all the way? In a simpler two-layer network of products, the sufficient test for a safe step covered at most three of 4,096 steps at a peak rate of 0.01. Most steps pointed downhill to first order but were too long for the bound. The convergence of the actual transformer under AdamW remains open.",
    ],
    sources: [
      { label: "Lean proof of the factor of two in the clock condition", href: repository + "src/Transformer/TwoBases/ConditionClock.lean" },
      { label: "The clock gap and the residual on Capri-Milli v3", href: repository + "experiments/capri_milli_conditions/README.md" },
      track("cooldown", "The ten matched restarts and the counts at each rate"),
      track("joint-layers", "Training the two product layers used in the optimizer study"),
      track("optimizer-steps", "Which measured AdamW steps meet the sufficient condition"),
    ],
  },
];
