import type { Article } from "./articles.ts";
import { aim, bounds, clearedByPass, divisions, fullRuns, hidden, learnedAt, pairRun, pairsPass, past, slowReports, stopped, stoppedAimed, stoppedBlind, unrelatedRms } from "./capri-milli-v3-facts.ts";
import { accuracy, divisionRuns, lookupRun, reach, runsWith, testAt, v3Runs } from "./capri-milli-v3-runs.ts";
import type { LookupRun } from "./capri-milli-v3-runs.ts";
import source from "../../../capri_milli_v3/capri_milli_v3.cu?raw";
import program from "../../../capri_milli_v3/capri_milli_v3.cu?url&no-inline";
import readme from "../../../capri_milli_v3/README.md?url&no-inline";

/** The lines of the program from the one that starts with `first` to the last before the one that starts with `after`. */
function excerpt(first: string, after: string) {
  const lines = source.split("\n");
  const from = lines.findIndex((line) => line.startsWith(first));
  const to = lines.findIndex((line, index) => index > from && line.startsWith(after));
  if (from < 0 || to < 0) throw new Error(`capri_milli_v3.cu has no piece from ${JSON.stringify(first)} to ${JSON.stringify(after)}`);
  const text = lines.slice(from, to).join("\n").trimEnd();
  return { label: `capri_milli_v3.cu, lines ${from + 1}–${from + text.split("\n").length}`, text };
}

const loop = excerpt("  void run_passes(", "  /** The gradient of every parameter");

const words = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
const word = (count: number) => words[count] ?? String(count);
const int = (value: number) => value.toLocaleString("en-US");
const percent = (share: number, digits = 1) => `${(100 * share).toFixed(digits)}%`;
const list = (values: readonly (number | string)[]) => `${values.slice(0, -1).join(", ")} and ${values[values.length - 1]}`;
const atLeast = (shares: readonly number[]) => `at least ${Math.floor(100 * Math.min(...shares))}%`;
const atMost = (shares: readonly number[]) => `at most ${Math.ceil(100 * Math.max(...shares))}%`;
const range = (values: readonly number[]) => {
  const [least, most] = bounds(values);
  return least === most ? String(least) : `${least} to ${most}`;
};

const seeds = v3Runs;
const [seed0, seed1, seed2, seed3, seed4] = seeds;
/** The share of right answers of one length at one number of passes. */
const right = (run: LookupRun, hops: number, passes: number) => testAt(run, passes).right[hops - 1] / testAt(run, passes).asked;
const reachAt = (passes: number) => (run: LookupRun) => reach(testAt(run, passes));
const complete = seeds.filter((run) => reachAt(5)(run) === 10);
const leastOfComplete = Math.floor(1000 * Math.min(...complete.flatMap((run) => testAt(run, 5).right.map((count) => count / testAt(run, 5).asked)))) / 10;
const waited = (run: LookupRun) => learnedAt(run, 5)! - learnedAt(run, 4)!;
const slowTens = (run: LookupRun) => range(slowReports(run).map((report) => report[5]));
const rms = (run: LookupRun, passes: number, pass: number) => testAt(run, passes).rms[pass];
const rmsRange = (passes: number, pass: number) => bounds(seeds.map((run) => rms(run, passes, pass))).map((value) => value.toFixed(2)).join(" to ");
const squareRange = (passes: number, pass: number) => bounds(seeds.map((run) => rms(run, passes, pass) ** 2)).map((value) => value.toFixed(2)).join(" to ");
/** Of the attention that block 1 pays at five passes along a name's own chain, the most to any one row, on average over the names. */
const firstBlockAhead = (run: LookupRun) => Math.max(...run.traces["5"].ahead.filter((_, visit) => visit % 2 === 0).flat());
const secondBlockNext = (run: LookupRun) => run.traces["5"].ahead.filter((_, visit) => visit % 2 === 1).map((shares) => shares[0]);

const early = { both: lookupRun("anywhere-answer-L2"), order: lookupRun("anywhere-source-L2"), starts: lookupRun("shuffled-answer-L2") };
const lossRange = (run: LookupRun) => bounds(run.trainLoss).map((loss) => loss.toFixed(2)).join(" to ");
const guess = Math.log(5);

const activations = [
  { name: "bounded-silu", text: "Bounded SiLU", formula: "c · tanh(x/c) · σ(x), c = 6.0767…" },
  { name: "silu", text: "SiLU", formula: "x · σ(x)" },
  { name: "gated-6", text: "Gated, tighter", formula: "96 · tanh(g/6) · tanh(u/16) · σ(g)" },
  { name: "gated", text: "Gated", formula: "256 · tanh(g/16) · tanh(u/16) · σ(g)" },
  { name: "squared", text: "Squared", formula: "256 · max(0, tanh(x/16))²" },
  { name: "tied-swiglu", text: "Tied SwiGLU", formula: "x² · σ(x)" },
  { name: "capped-tied-swiglu", text: "Capped tied SwiGLU", formula: "(16 · tanh(x/16))² · σ(x)" },
] as const;
const mean = (runs: readonly LookupRun[]) => runs.reduce((sum, run) => sum + accuracy(testAt(run, 5)), 0) / runs.length;
const heldOut = (share: number) => (share > 0.9999 || share < 0.99 ? percent(share, share > 0.99 ? 3 : 1) : percent(share, 2));
const activationRows = activations.map(({ name, text, formula }) => {
  const runs = runsWith(name);
  const chains = runs.length === 5 ? runs.map(reachAt(5)).join(", ") : `${reachAt(5)(runs[0])} (seed ${runs[0].seed} only)`;
  return [text, formula, chains, runs.length === 5 ? percent(mean(runs)) : "—", heldOut(divisions(name, 0.003)[0].held)];
});
const fast = divisionRuns.filter((run) => run.rate === 0.01);
const fastSolved = fast.filter((run) => run.held > 0.99);
const pairsShort = [pairRun(0, 100000), pairRun(1, 100000)];
const pairsLong = pairRun(0, 441047);
const pairsWrong = Math.round((1 - pairsLong.hidden) * pairsLong.hiddenTriples);
const share = (value: number) => (value === 1 ? "100%" : percent(value, 2));
const pairRows = [
  ...pairsLong.path.filter(([update]) => [40000, 100000, 160000, 180000, 200000, 300000].includes(update)),
  [pairsLong.updates, pairsLong.held, pairsLong.hidden] as const,
].map(([update, held, unseen]) => [int(update), share(held), share(unseen)]);
const silu = runsWith("silu");
const squared = runsWith("squared");
const stoppedOf = (runs: readonly LookupRun[]) => runs.filter((run) => reachAt(5)(run) === 4).length;

const code = { label: "capri_milli_v3.cu, the whole program", href: program };
const notes = { label: "Capri-Milli v3 README: the runs, the checks and the commands", href: readme };
const benchmark = { label: "Think Fast, § D.25: N-Hop Lookup", href: "https://arxiv.org/html/2606.07157v4" };

export const capriMilliV3: Article = {
  id: "capri-milli-v3",
  title: "Capri-Milli v3 runs two blocks five times and can follow ten lookups (WIP)",
  lead: "A chain of lookups needs one step after another, and a transformer of two blocks has few steps to give. So we run the same two blocks again and again, with no new parameters. Some models then follow ten lookups in a row. Half of them stop at four, always at four, and the reason can be read off the passes.",
  topic: "experiments",
  createdAt: "2026-12-20T09:16:00Z",
  updatedAt: "2026-12-20T12:30:57Z",
  minutes: 19,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        `Capri-Milli v3 is Capri-Milli v2 with its two blocks run several times in a row on the same weights: ${int(seed0.parameters)} parameters, however often they run. We trained it at one to five runs, or passes, on N-Hop Lookup, where every step of a chain needs the result of the step before, and the model must answer at once with one of five letters.`,
        `At five passes, ${word(complete.length)} of five seeds answer chains of every length from one to ten lookups at least ${leastOfComplete}% of the time. Two more follow chains of up to ${reachAt(5)(seed1)}. The last one stops at ${reachAt(5)(seed4)}, and guesses beyond.`,
        `Four is not where the model breaks. It is where a slow method runs out of passes: a model that clears one table per pass can follow R − 1 lookups in R passes, so four in five. Counting the other activations and settings we tried, ${stopped.length} of ${fullRuns.length} runs end exactly there. The other ${past.length} get further, and all of them have an attention head aimed at the next row of the chain. Of the ${stopped.length} that stopped, ${word(stoppedAimed.length)} do.`,
        `We also tried v3's activation, SiLU with a ceiling, on (a / b + c) mod 97, without the loop. After 100,000 updates seed 0 answers ${percent(pairsShort[0].held, 2)} of the ordinary held-out questions and ${percent(pairsShort[0].hidden, 0)} of those whose a / b and c it never met together. Trained for ${int(pairsLong.updates)} updates, it answers ${pairsWrong === 0 ? "every one" : percent(pairsLong.hidden, 2)} of these too. That is one seed.`,
        "Two limits matter most. We have not trained the same blocks without the loop on N-Hop Lookup, so we cannot say how much of the score the loop earns. And our version of N-Hop Lookup is easier than the benchmark's, because the options are printed first.",
      ],
      sources: [code, notes],
    },
    {
      title: "Can you answer without writing anything down?",
      paragraphs: [
        "Here are two tables and five lettered options. Start from Tom, look him up in table 1, look up what you find in table 2, and find the letter of what you find there. Before reading on, do it in your head.",
      ],
      listing: {
        label: "A question of two hops",
        text: [
          "Options:  Orrin C   Dorn E   Vesk A   Tarn D   Malk B",
          "Table 2:  Sage → Orrin   Teal → Vesk   Plum → Dorn   Ecru → Malk   Mauve → Tarn",
          "Table 1:  Eve → Plum   Tom → Sage   Ivy → Mauve   Zoe → Ecru   Gus → Teal",
          "",
          "Tom?",
        ].join("\n"),
      },
      closingParagraphs: [
        "Tom, Sage, Orrin: the letter is C. Each step is small, and no step can be skipped, because the name you look up second is the result of the first lookup. With ten tables there are ten such steps in a row.",
        "This is N-Hop Lookup, a question from the Think Fast benchmark. A model that may write its steps down has an easy time: it copies out one name after another. Here it may not. It reads the window once and must give one of five letters straight away, so every step has to happen inside the network. A guess is right one time in five, 20%.",
        "Capri-Milli v2 stopped early on a question of this kind. With three blocks it learned to follow one link and, in 30,000 updates, never two. Its tables were printed in another order and its answers were names instead of letters, so that result and the ones below are not a contest. But the puzzle is the same: what does it take to get from one link to ten?",
      ],
      relatedArticle: "capri-milli-v2",
      sources: [benchmark],
    },
    {
      title: "What if the blocks run again?",
      paragraphs: [
        "A transformer of two blocks reads its window, works on it twice, and answers. Whatever needs more steps in a row than the blocks can take is out of reach. The usual remedy is more blocks, each with parameters of its own.",
        "But look at the question again. Every step of the chain is the same step: find this name, read what stands next to it. So why learn it ten times? Capri-Milli v3 keeps two blocks and runs them R times over: block 1, block 2, block 1, block 2, and so on. One run through both blocks is called a pass, and one run of one block a visit. The weights are the same in every pass, so five passes cost about five times the work and not one parameter more.",
        "One thing has to change with R. Every visit makes two writes into the residual stream, the running vector that each token carries from block to block: one write from attention and one from the feed-forward layer. Each write is RMS-normalized, which makes its mean square 1, and then multiplied by a scale γ. One pass makes 4 writes, five passes make 20. With the γ = 1/2 that suits one pass, twenty writes would add 20 · 1/4 = 5 to a stream that starts with a mean square of 1.",
        "So γ shrinks as the writes multiply: γ(R) = 1/√(2LR), one over the square root of the number of writes, with L = 2 blocks. Check it with numbers. At one pass there are 4 writes, γ = 1/2, and each adds γ² = 1/4: 1 in all. At five passes there are 20 writes and each adds 1/20: again 1 in all. This adding up holds if the writes point in unrelated directions. That is a hope, not a fact, and we will check it further down.",
        "In the code the whole idea is one line, block = visit % c.layers. The rest is what v2 does.",
      ],
      listing: loop,
      closingParagraphs: [
        "How many passes should training use? All of them. Every update draws R from 1, 2, 3, 4 and 5, each as likely, and scores the answer only after the last pass. The same weights must then work as a shallow network and as a deep one. After training we are free to choose R, even one that training never saw.",
      ],
      sources: [code],
    },
    {
      title: "Why do the answers come first?",
      paragraphs: [
        "You may have noticed something odd in the example: the lettered options stand at the top, and table 2 before table 1. The benchmark prints them the other way round, the tables in order and the options last.",
        "The order matters because attention here is causal: a token sees only what stands before it. With the options on top, the row Sage → Orrin can find that Orrin is C before anyone has asked anything. Then the row Tom → Sage can find that Sage already leads to C. The chain can be solved from its far end, table by table, for all five starting names at once, and the question only has to read the result.",
        "In the benchmark's order no row can see the options, so the question must walk the chain by itself, with everything left to do after it is asked. Our order makes the task easier, and the next section shows how much hung on it.",
      ],
    },
    {
      title: "What does it take to get training off the ground?",
      paragraphs: [
        "Training climbs a ladder. The first rung is zero hops: no table, and the starting name is itself among the options. When the model, at five passes, answers 90% of 512 fresh questions on its top rung, windows with one more table join in. From then on the number of tables in a training window is drawn evenly from all the rungs so far.",
        `The ladder alone was not enough. In one early run every training question started at the first table, as every test question does. The model learned the zero rung and nothing else: after ${int(early.starts.updates)} updates the loss stood at ${lossRange(early.starts)}, whatever the number of passes. That number can be read. Half of the windows had no table, and those the model answered, at a loss near zero. The other half had one table, and a pure guess among five letters costs ln 5 = ${guess.toFixed(2)}. Half of that is ${(guess / 2).toFixed(2)}. On one hop the model was not doing badly, it was guessing.`,
        "Before reading on, what would you change?",
        "Here is what worked. In a window with one table, no question could be answered with the skill the model already had, reading the letter next to a name. So we let a training question start at any table of the window, and also at the names the last table leads to, which stand among the options. In a one-table window half of the questions then need no lookup. They are old questions, asked in the presence of a table. The test still starts every question at the first table.",
        "Both things matter, where a question starts and where the options stand. Take away either one, and the model learned no lookup at all in the same number of updates:",
      ],
      table: {
        caption: `Table 1. Three runs on seed 0, ${int(early.both.updates)} updates each. Chains: the longest that is answered at least 90% of the time, along with every shorter one.`,
        headings: ["Options stand", "Training questions start", "Chains at five passes", "Right, all lengths", "Last training loss"],
        rows: [
          ["first", "at any table", `up to ${reachAt(5)(early.both)}`, percent(accuracy(testAt(early.both, 5))), lossRange(early.both)],
          ["last, as in the benchmark", "at any table", "none", percent(accuracy(testAt(early.order, 5))), lossRange(early.order)],
          ["first", "at the first table", "none", percent(accuracy(testAt(early.starts, 5))), lossRange(early.starts)],
        ],
      },
      closingParagraphs: [
        `The middle row tells the same story as before, with another number. Half of the windows have a table, and half of their questions need the lookup, so a quarter of all questions are guessed: ${guess.toFixed(2)} / 4 = ${(guess / 4).toFixed(2)}.`,
        "So the loop does not carry the model by itself. In the benchmark's order the very same loop stood still. Keep in mind that this is one seed, and that these early runs used v2's activation, SiLU, and a weight decay of 10⁻⁴. The fourth combination, with neither change, we stopped after 1,000 updates and do not count.",
      ],
    },
    {
      title: "How far does it get?",
      paragraphs: [
        `Now the real runs. Each takes 30,000 updates of 64 windows with ten questions each, eight to nine and a half minutes on a laptop's GeForce RTX 3050, at a peak learning rate of 10⁻³ and a weight decay of 10⁻². The feed-forward layer has a new activation, to which we come later. We trained five seeds, and then asked each ${int(testAt(seed0, 5).asked)} fresh questions of every length from 1 to 10, at 1, 2, 3, 5 and 10 passes.`,
      ],
      lookup: "accuracy",
      closingParagraphs: [
        `Start with seed 0 and read down. At one pass it guesses everywhere. At two passes it follows ${reachAt(2)(seed0)} hops, at three ${reachAt(3)(seed0)}, and at five passes all ten, with ${percent(right(seed0, 10, 5))} right at ten hops. The weights are the same in every row. The only difference is how often they run.`,
        `Now try the other seeds. Seed 2 also follows all ten. Seeds 1 and 3 follow ${reachAt(5)(seed1)}, just miss 90% at nine with ${percent(right(seed1, 9, 5))} and ${percent(right(seed3, 9, 5))}, and fall to ${percent(right(seed1, 10, 5), 0)} and ${percent(right(seed3, 10, 5), 0)} at ten. Seed 4 answers one to four hops without a single miss in ${int(4 * testAt(seed4, 5).asked)} questions, and guesses from five on: ${percent(accuracy(testAt(seed4, 5)))} in all, which is what four known lengths and six guessed ones make, (4 + 6 · 0.2) / 10 = 52%.`,
        `Before reading on, look at seed 4 once more, row by row. At 1, 2, 3 and 5 passes it follows chains of ${list([1, 2, 3, 5].map((passes) => reachAt(passes)(seed4)))} hops. What is this model doing?`,
      ],
    },
    {
      title: "Why exactly four?",
      paragraphs: [
        "It follows R − 1 lookups in R passes. Here is a method that does just that. Call a table cleared when the model knows the letter that each of its five names leads to. In the first pass, the names that the last table leads to find their letters among the options, and the last table is cleared. In the second pass, the table before it finds its names in the cleared one. Every pass clears one more table.",
        "Now count. The question can read its letter only when all N tables of its window are cleared, and reading it takes a step of its own, one pass more. So a chain of N lookups needs N + 1 passes, and R passes are enough for N = R − 1. With five passes that is four. On this account seed 4 does not fail at the fifth lookup. It runs out of time.",
        `Is seed 4 an exception? Beside the five seeds of v3 we have ${fullRuns.length - seeds.length} more runs with the same task, ladder and length of training: other activations, other weight decay, one at a higher rate. Of all ${fullRuns.length}, ${stopped.length} end with exactly the signature of seed 4, chains of 0, 1, 2 and 4 at 1, 2, 3 and 5 passes. The other ${past.length} follow six hops or more at five passes: no run ends at five, and none below four.`,
        `The others have a steeper slope. Seeds 1 and 3 follow ${list([1, 2, 3].map((passes) => reachAt(passes)(seed1)))} hops at 1, 2 and 3 passes, two more for each extra pass. Two more still for each of passes four and five would make nine, the length they just miss.`,
      ],
    },
    {
      title: "Can we watch the letters travel?",
      paragraphs: [
        "So far this is a story that fits the scores. Can we look inside?",
        "The order of the window makes it possible. If the tables really are cleared from the far end, then the name Sage in table 1 should carry the letter C long before the question is asked. So after every visit of a block we took each name that stands as a value in a table, and handed its vector to the model's own classifier: which of the five letters does this token say?",
      ],
      lookup: "wave",
      closingParagraphs: [
        `This is seed 4, and the staircase is the method just described: after passes 1 to 5 it has cleared ${list(clearedByPass(seed4, 5))} tables. Each step is one table high.`,
        `Choose seed 1, and the steps are two tables high: ${list(clearedByPass(seed1, 5))}. Seed 3 makes the same steps. Seed 0 speeds up on the way, ${clearedByPass(seed0, 5).slice(0, 4).join(", ")}, and so does seed 2, ${clearedByPass(seed2, 5).slice(0, 4).join(", ")}: both are done with all ten tables after four of the five passes. The slope of this staircase is the whole difference between ${percent(accuracy(testAt(seed4, 5)), 0)} and ${percent(accuracy(testAt(seed0, 5)), 2)}.`,
        `And the runs that ended like seed 4? All ${stopped.length} clear ${list(clearedByPass(seed4, 5))} tables after passes 1 to 5. Half of our models found the same slow method and stopped where it stops.`,
        `One caution. The classifier was trained only at the question. A white cell says that the letter is not written there in the form the classifier reads. It does not say that the model lacks it. ${word(hidden.length)[0].toUpperCase()}${word(hidden.length).slice(1)} runs show the difference: read this way they clear one table per pass like the slow ones, and yet they follow ${list(hidden.map(reachAt(5)))} hops at five passes.`,
      ],
    },
    {
      title: "What do the faster models have that the others lack?",
      paragraphs: [
        "A lookup is a job for attention: the name Sage in one table should attend to the row of Sage in the next. So for every name, every head and every visit we measured how much of the attention goes to the row one lookup ahead on the name's own chain, averaged over the names. For each model, read at five passes, we kept the largest of these numbers. A head that finds the right table but not the right row would score 20%, one row in five.",
        "We expected a spectrum. There is none:",
      ],
      table: {
        caption: `Table 2. All ${fullRuns.length} runs, by where they stop and by their best head on the next row. Chains as in Table 1.`,
        headings: ["Runs", "How many", "Attention to the next row", "Chains at five passes", "Chains at ten passes"],
        rows: [
          ["Stopped at four, no head aimed", String(stoppedBlind.length), atMost(stoppedBlind.map((run) => aim(run))), range(stoppedBlind.map(reachAt(5))), range(stoppedBlind.map(reachAt(10)))],
          ["Stopped at four, a head aimed", String(stoppedAimed.length), atLeast(stoppedAimed.map((run) => aim(run))), range(stoppedAimed.map(reachAt(5))), range(stoppedAimed.map(reachAt(10)))],
          ["Past four", String(past.length), atLeast(past.map((run) => aim(run))), range(past.map(reachAt(5))), range(past.map(reachAt(10)))],
        ],
      },
      closingParagraphs: [
        `Either a model has a head that puts nearly all its attention on the right row, or it has nothing of the kind. Every run that got past four has one. Of the ${stopped.length} that stopped, ${word(stoppedBlind.length)} clear one table per pass without one, by some other way of reading the tables, and ${word(stoppedAimed.length)} have the head and are slow all the same. So the head looks necessary for speed, and not sufficient. This is a count over ${fullRuns.length} runs, not an experiment: we have not cut the head out to see what breaks.`,
        `And it leaves a riddle. In seeds 1 and 3 the aimed head sits in block 2. It looks one row ahead, with ${percent(Math.min(...secondBlockNext(seed1), ...secondBlockNext(seed3)), 0)} of its attention or more at each of the five passes, and no head of block 1 pays more than ${percent(Math.max(firstBlockAhead(seed1), firstBlockAhead(seed3)), 0)} to any row ahead on the chain. One look ahead per pass should clear one table per pass. These models clear two. The second table must be cleared by some other road, and we have not found it.`,
      ],
    },
    {
      title: "How does a model get off the fourth rung?",
      paragraphs: [
        "Think about what the ladder does to a slow model. It learns four hops, and windows with five tables join the training. Training never runs more than five passes, and one table per pass cannot answer five hops in five passes. Getting better at the slow method will not help. To climb on, the model has to change its method.",
      ],
      lookup: "ladder",
      closingParagraphs: [
        `Seed 1 learned four hops at update ${int(learnedAt(seed1, 4)!)} and five at ${int(learnedAt(seed1, 5)!)}. Seed 3 took from ${int(learnedAt(seed3, 4)!)} to ${int(learnedAt(seed3, 5)!)}. For ${int(waited(seed1))} and ${int(waited(seed3))} updates they stood on the fourth rung, and every report in between, one per 1,000 updates, reads 0, 1, 2, 4: they were slow models then. Seeds 0 and 2 left the rung after ${int(waited(seed0))} and ${int(waited(seed2))} updates. Seed 4 reached it at ${int(learnedAt(seed4, 4)!)} and was still there at the end, ${int(seed4.updates - learnedAt(seed4, 4)!)} updates later.`,
        `Could we have told seeds 1 and 3 from seed 4 while all three were stuck? At five passes no, they scored alike. At ten passes yes. During their wait, seed 1 followed chains of ${slowTens(seed1)} hops at ten passes and seed 3 chains of ${slowTens(seed3)}, while seed 4 in the same state managed ${slowTens(seed4)}. The last column of Table 2 shows the same split at the end of training: stuck models with an aimed head make use of passes they never trained with, and stuck models without one do not. With three runs in one of the groups, take it as a lead and not a law.`,
        "So a flat stretch on this ladder need not be a dead end, and our cut at 30,000 updates is arbitrary. Some of the runs we count as stopped might have left later.",
      ],
      footnotes: [
        `The check and the test need not agree at the margin. Seed 1 passed the check for nine hops at update ${int(learnedAt(seed1, 9)!)}, on 512 questions, and in the test answers ${percent(right(seed1, 9, 5))} of ${int(testAt(seed1, 5).asked)} others. The reports along the way ask 128 questions of every length.`,
      ],
    },
    {
      title: "What happens at ten passes?",
      paragraphs: [
        `Training never ran the blocks more than five times. What do they do at ten? Seeds 0 and 2 keep all ten hops. Seed 1 gains: at ten hops it goes from ${percent(right(seed1, 10, 5), 0)} right to ${percent(right(seed1, 10, 10), 0)}. Seed 3 stays at chains of ${reachAt(10)(seed3)}, though its ten-hop score rises from ${percent(right(seed3, 10, 5), 0)} to ${percent(right(seed3, 10, 10), 0)}. Seed 4 loses: if its method just went on, ten passes would give nine hops, and it follows ${word(reachAt(10)(seed4))}.`,
        `Ten passes are not five passes and then five more, because γ depends on R. In a run of five passes a write is scaled by 1/√20 = ${(1 / Math.sqrt(20)).toFixed(3)}, in a run of ten by 1/√40 = ${(1 / Math.sqrt(40)).toFixed(3)}. Each pass says the same things more quietly, and gets less done: seed 0 has cleared ${clearedByPass(seed0, 5)[2]} tables after three passes of five, and ${clearedByPass(seed0, 10)[2]} after three passes of ten. Its ten passes still suffice, with room to spare.`,
      ],
    },
    {
      title: "Does the stream keep its size?",
      paragraphs: [
        "Back to the hope behind γ(R). If all writes were unrelated, the stream's mean square after pass p of R would be 1 + p/R, the starting 1 and 4 writes of 1/(4R) for each pass. The program measures the real one.",
      ],
      table: {
        caption: "Table 3. The root mean square of the residual stream over all tokens, least to greatest of the five seeds.",
        headings: ["", "If the writes were unrelated", "Measured"],
        rows: [
          ["Five passes, after the first", unrelatedRms(1, 5).toFixed(2), rmsRange(5, 1)],
          ["Five passes, at the end", unrelatedRms(5, 5).toFixed(2), rmsRange(5, 5)],
          ["Ten passes, after the first", unrelatedRms(1, 10).toFixed(2), rmsRange(10, 1)],
          ["Ten passes, at the end", unrelatedRms(10, 10).toFixed(2), rmsRange(10, 10)],
        ],
      },
      closingParagraphs: [
        `The hope fails, in both directions. The first pass makes the stream smaller: its mean square should go from 1 to 1.2 and goes to ${squareRange(5, 1)}, so the first writes point in good part against the stream they are added to. And at ten passes it ends larger than the estimate in every seed, so the later writes point along the stream more than strangers would.`,
        "The stream does stay within a factor of three of the size it starts with, at every number of passes we tried. But the sum that justified the scale does not describe the trained model. We have not tried another rule, so we cannot say what a better one would buy.",
      ],
    },
    {
      title: "Which activation, and does it matter?",
      paragraphs: [
        "In the feed-forward layer of v2 the activation is SiLU, x · σ(x), with σ the logistic function: near zero for negative x, close to x itself for large x. For v3 we tried six others. The one we kept is SiLU with a ceiling, f(x) = c · tanh(x/c) · σ(x). It is the program's default, with c = 6. For small x it is close to SiLU, and it never exceeds c.",
        "The runs in this note used c = 6.07676355567. We rounded it to 6 afterwards and have not trained with 6. The change is small: with u = x/c, the derivative of c · tanh(x/c) in c is tanh u − u/cosh² u, which lies between −1 and 1, and σ(x) is below 1, so f moves by less than 0.077 at every x. We also ran the five trained models of Figure 1 with 6 in its place, and at five passes no count of right answers changed by more than 11 of 4,096. So the trained weights do not mind. Whether training with 6 ends in the same place, we have not checked.",
        `We compared them on two tasks. One is N-Hop Lookup, as above. The other is (a / b + c) mod 97, without any loop: four blocks, one pass, 100,000 updates on a random half of all 903,264 triples, scored on the other half.`,
      ],
      table: {
        caption: "Table 4. Seven activations, with about the same number of parameters. Two of them have two inputs, g and u, and fewer units. Chains: at five passes, seeds 0 to 4. The division runs are one seed, at a peak rate of 0.003; the next section asks what their score means.",
        headings: ["Activation", "f", "Chains", "Right, mean of the seeds", "Division, held-out half"],
        rows: activationRows,
      },
      closingParagraphs: [
        `Is bounded SiLU better than SiLU? On lookups we cannot tell. The means are ${percent(mean(seeds))} and ${percent(mean(silu))}, each stops at four on one seed of five, and it is a different seed. On the division it passed 90% of the held-out half sooner, but that is one seed, and at a rate of 0.01 the same seed came out the other way round, with SiLU at 100% and bounded SiLU at ${percent(divisions("bounded-silu", 0.01)[0].held, 0)}. At that rate ${fast.length - fastSolved.length} of ${fast.length} runs failed, so it says little about any function.`,
        `We kept bounded SiLU because it did well on both tasks, after looking at this table. That makes its five seeds a little flattering, and it does not make it the winner. The clearest result is at the other end: the squared function stopped at four on ${word(stoppedOf(squared))} seeds of five.`,
      ],
    },
    {
      title: "Did it learn to add?",
      paragraphs: [
        `Table 4 gives bounded SiLU ${heldOut(divisions("bounded-silu", 0.003)[0].held)} on triples it never trained on. That looks like a network that divides and then adds. Before reading on, try to think of another way to that score.`,
        "Here is one. Write x for a / b. The answer is x + c, so it depends only on the pair (x, c), and there are 97 · 97 = 9,409 pairs. Each pair comes back in 96 triples, one for every b from 1 to 96, with a = x · b. For example, 68 / 52 = 61, because 52 · 61 = 3,172 = 32 · 97 + 68, and 61 / 1 = 61 as well. So (68, 52, 1) and (61, 1, 1) are the same pair (61, 1), with the same answer 62.",
        "Half of the triples are in training, so of the 96 triples of a pair about 48 are. A network that divides, and then looks the pair up in a table of 9,409 remembered answers, is right on the held-out half too. It has never added anything.",
        `The way to tell is to hide whole pairs. We drew ${pairsLong.hide} of the 9,409 and kept all their ${pairsLong.hide} · 96 = ${int(pairsLong.hiddenTriples)} triples out of training; triples of other pairs took their places, so the halves keep their size. A table has no entry for a hidden pair. A network that adds needs none.`,
        `After 100,000 updates, the length of the runs in Table 4, seed 0 answers ${percent(pairsShort[0].held, 2)} of the other held-out triples and ${percent(pairsShort[0].hidden, 1)} of the hidden pairs, no better than a guess among 97 answers. Seed 1 learned neither: ${percent(pairsShort[1].held, 1)} and ${percent(pairsShort[1].hidden, 1)}. So the score in Table 4 does not show addition. Was that the end of it, or was it early?`,
      ],
      table: {
        caption: `Table 5. Bounded SiLU on (a / b + c) mod 97 with ${pairsLong.hide} pairs (a / b, c) hidden, seed 0, peak rate 0.003, trained for ${int(pairsLong.updates)} updates. The last row scores every held-out triple; the rows above score samples of 16,384.`,
        headings: ["Update", "Held out, pair met in training", "Held out, pair never met"],
        rows: pairRows,
      },
      closingParagraphs: [
        `It was early. We trained seed 0 again from the start, for ${int(pairsLong.updates)} updates. The hidden pairs stay near 1% for well over 100,000 updates. Then they pass 10% at update ${int(pairsPass(pairsLong, 0.1))}, 50% at ${int(pairsPass(pairsLong, 0.5))} and 90% at ${int(pairsPass(pairsLong, 0.9))}, and at the end ${pairsWrong === 0 ? "every one" : `all but ${int(pairsWrong)}`} of the ${int(pairsLong.hiddenTriples)} triples ${pairsWrong === 0 ? "is" : "are"} right. Whatever the network does by then, it is not a table of the pairs it has met.`,
        "Look at the middle column while this happens. It hardly moves. Someone who watched only the usual held-out score could have stopped long before the change, and would not have known that there was one.",
        "This is one seed. The longer run also warms up for longer, 4,410 updates instead of 1,000, so the two runs of seed 0 differ in more than length. And we have hidden pairs for bounded SiLU only, so Table 4 does not say which of the other six would get there. An earlier note hid pairs from v2's blocks with SiLU, and some of its runs took the same two steps: first the pairs they had met, much later the rest.",
      ],
      relatedArticle: "capri-milli-two-bases",
      sources: [code, notes],
    },
    {
      title: "What does this not show?",
      paragraphs: [
        "It does not show what the loop is worth. For that we would need the same two blocks trained at a single pass on N-Hop Lookup, and a model with ten separate blocks. We have run neither. What the runs do show is narrower: the same trained weights follow longer chains when they run more often, up to the five passes of training.",
        "It is not a score on the benchmark. Our questions are generated after its description, with tables of five rows and no distractors, no English prompt, and the options first. In the benchmark's order this training learned nothing in the one run we made.",
        `The seeds matter a great deal, and there are five per activation. ${word(complete.length)[0].toUpperCase()}${word(complete.length).slice(1)} of five is a count, not a rate to rely on. The weight decay of 10⁻² was also settled along the way: with SiLU and 10⁻⁴, seed 1 stopped at four, and with 10⁻² it went on to ${reachAt(5)(silu[1])}.`,
        "And the account of the slow method is a reading of scores and of what the classifier sees. It fits every stopped run we have. We have not taken the method apart inside the network.",
      ],
    },
    {
      title: "What would make a slow model hurry?",
      paragraphs: [
        "We gave the network time, and half of our models spent it the plainest way there is: one table, one pass, next table. That method is not wrong. It answers everything the first four rungs ask, and nothing on the ladder tells it to hurry until the passes run out.",
        "If that is right, it makes a prediction that can fail. Draw R from one to ten in training instead of one to five, check the ladder at ten, and the slow method should be enough to climb to nine hops. The wall at four would move to nine. We have not run it yet.",
      ],
      sources: [code, notes],
    },
  ],
};
