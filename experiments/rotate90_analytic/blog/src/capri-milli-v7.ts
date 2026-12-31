import type { Article } from "./articles.ts";
import model from "./capri-milli-v7/model.txt?raw";
import training from "./capri-milli-v7/training.txt?raw";
import previousResults from "../../../capri_milli_v6/README.md?url&no-inline";
import experiment from "../../../capri_milli_v7/README.md?url&no-inline";
import division from "../../../capri_milli_v7/src/bin/division.rs?url&no-inline";
import planner from "../../../capri_milli_v7/src/model.rs?url&no-inline";
import attentionKernel from "../../../capri_milli_v7/src/kernels/attention.kernite?url&no-inline";
import directionKernel from "../../../capri_milli_v7/src/kernels/directions.kernite?url&no-inline";
import gateKernel from "../../../capri_milli_v7/src/kernels/gate.kernite?url&no-inline";
import rowKernel from "../../../capri_milli_v7/src/kernels/rows.kernite?url&no-inline";
import replayProof from "../../../../src/Transformer/CapriMilli/V7/Replay.lean?url&no-inline";
import causalityProof from "../../../../src/Transformer/CapriMilli/V7/Causality.lean?url&no-inline";
import divisionProof from "../../../../src/Transformer/CapriMilli/V7/Division.lean?url&no-inline";

export const capriMilliV7: Article = {
  id: "capri-milli-v7",
  title: "Capri-Milli v7. Leave out one seed and the winner changes (WIP)",
  lead: "One model gets 47,666 answers right. The other gets 561. Train them again and the second model wins by 25,066 answers. Which one would you keep?",
  topic: "experiments",
  createdAt: "2026-12-29T19:58:03Z",
  updatedAt: "2026-12-31T06:35:31Z",
  minutes: 12,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "We chose Norm-E for Capri-Milli v7. It keeps the B3 loop and extends normalization to token values and projection columns. At five passes it missed only two answers in 122,880 predictions on a chain of lookups.",
        "On modular division the ranking changed. After 160,000 updates, B3 averaged 81.79% and Norm-E 66.46% on hidden pairs. Each learned the task well on two of three seeds. The older v6 averaged 98.86% and took less time. For division alone, I’d still choose v6.",
        "The whole model and its training loop are written out in pseudocode at the end, with a table of which steps run in BF16 and which in FP32.",
      ],
    },
    {
      title: "How do you hide an addition problem?",
      paragraphs: [
        "Take 15 divided by 3, then add 8. You get 13. Now take 40 divided by 8 and add 8. The first two numbers changed, but the last step was exactly the same. Both questions ask for 5 + 8.",
        "Suppose you wanted to find out whether a model could work out that last step for itself. Hiding the first question while teaching it the second leaves a shortcut. A model that can divide could look up the answer for the pair (5, 8). How many questions do we have to hide to close that shortcut?",
        "We use the numbers 0 through 96 and wrap around at 97. Pick a nonzero denominator. For a quotient of 5, the numerator has to be 5 times that denominator, wrapped around. For instance, with denominator 20 we get 100, which wraps to 3. In this arithmetic, 3 divided by 20 is 5. Since 97 is prime, every nonzero denominator has an inverse.",
        "So there’s one way per denominator, or 96 ways to ask for that pair. We hide 500 pairs, taking all 500 × 96 = 48,000 triples out of training. The whole table contains 97 × 96 × 97 = 903,264 triples. We train on half, 451,632. Subtract the 48,000 hidden triples from the other half and we have 403,632 more examples for a separate check.",
        "The score we’ll follow is the fraction of those 48,000 hidden triples answered correctly. A high score shows that the model can answer questions about combinations it never saw. It leaves open how the model did the arithmetic.",
      ],
      sources: [{ label: "The three-token task and the three evaluation sets", href: division }],
    },
    {
      title: "What does another pass get to see?",
      paragraphs: [
        "Imagine you’ve worked out the quotient and would like to use it on the next pass. Where can you leave it? In v7 the first layer runs once. Layers two and three repeat. The last layer runs once. Each middle layer leaves two vectors per token, one after attention and one after the feed-forward block. Those four vectors are the entire memory passed directly to the next round.",
        "Each vector goes through RMSNorm. The next pass can choose how much of each vector to read. It takes a weighted average and doubles it. Two writes pointing one way and two pointing the opposite way can cancel. B3 gives the gate that small result directly. The length tells it something about the agreement between the writes.",
        "Norm-E keeps that gate input. It also normalizes the value vector of every attention head and gives each projection column a unit direction with a scale set by the matrix shape. Eight learned gains start the gates closed. That changes several things together, so our comparison can tell us how these two designs behaved as a whole.",
        "What does a fifth pass buy us before training? Exactly the same scores as the first pass. Each pass starts from the same saved rows. With all eight gains at zero, the gates ignore the only thing that could have changed, the preceding pass’s four writes.",
        "Once the gates open, can a later token send a hint back to an earlier one? Each gate reads memory at its own position, and attention can look only as far as that position. If two inputs agree up to a token, their four writes agree there and everywhere before it. Repeat that argument one pass at a time. In Lean we checked both claims through the final scores for any number of passes, using real arithmetic.",
        "Why try this? On N-Hop Lookup a question asks the model to follow a chain of references. At five passes, three runs of Norm-E answered 122,878 of 122,880 correctly, against 100,580 for B3. Each run saw the same 40,960 test questions. Would the model that followed the chains so well also learn to combine a quotient with a shift?",
      ],
      relatedArticle: "normalize-on-write-scale-on-read",
      sources: [
        { label: "The four writes and the two paths into the gate", href: planner },
        { label: "Lean · why closed gates give the single-pass scores", href: replayProof },
        { label: "Lean · why future tokens cannot influence a prediction", href: causalityProof },
      ],
    },
    {
      title: "Which run decides the winner?",
      paragraphs: [
        "A seed fixes the random choices in a run, including the split, initialization and order of training examples. Within each pair the two models get the same batches and the same draw of one to five passes per update. We stop at 160,000 updates and give both models five passes to answer each question.",
        "Start with all three seeds selected. The green and orange bars show how many questions each model got right. Before pressing a button, try to find the one seed whose removal would reverse the lead.",
      ],
      pairedDivision: true,
      closingParagraphs: [
        "On seed 100, B3 leads by 48,000 − 47,971 = 29 answers. On seed 101, it leads by 47,666 − 561 = 47,105. On seed 102 it trails by 47,174 − 22,108 = 25,066. Add those signed differences and you get 29 + 47,105 − 25,066 = 22,068 extra correct answers for B3.",
        "Turn off 101. That leaves 29 − 25,066 = −25,037. Norm-E wins. Leave out 102 instead and B3 wins by 29 + 47,105 = 47,134. We had 144,000 predictions per model, but only three independent training seeds. A single training run moves thousands of answers together. This is why the experiment gives us a much clearer picture of these checkpoints than of the next seed.",
        "Try changing the number of passes. At each of the five settings, B3 leads with all three seeds and only removing 101 gives Norm-E the lead. That makes 5 × 3 = 15 comparisons. The Lean proof takes the 30 measured counts as inputs and checks all 15 comparisons. It can’t tell us what a fourth seed would do.",
      ],
      footnotes: [
        "Training details. Each update used 2,048 triples and AdamW with peak learning rate 0.001, weight decay 0.1, β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸. We stopped partway through a 441,047-update schedule. Inference at seven and ten passes goes beyond the training range.",
      ],
      sources: [
        { label: "Counts for all thirty combinations of model, seed and pass count", href: experiment },
        { label: "Lean · which omissions reverse the lead at each depth", href: divisionProof },
      ],
    },
    {
      title: "Should we give the model more time to think or more time to learn?",
      paragraphs: [
        "Select only seed 102. Give B3 one pass, then three, then five. The number of correct answers jumps from 5,013 to 21,419, then to 22,108. Try seven. We’re up to 22,278, a gain of just 170. At ten passes we lose 26 again.",
        "Now hold the number of passes at five and change the weights. We resumed that same B3 run with its optimizer state intact. To see past the fluctuations, we also tracked a fixed sample of 16,384 hidden triples every 250 updates. Each 40,000-update window gives 40,000 / 250 = 160 measurements.",
      ],
      table: {
        caption: "B3, seed 102. The checkpoint columns use all 48,000 hidden triples. The last column averages the preceding 160 sample scores.",
        headings: ["Updates", "Correct", "Accuracy", "Window mean"],
        rows: [
          ["160,000", "22,108", "46.06%", "30.86%"],
          ["200,000", "28,759", "59.91%", "50.27%"],
          ["240,000", "33,351", "69.48%", "62.45%"],
        ],
      },
      closingParagraphs: [
        "Another 80,000 updates gave us 33,351 − 22,108 = 11,243 more correct answers. These two ways of spending extra time have very different costs. We chose this particular run after seeing its slow start. Its improvement tells us that it was still learning. We don’t know if it would reach 90%.",
      ],
    },
    {
      title: "Did weight decay hold Norm-E back?",
      paragraphs: [
        "Look at the other difficult run, Norm-E on seed 101. Only 561 correct answers out of 48,000 gives 1.17%. Guessing uniformly among 97 possible answers would give 1/97 ≈ 1.03% on average. Could we help by letting the weights shrink more slowly?",
        "At peak rate, AdamW multiplies each weight subject to decay by 1 − 0.001 × 0.1 = 0.9999 before the gradient update. Lowering decay to 0.01 changes that factor to 0.99999. We restarted from the same initialization and changed only the decay.",
      ],
      table: {
        caption: "Norm-E on seed 101 at 160,000 updates and five passes. Both rows use the same split.",
        headings: ["Decay", "Training", "Other held-out", "Hidden pairs"],
        rows: [
          ["0.1", "15.19%", "1.78%", "561 / 48,000"],
          ["0.01", "24.06%", "1.76%", "459 / 48,000"],
        ],
      },
      closingParagraphs: [
        "The lower decay helped on the training set. Correct answers rose from 68,622 to 108,650, a gain of 40,028 out of 451,632, or 8.86 percentage points. The hidden count fell by 102. Both hidden scores were close to chance. Only this seed completed the lower-decay comparison, so the narrow conclusion is that less decay didn’t rescue this run.",
      ],
      sources: [{ label: "Changing the decay while keeping the optimizer schedule fixed", href: division }],
    },
    {
      title: "What would we actually run?",
      paragraphs: [
        "We chose Norm-E as v7 with five passes by default. It follows the same normalization rule for values and projection columns, and it solved almost every lookup at a depth seen during training. B3 remains available for comparison. It had the higher mean on division.",
        "Could the width of the model be limiting what it can learn? Both designs use 128 coordinates, and one Norm-E run got 47,971 of 48,000 division questions right at that width. We know this model can represent a very good solution on at least one split. We haven’t varied its capacity, so we can’t tell whether more room would make that solution easier to find consistently.",
        "For this arithmetic problem, there’s a third choice. The earlier v6 reads across layers but never repeats the middle ones. On the same three splits it scored 98.48%, 99.96% and 98.14%. Its lowest score beats the three-seed mean of either loop. At 160,000 updates the average time through the last report was 158 seconds for v6, 1,117 for B3 and 1,135 for Norm-E on the same GPU. We matched updates, so the loops spent about seven times as long training.",
        "There’s one more question hidden in that button marked 101. Changing the seed changed both the initial weights and which additions we hid. Suppose we kept the weights from the start of run 101 and gave them the questions from 102. Would the difficulty follow the weights or the questions?",
      ],
      sources: [
        { label: "Capri-Milli v6 · timings and accuracy on the same splits", href: previousResults },
        { label: "Capri-Milli v7 · the paired runs and reproduction commands", href: experiment },
      ],
    },
    {
      title: "Appendix. The whole model in pseudocode",
      paragraphs: [
        "This is v7 with Norm-E, from token numbers to scores. Read it from the bottom up. The function forward shows the loop, runLayer shows the two writes of a layer, and gate shows how one pass reads the previous one. An index range such as 0..15 includes both ends, and the dot · between a matrix and a vector is their product.",
      ],
      pseudocode: model,
      closingParagraphs: [
        "Count the learned numbers for the lookup task, whose table has 68 rows. The table holds 68 × 128 = 8,704. The six square matrices in each of four layers hold 4 × 6 × 128² = 393,216. The eight controllers hold 8 × 2 × 256 × 64 = 262,144. The sixteen learned queries hold 16 × 128 = 2,048. Add 16 score gains, 16 rotary offsets and 8 gate gains and you get 666,152. Division has 97 rows in place of 68, so it adds 29 × 128 = 3,712 and reaches 669,864.",
        "B3 differs in four places. Its function project multiplies by the matrix as stored. Its values skip RMSNorm. It has no gate gains, and the gates start closed because Expand starts at zero.",
      ],
      sources: [
        { label: "Rust · the order of every operation", href: planner },
        { label: "Kernite · heads, rotation and causal softmax", href: attentionKernel },
        { label: "Kernite · the gate", href: gateKernel },
        { label: "Kernite · column directions", href: directionKernel },
        { label: "Kernite · RMSNorm and the bounded SiLU", href: rowKernel },
      ],
    },
    {
      title: "Appendix. The whole training loop in pseudocode",
      paragraphs: [
        "Both tasks share the model, the draw of one to five passes and the optimizer. They differ in the batches and in the length of the schedule. The lookup task also has a curriculum. It starts with questions that need no table at all and allows one more hop each time the model gets 90% of a fixed check right.",
      ],
      pseudocode: training,
      closingParagraphs: [
        "The gradient runs back through every pass that the update drew. Nothing is cut between passes, so the first pass learns what the later ones will want to read.",
        "The three paired lookup runs carried one more check. Before each update, the inference program answered one question per window from the same weights. If a single bit of its scores or probabilities differed from the training program’s, the run stopped. The division program makes that comparison when training starts and again at every evaluation.",
      ],
      sources: [
        { label: "Division · batches, schedule and evaluation", href: division },
        { label: "Capri-Milli v7 · commands for both tasks", href: experiment },
      ],
    },
    {
      title: "Appendix. Where is BF16, where is FP32, where is FP16?",
      paragraphs: [
        "Everything the program stores is FP32. That covers the weights, both AdamW moments, the activations kept for the backward pass, the gradients and the checkpoints. BF16 exists only inside large matrix products. The program hands cuBLAS two FP32 matrices and asks for the mode CUBLAS_COMPUTE_32F_FAST_16BF. This allows the library to round the factors to BF16, multiply them on the tensor cores and return an FP32 result. It is a permission, so the library picks the kernel. FP16 is used nowhere.",
      ],
      table: {
        caption: "Precision of each step. “BF16 product” means FP32 in, BF16 factors, FP32 sum and FP32 out. Each row covers the forward step and its derivative.",
        headings: ["Step", "N-Hop Lookup", "Modular division"],
        rows: [
          ["Query, Key, Value, Out, Up, Down, Narrow, Expand", "BF16 product", "BF16 product"],
          ["Query times key, shares times value", "BF16 product", "FP32"],
          ["Final state times the table", "FP32", "FP32"],
          ["RMSNorm and column directions", "FP32", "FP32"],
          ["Depth and memory reads, gates", "FP32", "FP32"],
          ["Rotation, score scale, softmax, bounded SiLU", "FP32", "FP32"],
          ["Loss, sums of shared gradients, AdamW", "FP32", "FP32"],
        ],
      },
      closingParagraphs: [
        "Why do the two tasks differ in the second row? A lookup window has 144 tokens, so its attention goes through cuBLAS. A division window has three, and one small FP32 kernel handles the whole attention step. The final scores stay in FP32 for both tasks, and so do their derivatives.",
        "Every other step is a kernel of our own, and all of its arithmetic is FP32. Exponentials, logarithms, tanh, sine and cosine use the GPU’s approximate FP32 instructions, so their last bits can differ from the exactly rounded result.",
        "What does BF16 cost? It keeps FP32’s 8 exponent bits and cuts the significant bits from 24 to 8. Neighbours between 1 and 2 are 1/128 apart, so rounding to the nearest one moves a factor by at most 1/256, or about 0.4%. Adding in FP32 keeps later additions from losing that much again.",
        "FP16 makes the opposite trade. It has 11 significant bits and only 5 exponent bits. Its largest number is 65,504 and its smallest positive one is 2⁻²⁴ ≈ 0.00000006. Our loss is a mean, so every derivative starts with a factor of 1/640 on lookups and 1/2,048 on division, and it can shrink further on the way back. In FP16 anything below half of that smallest number rounds to zero, unless we scale the loss up first. BF16 has nearly the range of FP32, so we train without such scaling. This argument comes from the number formats alone. We haven’t trained v7 in FP16 to compare.",
        "The learning rate and the two bias corrections of AdamW are computed in FP64 on the CPU and rounded to FP32 before each update.",
      ],
      sources: [
        { label: "NVIDIA · cuBLAS compute types", href: "https://docs.nvidia.com/cuda/cublas/index.html" },
        { label: "Capri-Milli v7 · storage, accumulation and the requested product mode", href: experiment },
        { label: "Kernite · attention heads and softmax in FP32", href: attentionKernel },
        { label: "Kernite · RMSNorm and the bounded SiLU in FP32", href: rowKernel },
      ],
    },
  ],
};
