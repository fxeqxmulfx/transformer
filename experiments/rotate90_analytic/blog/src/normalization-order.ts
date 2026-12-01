import type { Article } from "./articles.ts";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "Move one normalization switch in a residual network and follow what changes, from a single update to a table of modular-division answers.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 10,
  sections: [
    {
      title: "Can the model fill the blank cells?",
      paragraphs: [
        "Cover the answer to 1 / 2 mod 97. What number could you double to get a remainder of 1? Forty-nine works because 2 × 49 is 98, one past 97.",
        "Now hide half of the 9,312 answers in that table. Can a network fill in the rest? Rotate90 learns from exactly 50% of the cells, 4,656 examples, then predicts the answers for the 4,656 held-out cells. The seed determines how the table is shuffled before the split.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "Follow one update through the graph",
      paragraphs: [
        "Choose Post-Norm in the Block column at the right. Follow the two paths into Residual addition. If we wanted to resize the update on the left path while the skip path carries its old values, where would a normalization node go? Try the Peri-Norm button in the same column and see which nodes light up.",
      ],
      maskGrid: true,
      closingParagraphs: [
        "In Peri-Norm, the norms sit before Up and after Down in the feed-forward network, the FFN. The skip path carries the original 32 channels to the addition. Post-Norm places the norm after those two paths meet. The mask is the number that records the enabled switches, and the same switches apply in every block.",
        "Follow Up and Down to see where the width changes. ReLU and SiLU expand to 128 channels, four times the residual width. SwiGLU uses 96, three times the residual width. In that branch, the two nodes marked 16 use the same switch and normalize the gate and value outputs separately. The saved experiments below used a 64-channel ReLU FFN. The graph shows inf for configurations without a matching run.",
      ],
    },
    {
      title: "Where does the normalization act?",
      paragraphs: [
        "Imagine the state is (3, 3). The square root of the mean of its squared entries is 3. That number is its root mean square, or RMS. Divide both entries by 3 to get (1, 1). In the experiment this rescaling is called RMSNorm. We omitted the small positive ε for the hand calculation. Adding ε to the mean square keeps the divisor positive even for an all-zero vector. The experiment fixes the scale of RMSNorm at 1.",
        "Call the original state x, the normalization N, and the FFN F. The FFN produces a write, which we multiply by α before adding it to the skip path. In Pre-Norm, F sees (1, 1) in our example while the skip still carries (3, 3). Read x + α F(N(x)) from the inside out. Normalize the FFN input, compute the write, multiply it by α, and add it to the original state.",
        "Where would N have to move to rescale the entire sum? Post-Norm puts it outside the addition. Peri-Norm keeps the norm on the FFN input and adds one to the FFN output before α scales it.",
      ],
      table: {
        caption: "Normalization sites inside a residual block",
        headings: ["Layout", "Next state", "Normalized quantity"],
        rows: [
          ["Pre-Norm", "x + α F(N(x))", "The input to the learned branch"],
          ["Post-Norm", "N(x + α F(x))", "The sum after the residual addition"],
          ["Peri-Norm", "x + α N(F(N(x)))", "The input and output of the learned branch"],
        ],
      },
      source: { label: "Kim et al., Peri-LN, §3 and Figure 2", href: "https://arxiv.org/abs/2502.02732" },
    },
    {
      title: "What happens before the first block and after the last?",
      paragraphs: [
        "Press 516 and then 580 in the Peri-Norm row. Where does the new light appear? It sits in Readout, where the last hidden state meets the class embeddings. The norms around the FFN stay in place.",
        "Kim et al. put norms on either side of each attention or MLP module and a final norm after the stack. Their recipe also allows an initial norm. In Rotate90 it would rescale the sum of the numerator embedding and the rotated denominator embedding once, before the first block. Mask 2628 lights that node too. Appendix G.5 tests this initial placement, and Appendices G.7 and H examine query and key normalization in attention.",
        "Try the final-state option on Post-Norm. The graph lights the node after every residual addition and the separate node before scoring. The positions tell you how often each norm is applied.",
      ],
      source: { label: "Kim et al., Peri-LN, §3.3 and Appendices G.5, G.7 and H", href: "https://arxiv.org/pdf/2502.02732v3#page=4" },
    },
    {
      title: "Four cells short of a perfect score",
      paragraphs: [
        "At depth 256 with seed 11, mask 516 got 4,652 of 4,656 held-out cells right at its best checkpoint. Suppose you can add one norm right where the model compares each answer to its hidden state. What becomes of those last four errors? Find 516 and 580 in the table.",
      ],
      table: {
        caption: "Rotate90 at depth 256, seed 11",
        headings: ["Layout", "Mask", "Peak correct", "First 100%"],
        rows: [
          ["Pre-Norm block only", "4", "114 / 4,656", "inf"],
          ["Pre-Norm + final state", "68", "4,656 / 4,656", "8,990"],
          ["Peri-Norm block only", "516", "4,652 / 4,656", "inf"],
          ["Peri-Norm + final state", "580", "4,656 / 4,656", "2,700"],
          ["After Down only", "512", "4,656 / 4,656", "740"],
        ],
      },
      closingParagraphs: [
        "All four errors were gone at the evaluation after update 2,700 with mask 580. The same final-state norm took the Pre-Norm layout from a best score of 114 to a perfect evaluation at update 8,990. A single norm after Down reached a perfect score at update 740. The table shows the first perfect evaluation at ten-update intervals. An inf entry means the experiment recorded no perfect evaluation within its budget.",
        "Why would changing the scale of the last hidden state change what the model learns?",
      ],
    },
    {
      title: "The answer stays put while confidence moves",
      paragraphs: [
        "Imagine three answers A, B, and C with scores 2, 1, and 0. B is the right answer. Double all three scores. Which answer wins now, and how sure will the model be? Move the multiplier to see both quantities.",
      ],
      normalizationFigure: "readout-scale",
      closingParagraphs: [
        "A stays on top. The softmax turns each score into a probability by exponentiating the scores and dividing by their sum. Larger score gaps give more probability to A. The loss is minus the log of the probability on B, so greater confidence in A makes the mistake cost more.",
        "In exact arithmetic with fixed weights, the final RMSNorm divides the hidden state by one positive number, which divides all its dot-product scores by that same number. Their ranking stays fixed for that input. Their probabilities change, so the loss sends a different gradient back through the network. This calculation explains how the readout norm can alter learning even when the immediate prediction stays the same.",
      ],
    },
    {
      title: "When did the gap open?",
      paragraphs: [
        "Start at update 0 on the two Peri-Norm runs. Both get 47 held-out cells right. If the final norm mattered only near the finish, the traces would stay close through the first thousand updates. Drag the cursor or replay the saved observations to check.",
      ],
      normalizationFigure: "training-curves",
      closingParagraphs: [
        "By update 1,000, the run with the final norm has 4,132 cells right. The block-only run has 923. Switch to the Pre-Norm pair and view Loss. At update 410, mask 4 has loss about 125.56, and mask 68 has loss about 2.54. Both pairs share the same seed and model width.",
        "Accuracy counts the cells whose top score is right. Loss also sees the distribution of scores, including confident errors. The saved curves show how the divergence develops. The readout calculation above isolates a possible mechanism at fixed weights. How repeatable is the difference on other splits?",
      ],
    },
    {
      title: "Shuffle the table again",
      paragraphs: [
        "Pick two new seeds, 17 and 23. Each one gives the masks a fresh split and a common order of training batches. How many of the masks that solved the first table would you expect to solve both new ones?",
        "We took 74 masks from the 1,024 combinations in the original sweep. Each had reached 100% at depth 256 with seed 11 and used a matching norm setting on both operand embeddings. In these runs, Up takes 32 channels to 64, ReLU acts on those 64, and Down returns to 32. Each of the ten switches keeps its setting throughout the stack.",
        "We ran the 74 masks at depths 128 and 256 with each new seed. For a stack of L blocks, the multiplier α is 1/√(2 × L), so a deeper stack adds a smaller fraction of each write. The runs used Fast AdamW, checked the held-out cells every ten updates, and stopped at the first perfect check or 10,000 updates.",
      ],
      table: {
        caption: "Perfect scores among the 74 selected masks",
        headings: ["Depth", "Seed 17", "Seed 23", "Perfect on both"],
        rows: [
          ["128", "46 / 74", "47 / 74", "35 / 74"],
          ["256", "39 / 74", "38 / 74", "30 / 74"],
        ],
      },
      closingParagraphs: [
        "On both new seeds together, 35 of the 74 masks solved every held-out cell at depth 128, and 30 did so at depth 256. To see what a single switch can do inside one of those runs, follow a write as it leaves Down.",
      ],
    },
    {
      title: "Why does the order change the size of a write?",
      paragraphs: [
        "Take a write with RMS 1 at depth 256. Scaling by 1/√512 alone gives about 0.044. What happens if we normalize that smaller write? Compare the last two bars, then change the depth to see how each write responds.",
      ],
      normalizationFigure: "residual-budget",
      closingParagraphs: [
        "Scale first, then RMSNorm. The small write of size 0.044 is divided by almost 0.044, bringing it close to size 1. Normalize first, then scale. The norm brings the write close to 1 and the multiplier shrinks it to about 0.044. Bit 512 normalizes before scaling. Bit 8192 normalizes afterward.",
        "Now change the depth from 256 to 512 while keeping the raw write at RMS 1. When RMSNorm comes first, each write has RMS at most 1/√(2 × L) for L blocks, and the squared write sizes add up to at most 1/2. With scaling first, the final norm makes the individual writes close to unit size, so the displayed total grows with depth in this example. These are sums of individual squared sizes. The size of the final residual state also depends on how the writes align.",
        "The bars hold the raw write fixed. Training changes the weights that produce it. Look at the replay to see what happens when we move one norm and let each model learn.",
      ],
    },
    {
      title: "Move one norm across Down",
      paragraphs: [
        "Run the two models with one norm each in the same four settings. Mask 16 puts it just before ReLU. Mask 512 puts it after Down. Find the setting where both reach 100%. Which one gets there first?",
      ],
      table: {
        caption: "Updates to the first perfect score with one norm",
        headings: ["Depth", "Seed", "Before ReLU · 16", "After Down · 512"],
        rows: [
          ["128", "17", "inf · 4,654 correct", "2,820"],
          ["128", "23", "inf · 4,654 correct", "1,200"],
          ["256", "17", "1,270", "2,080"],
          ["256", "23", "inf · 4,651 correct", "790"],
        ],
      },
      closingParagraphs: [
        "At depth 256 on seed 17, the before-ReLU norm gets there first, after 1,270 updates. The after-Down norm reaches a perfect score in all four settings. The other three runs of mask 16 use the whole budget and come within five cells of a perfect score.",
      ],
    },
    {
      title: "Hold the other nine switches fixed",
      paragraphs: [
        "Every mask from 0 to 511 has a partner exactly 512 higher. That extra bit turns on RMSNorm after Down. In the original seed-11 sweep, each pair used the same split, initialization, and batch order. Count the pairs in which each choice reaches a perfect score. Then split the same pairs by whether the logits themselves are normalized.",
      ],
      normalizationFigure: "paired-outcomes",
      closingParagraphs: [
        "Of the 512 pairs, 125 solve only with the norm after Down, one solves only without it, 21 solve either way, and 365 miss a perfect score in both runs. With logit normalization off, 102 of 256 pairs solve only with the Down norm. With it on, that count is 23 of 256.",
        "The fixed-write calculation shows which multiplier survives when we move a norm. The paired counts show how much the training outcome depends on another normalization site in this sweep. Next, move a norm across ReLU while leaving the Down norm in both partners.",
      ],
    },
    {
      title: "Can a norm slide through ReLU?",
      paragraphs: [
        "Take the two coordinates (−3, 4). ReLU keeps the 4 and sends −3 to zero. What changes if you divide by a positive RMS before that step? The first coordinate still goes to zero, and the second one is rescaled. Normalizing after ReLU also gives a vector pointing along the second coordinate. The two lengths can differ.",
        "For a nonzero write, fix the weights and use exact arithmetic with ε set to zero. The two placements differ by a positive multiplier. Down carries that multiplier into its output, and its own RMSNorm cancels it. Training uses a positive ε and BF16 forward operands. Look at mask 656, which normalizes before ReLU, and mask 672, which normalizes after it. Both still normalize the class embeddings and the Down output.",
      ],
      table: {
        caption: "Updates to the first perfect score with the same class and Down norms",
        headings: ["Depth", "Seed", "Before ReLU · 656", "After ReLU · 672"],
        rows: [
          ["128", "17", "650", "550"],
          ["128", "23", "1,010", "700"],
          ["256", "17", "920", "1,290"],
          ["256", "23", "1,150", "inf · 4,655 correct"],
        ],
      },
      closingParagraphs: [
        "Putting the norm after ReLU speeds up both 128-layer runs. At 256 layers it slows seed 17, and one cell stays wrong at the best evaluation on seed 23. The fixed-weight calculation describes one write. The table follows the models as the weights change over thousands of batches.",
      ],
    },
    {
      title: "Which mask would you try on a fresh split?",
      paragraphs: [
        "Which mask finishes quickly on all four replays? Of the 74 selected masks, 22 solved every held-out cell in all four runs. Mask 676 was quickest when judged by its slowest run, finishing in 710–770 updates. Find its four sites on the graph. They are the FFN input, the activations after ReLU, the output of Down, and the class embeddings.",
        "Depth 128 produced more perfect runs on each seed. Still, nine masks on seed 17 and seven on seed 23 reached 100% only at depth 256. If you had one more run, which of the four norms in 676 would you move first, and which path through the graph would that change?",
      ],
    },
  ],
};
