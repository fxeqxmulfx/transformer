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
        "Follow Up and Down. Both projections keep the width at 32 channels, with ReLU between them. Try depths 32, 64, and 128 to see the saved results for the same mask. A dash marks a configuration with no completed result in the saved data.",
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
      title: "One new norm and 84 more correct cells",
      paragraphs: [
        "At depth 64 with seed 11, mask 516 got 4,572 of 4,656 held-out cells right at its best evaluation. Suppose you add one norm to the hidden state just before the model scores the answers. What becomes of those last 84 errors? Find 516 and 580 in the table.",
      ],
      table: {
        caption: "Rotate90 at depth 64, seed 11",
        headings: ["Layout", "Mask", "Peak correct", "First 100%"],
        rows: [
          ["Pre-Norm block only", "4", "913 / 4,656", "inf"],
          ["Pre-Norm + final state", "68", "413 / 4,656", "inf"],
          ["Peri-Norm block only", "516", "4,572 / 4,656", "inf"],
          ["Peri-Norm + final state", "580", "4,656 / 4,656", "740"],
          ["After Down only", "512", "4,655 / 4,656", "inf"],
        ],
      },
      closingParagraphs: [
        "Mask 580 gets every cell right at update 740. The same final-state norm drops the best Pre-Norm score from 913 to 413. A single norm after Down comes within one cell. The experiment checks the held-out split every ten updates, and inf marks a run with no perfect evaluation within 1,000 updates.",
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
        "Start at update 0 on the two 64-layer Peri-Norm runs. One gets 42 cells right, and the other gets 41. Drag the cursor to update 740. How far apart are they by the time the first perfect score appears?",
      ],
      normalizationFigure: "training-curves",
      closingParagraphs: [
        "The model with the final norm gets 4,656 cells right. The block-only model gets 4,193 at that same update. Change the depth to 32. Now the block-only model reaches 100% at update 510, and the model with the final norm peaks at 669 correct cells.",
        "Accuracy counts the cells whose top score is right. Loss also sees confident errors. Switch to Loss and look at the gap again. Both plots follow learning. The readout calculation above describes a change in score scale with fixed weights.",
      ],
    },
    {
      title: "Why does the order change the size of a write?",
      paragraphs: [
        "Take a write with RMS 1 at depth 128. Scaling by 1/√256 gives 0.0625. What happens if we normalize that smaller write? Compare the last two bars, then change the depth to see how each write responds.",
      ],
      normalizationFigure: "residual-budget",
      closingParagraphs: [
        "Scale first, then RMSNorm. The small write of size 0.0625 is divided by almost 0.0625, bringing it close to size 1. Normalize first, then scale. The norm brings the write close to 1 and the multiplier shrinks it to about 0.0625. Bit 512 normalizes before scaling. Bit 8192 normalizes afterward.",
        "Compare depth 32 with depth 128 while keeping the raw write at RMS 1. When RMSNorm comes first, each write has RMS at most 1/√(2 × L) for L blocks, and the squared write sizes add up to at most 1/2. With scaling first, the final norm makes the individual writes close to unit size, so the displayed total grows with depth in this example. These are sums of individual squared sizes. The size of the final residual state also depends on how the writes align.",
        "The bars hold the raw write fixed. Training changes the weights that produce it. Look at the replay to see what happens when we move one norm and let each model learn.",
      ],
    },
    {
      title: "Move one norm across Down",
      paragraphs: [
        "Mask 16 puts the only norm just before ReLU. Mask 512 puts it after Down. If you picked a site from the 32-layer run, would you pick the same one at 128 layers?",
      ],
      table: {
        caption: "Updates to the first perfect score with one norm, seed 11",
        headings: ["Depth", "Before ReLU · 16", "After Down · 512"],
        rows: [
          ["32", "700", "inf · 4,554 correct"],
          ["64", "inf · 4,586 correct", "inf · 4,655 correct"],
          ["128", "inf · 4,382 correct", "980"],
        ],
      },
      closingParagraphs: [
        "Only the before-ReLU norm reaches 100% at 32 layers. At 128 layers, the after-Down norm gets there at update 980.",
      ],
    },
    {
      title: "What if we normalize the input sum?",
      paragraphs: [
        "Suppose the numerator contributes (3, 0) and the rotated denominator contributes (0, 1). Add them, then divide the result by its RMS. The first coordinate is still three times the second. If you normalize the two rows before adding, both contributions have equal length in this example. For these hand calculations, set the small ε to zero.",
        "Masks 784 and 2832 use the same raw rows and the same FFN and readout norms. Mask 2832 adds RMSNorm to the sum. Select Normalize the input sum in the curve replay and compare the two runs at depth 128.",
      ],
      closingParagraphs: [
        "On seed 11, the input-sum norm speeds up the first perfect score at both 32 and 64 layers. At 128 layers the peak rises from 4,627 to 4,655 correct. On seed 17 at depth 32, mask 784 gets all 4,656 answers right at update 880, and mask 2832 peaks at 4,521.",
      ],
    },
    {
      title: "Can a norm slide through ReLU?",
      paragraphs: [
        "Take the two coordinates (−3, 4). ReLU keeps the 4 and sends −3 to zero. What changes if you divide by a positive RMS before that step? The first coordinate still goes to zero, and the second one is rescaled. Normalizing after ReLU also gives a vector pointing along the second coordinate. The two lengths can differ.",
        "For a nonzero write, fix the weights and use exact arithmetic with ε set to zero. The two placements differ by a positive multiplier. Down carries that multiplier into its output, and its own RMSNorm cancels it. Training uses a positive ε and BF16 forward operands. Look at mask 528, which normalizes before ReLU, and mask 544, which normalizes after it. Both normalize the Down output and use raw embedding rows.",
      ],
      table: {
        caption: "Updates to the first perfect score with the same Down norm, seed 11",
        headings: ["Depth", "Before ReLU · 528", "After ReLU · 544"],
        rows: [
          ["32", "330", "350"],
          ["64", "inf · 4,512 correct", "inf · 4,654 correct"],
          ["128", "inf · 3,253 correct", "inf · 4,630 correct"],
        ],
      },
      closingParagraphs: [
        "At depth 32 both placements solve the whole split, twenty updates apart. At depth 128, moving the norm changes the peak by 1,377 cells. The fixed-weight calculation describes one write. The table follows both models as their weights change over a thousand updates.",
      ],
    },
    {
      title: "What if all three reads use normalized rows?",
      paragraphs: [
        "Start with the graph's opening configuration, mask 852 at depth 128, and click the RMSNorm node under the numerator embedding. The nodes under the denominator and class embeddings light up too. The mask becomes 983. Clicking any of the three switches toggles all three together. With the switches on, each read divides its row by that row's own RMS. The combined-input switch can still resize the sum after addition.",
        "The previous grid kept both operand rows raw and varied the class norm. It supplies the raw-row runs below. The next comparison pairs each raw mask with its all-normalized partner at the same depth, using the same split, initialization, and batch order. That gives 2,048 pairs at each of depths 32, 64, and 128, with ReLU, width 32, and a budget of 1,000 updates per mask.",
      ],
      normalizationFigure: "embedding-outcomes",
      closingParagraphs: [
        "For each depth, count how many masks reach at least 99% and how many reach 100%. The final column gives the first mask to reach a perfect score. A mode with zero completed runs shows dashes for its scores. Once both partners have run, look for masks that get the last few cells right in just one mode.",
      ],
    },
  ],
};
