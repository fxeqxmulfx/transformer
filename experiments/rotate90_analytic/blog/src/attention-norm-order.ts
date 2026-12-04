import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";
import cpuForward from "../../../capri/src/engine/milli_division/cpu/reference.rs?url&no-inline";
import summary from "../../../capri/examples/milli_division_summary.rs?url&no-inline";

export const attentionNormOrder: Article = {
  id: "capri-milli-attention-normalization-order",
  title: "Where should attention normalize its update?",
  lead: "Take a Capri-Milli model that answers all 4,656 held-out divisions. Put one RMSNorm at its residual addition. How many answers survive?",
  topic: "experiments",
  createdAt: "2026-12-04T15:44:16Z",
  updatedAt: "2026-12-04T16:04:38Z",
  minutes: 7,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "All 196 perfect runs in the 20,736-case division sweep kept bits 4, 32 and 256 off. Turning on any of these three RMSNorm sites took the matched count from 196 to zero within 1,000 updates. The model graph opens on mask 7746 with every switch available.",
        "For the attention scores, RMSNorm after SSMax gives the largest remaining lift in mean peak accuracy. RMSNorm before SSMax gives more perfect runs.",
      ],
      capriMilliGraph: "division",
    },
    {
      title: "What are we adding?",
      paragraphs: [
        "What is 1 divided by 2 modulo 97? Look for something you can double to get a remainder of 1. Try 49. Doubling it gives 98, which leaves 1. The experiment hides half of the 9,312 answers and asks the model to fill them in.",
        "The model gets two tokens, the numerator and the nonzero denominator. In each block, attention takes the incoming state and computes an update. Give that update a depth multiplier, add it to the incoming state, and send the resulting vector to the feed-forward network. The branch that carries the incoming state to the addition is the skip.",
        "Picture the addition as a junction with two inputs and one output. You can normalize the sum after the junction, the skip before it, or the already scaled update before it. Each switch in the model graph changes one of these operations.",
        "We compare one setting at a time across the entire grid. Within each pair, the two runs share depth, seed and every other setting. Across pairs, those other settings take all their tested values. The seed determines the split, starting weights and minibatch order at a given depth.",
        "Peak accuracy is the highest held-out accuracy recorded for a run, including step zero. For each bar, we subtract the peak with the bit off from the peak with the bit on, then average those differences in percentage points.",
      ],
      attentionNormEffects: true,
      relatedArticle: "modular-division-mod-97",
      sources: [
        { label: "Grid protocol and results", href: protocol },
      ],
    },
    {
      title: "Bit 4 · What if we normalize the sum?",
      paragraphs: [
        "Imagine a two-channel skip of (2, 0) and an already scaled attention update of (0, 1). Their sum is (2, 1). Before reading on, try doubling both vectors. What changes about the sum, and what changes about its direction?",
        "The sum becomes (4, 2). Its direction is the same, and it is twice as long. RMSNorm divides each component by the square root of the mean of their squares plus a small epsilon. For (2, 1), that divisor is about 1.58. For (4, 2), it is about 3.16. Both vectors come out near (1.26, 0.63). We use two channels here so you can do the arithmetic by hand. The actual model has 32.",
        "Bit 4 does this after adding the attention update. The normalized sum supplies the FFN input and the skip around the FFN. A change in the size of the sum can therefore largely disappear at this junction, even when that change was created by the attention update.",
        "Across 10,368 pairs, enabling bit 4 lowered mean peak accuracy by 9.88 percentage points. At depth 64 on seed 23, mask 7746 got all 4,656 answers at step 700. Add just bit 4, giving mask 7750, and the best score over the entire run is 102.",
      ],
    },
    {
      title: "Bit 32 · What if we normalize the skip?",
      paragraphs: [
        "Suppose the skip has RMS 2 and the scaled attention update has RMS ⅛. The update is one-sixteenth the size of the skip in RMS units. Before reading on, shrink the skip to RMS 1. What fraction is the update now?",
        "It is one-eighth. The update stayed the same size while the incoming state became smaller at the addition. If the incoming state had RMS below 1, normalizing it could make the skip larger instead. In both cases, changing only the skip changes the balance between the two branches.",
        "Bit 32 uses the normalized incoming state on that branch. At this block the attention projections still read the input their own switches select. The sum now carries a different state into the FFN, so later blocks can see a different input too.",
        "Across the grid, bit 32 lowered mean peak accuracy by 9.79 percentage points. At the same depth and seed as before, turning on only bit 32 changes mask 7746 to 7778. Its best score is 101 of 4,656.",
      ],
    },
    {
      title: "Bit 256 · What if we normalize the scaled update?",
      paragraphs: [
        "At depth 128, imagine the output projection produces a vector with RMS 2. The depth multiplier is 1/16. The update that reaches the sum has RMS ⅛. Move RMSNorm between the multiplier and the sum. What is the update's RMS now?",
        "It comes back to nearly 1. Flip the order, normalizing first and multiplying second, and the update arrives with RMS near 1/16. The multiplier is one divided by the square root of twice the number of blocks. The more blocks there are, the smaller it makes each write when applied last. RMSNorm after that multiplier largely cancels its effect on the update's magnitude when the update's RMS is large relative to the square root of epsilon.",
        "Bit 256 puts RMSNorm after the multiplier. Its mean peak accuracy fell by 9.21 percentage points. Mask 7746 already normalizes before the multiplier. Adding bit 256 as well gives mask 8002, with a best score of 127 on the same seed and depth. All four runs in this comparison used the CPU.",
      ],
      sources: [
        { label: "Scalar reference for the attention and FFN updates", href: cpuForward },
      ],
    },
    {
      title: "Bit 2048 · What if we normalize after SSMax?",
      paragraphs: [
        "The last token can attend to two keys. Suppose their scores after SSMax are 3 and −3. The gap is 6, so softmax gives the stronger key about 99.8% of the attention weight. Before reading on, try dividing each score by their RMS. How much weight can the stronger key get now?",
        "The RMS is 3. Up to the small epsilon in RMSNorm, the scores become 1 and −1. The gap drops to 2. For two keys, the weight is 1 / (1 + exp(−gap)), meaning one divided by one plus the exponential of the negative score gap. At a gap of 2 the stronger key gets about 88.1%.",
        "That 88.1% is a ceiling for bit 2048 in this two-key comparison. After RMSNorm, the sum of the two squared scores is at most 2. The squared gap is at most twice that sum, so the gap can be at most 2. With bit 8192, we normalize before SSMax, so the learned SSMax multiplier can still stretch the normalized gap.",
        "For each mode, compare against the same runs with neither score norm enabled. Each contrast has 6,912 pairs across the full grid. Bits 4, 32 and 256 take both values between pairs.",
      ],
      table: {
        caption: "Score normalization over the full grid. Each change in mean peak accuracy is relative to the no-score-norm runs.",
        headings: ["Score normalization", "Change in mean peak accuracy", "Perfect runs out of 6,912"],
        rows: [
          ["Off", "—", "41"],
          ["After SSMax · 2048", "+1.46 pp", "58"],
          ["Before SSMax · 8192", "+1.40 pp", "97"],
        ],
      },
      closingParagraphs: [
        "By mean peak accuracy, bit 2048 comes next after the three residual sites. Its average gain is +2.98 percentage points at depth 32, +1.19 at depth 64 and +0.22 at depth 128. Bit 8192 leads if the question is how often a run solves every held-out division.",
      ],
    },
    {
      title: "How far do the comparisons reach?",
      paragraphs: [
        "The bars describe width 32, one head, three seeds and a 1,000-update budget at a peak learning rate of 0.01. Changing the depth selector leaves 3,456 pairs for each bit. At depth 64 the post-gain norm has the largest mean drop, even though the sum norm ranks first when we pool the depths.",
        "The queue divided the grid between CPU and GPU, whose rounding differs. In the subset where both members of a pair trained on CPU, the corresponding peak drops were 9.89, 9.87 and 9.28 percentage points. The examples explain what the switches change in the forward pass. The sweep measures the effect on held-out answers, while the learning dynamics behind those effects remain open.",
        "In this task the last token has only two keys to choose from. Give it a longer row of scores and it has more rivals to divide the weight among. How does that change the effect of putting RMSNorm before or after SSMax?",
      ],
      sources: [
        { label: "Rust program for recomputing the paired comparisons", href: summary },
      ],
    },
  ],
};
