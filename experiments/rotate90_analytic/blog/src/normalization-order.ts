import type { Article } from "./articles.ts";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "Move one normalization switch in a residual network and follow what changes, from a single update to a table of modular-division answers.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 4,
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
      title: "Optimizer settings",
      paragraphs: [
        "What stays fixed when you move a normalization switch? Every mask uses AdamW Fast. The learning rate rises linearly to 0.1 over the first ten updates, then stays at 0.1.",
        "AdamW tracks the gradients with a moving average using β₁ = 0.9 and their squares with another using β₂ = 0.98. The optimizer uses ε = 10⁻⁸ and applies weight decay of 10⁻⁴ to the shared embedding table and both FFN matrices.",
      ],
    },
    {
      title: "Initialization",
      paragraphs: [
        "How large are the weights before the first update? Up and Down each mix 32 input channels. Their entries start as zero-mean Gaussian draws with variance 2/32 = 1/16. The shared embedding table starts with the same variance.",
        "This is He normal initialization. The denominator is the fan-in, the number of inputs each output mixes. We use 32 for the embedding table as well. At a given depth, masks with the same seed start from the same weights.",
      ],
    },
    {
      title: "Follow one update through the graph",
      paragraphs: [
        "Choose Post-Norm in the Block column at the right. Follow the two paths into Residual addition. If we wanted to resize the update on the left path while the skip path carries its old values, where would a normalization node go? Try the Peri-Norm button in the same column and see which nodes light up.",
      ],
      maskGrid: true,
    },
    {
      title: "Does residual scaling help?",
      paragraphs: [
        "At depth 128, the scale switch shrinks the output of the down projection by a factor of 16 before the residual addition. With the switch off, the multiplier is 1. Which setting would you choose if the block repeats 128 times?",
        "The multiplier is 1/√(2L), where L is the number of blocks. Each pair uses the same normalization sites, depth, and seed. We flip only the scale switch and ask whether the run gets all 4,656 held-out equations right within 1,000 updates.",
      ],
      normalizationFigure: "scale-outcomes",
    },
    {
      title: "RMSNorm before and after scale",
      paragraphs: [
        "Take an update leaving Down with an RMS of 2. At depth 128, scale multiplies it by 1/16, so its RMS at the addition is 0.125. Put RMSNorm on either side of that multiplier. Which placement leaves the smaller update?",
        "RMSNorm divides each coordinate by √(r² + ε), the square root of the vector's mean squared coordinate value plus a small positive constant. Here r is the root mean square and ε is the constant.",
        "Before scale, RMSNorm takes 2 to almost 1, which the multiplier reduces to about 0.0625. After scale, RMSNorm raises 0.125 to almost 1. With both switches on, the second RMSNorm brings the update back up to almost 1.",
      ],
      normalizationFigure: "residual-norm-order",
    },
  ],
};
