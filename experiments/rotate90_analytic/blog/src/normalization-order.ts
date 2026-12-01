import type { Article } from "./articles.ts";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "Move one normalization switch in a residual network and follow what changes, from a single update to a table of modular-division answers.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 2,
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
    },
  ],
};
