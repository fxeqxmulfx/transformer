import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";

export const capriMilliSilu: Article = {
  id: "capri-milli-relu-to-silu",
  title: "From ReLU to SiLU in Capri-Milli",
  lead: "A negative activation can still carry a signal. What happens when we let it through?",
  topic: "experiments",
  createdAt: "2026-12-04T19:07:06Z",
  updatedAt: "2026-12-04T19:11:12Z",
  minutes: 3,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Milli v1 uses SiLU between Up and RMSNorm. At an input of −1, SiLU can pass a gradient where ReLU cuts it off, even with RMSNorm next in the branch. On modular division, ReLU scored higher on every seed at a peak learning rate of 0.01. At 0.02, SiLU reached a perfect score on seed 11 in 640 updates.",
      ],
    },
    {
      title: "What happens to a negative channel?",
      paragraphs: [
        "Suppose Up sends two numbers into the feed-forward branch, −1 and 1. ReLU turns them into (0, 1). Try nudging the first input a little. As long as it stays negative, the first output stays at zero. A downstream gradient has no path back through that channel.",
        "SiLU multiplies each input x by σ(x), the sigmoid of that input. The sigmoid is about 0.27 at −1 and 0.73 at 1, so the same pair becomes (−0.27, 0.73). Both channels now reach RMSNorm. With the model's epsilon of 10⁻⁵, the normalized row is about (−0.488, 1.327).",
        "Hold the second input at 1 and watch the first normalized output as you move the first input near −1. Its slope is about 0.116 with SiLU and zero with ReLU. That slope is the local advantage we want from SiLU. In the full branch, Down receives the normalized row and sends its update through a second RMSNorm.",
      ],
      sources: [
        { label: "Elfwing, Uchibe and Doya, Sigmoid-Weighted Linear Units", href: "https://arxiv.org/abs/1702.03118" },
      ],
    },
    {
      title: "Does the extra gradient help with division?",
      paragraphs: [
        "We reran the division task from Part 2 at 32 blocks with attention mask 12290. For each seed, both activations started from the same weights and used the same minibatches, data split and learning rate of 0.01 after warmup. Each run used the RTX 5070 Ti, with up to 1,000 updates and a score every ten updates.",
      ],
      table: {
        caption: "Peak correct answers out of 4,656 held-out divisions per seed.",
        headings: ["Seed", "ReLU", "SiLU"],
        rows: [
          ["11", "4,656", "213"],
          ["17", "2,727", "979"],
          ["23", "3,891", "281"],
        ],
      },
      closingParagraphs: [
        "The mean peak was 80.71% for ReLU and 10.55% for SiLU. ReLU reached a perfect score at update 730 on seed 11. Both arms use a ten-update warmup followed by a constant rate. A different rate might change which activation learns faster.",
      ],
    },
    {
      title: "Does SiLU need a different learning rate?",
      paragraphs: [
        "We repeated all six runs at peak rates of 0.003, 0.005 and 0.02. To compare convergence, we count updates to the first scored checkpoint at a given accuracy.",
        "Watch seed 11 at 0.02. SiLU crossed 90% at update 580 and reached 4,656 out of 4,656 at update 640. At the same rate ReLU peaked at 886 correct. ReLU's best run on that seed used 0.01. It crossed 90% earlier, at update 530, and took until update 730 to get every answer right.",
      ],
      table: {
        caption: "Mean peak held-out accuracy over seeds 11, 17 and 23. Each run has up to 1,000 updates.",
        headings: ["Peak learning rate", "ReLU", "SiLU"],
        rows: [
          ["0.003", "2.31%", "2.23%"],
          ["0.005", "7.35%", "5.38%"],
          ["0.01", "80.71%", "10.55%"],
          ["0.02", "20.17%", "52.36%"],
        ],
      },
      closingParagraphs: [
        "The higher rate helped SiLU on every seed, but at 0.02 seeds 17 and 23 peaked at 1,788 and 870 correct. At 0.01, SiLU reached 10% on seed 17 in 320 updates, 50 before ReLU. It never reached 25% on that run. How fast the model learns depends on where we put the finish line.",
      ],
      relatedArticle: "capri-milli-attention-ablations",
      sources: [
        { label: "Part 2 and attention mask 12290", href: "#/notes/capri-milli-attention-normalization-order" },
        { label: "Experiment protocol and reproduction commands", href: protocol },
      ],
    },
  ],
};
