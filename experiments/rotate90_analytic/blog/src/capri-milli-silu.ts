import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";

export const capriMilliSilu: Article = {
  id: "capri-milli-relu-to-silu",
  title: "From ReLU to SiLU in Capri-Milli (WIP)",
  lead: "SiLU lets a negative input carry a signal. Does that help Capri-Milli learn modular division?",
  topic: "experiments",
  createdAt: "2026-12-04T19:07:06Z",
  updatedAt: "2026-12-05T21:27:07Z",
  minutes: 3,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Work in progress (WIP).",
        "Capri-Milli v1 uses SiLU between Up and RMSNorm. At an input of −1, SiLU keeps a gradient path through the normalized channel. In 24 modular-division runs, SiLU reached 100% on seed 11 in 640 updates, 90 before ReLU at its best tested rate. The best three-seed mean peak in the sweep was 80.71% with ReLU and 52.36% with SiLU.",
      ],
    },
    {
      title: "What happens to a negative channel?",
      paragraphs: [
        "Suppose Up sends two numbers into the feed-forward branch, −1 and 1. ReLU turns them into (0, 1). Try nudging the first input a little. As long as it stays negative, the first output stays at zero. A downstream gradient has no path back through that channel.",
        "SiLU multiplies each input x by σ(x), the sigmoid of that input. The sigmoid is about 0.27 at −1 and 0.73 at 1, so the same pair becomes (−0.27, 0.73). RMSNorm divides both values by the square root of their mean square plus 10⁻⁵. The row becomes about (−0.488, 1.327).",
        "Hold the second input at 1. As the first input moves from −1.01 to −0.99, its normalized SiLU output moves from about −0.48939 to −0.48708. Divide that change by 0.02 to estimate the slope near −1. It is about 0.116 with SiLU and zero with ReLU. In the full branch, a gradient from Down can use that path back to Up.",
      ],
      sources: [
        { label: "Elfwing, Uchibe and Doya, Sigmoid-Weighted Linear Units", href: "https://arxiv.org/abs/1702.03118" },
      ],
    },
    {
      title: "Does the extra gradient help with division?",
      paragraphs: [
        "We reran division modulo 97 with 32 blocks of width 32, one head, one pass and attention mask 12290. Within each seed, the FP32 runs shared the initial weights, data split and minibatch order. AdamW used ε = 10⁻⁸ and warmed up over ten updates to a constant learning rate of 0.01.",
        "The division runner divided the dot products by √head_width, applied score RMSNorm with ε = 10⁻⁵, then multiplied by s × ln(n + 1). Here s is the learned head gain and n is the zero-based query row. In the current Milli v1 specification, raw dot products go through score RMSNorm with ε = 10⁻⁸ and the multiplier is s × ln(n + e), with e ≈ 2.71828. Both activation arms in this comparison used the runner’s convention.",
        "All runs used a Blackwell GPU. We scored the 4,656 held-out examples every ten updates. A run stopped at its first perfect checkpoint or at 1,000 updates. The table gives the best scored checkpoint for each run.",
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
        "At 0.01, ReLU scored higher on every seed. Seed 11 reached a perfect score at update 730. What happens if we raise the rate?",
      ],
    },
    {
      title: "Does SiLU need a different learning rate?",
      paragraphs: [
        "We repeated the six runs at each of three more peak rates, 0.003, 0.005 and 0.02. We compare learning speed by the number of updates to the first scored checkpoint that meets a given accuracy.",
        "Watch seed 11 at 0.02. SiLU crossed 90% at update 580 and reached 4,656 out of 4,656 at update 640. At the same rate ReLU peaked at 886 correct. ReLU's best run on that seed used 0.01. It crossed 90% earlier, at update 530, and took until update 730 to get every answer right.",
      ],
      table: {
        caption: "Each cell averages the best scored accuracy of seeds 11, 17 and 23.",
        headings: ["Peak learning rate", "ReLU", "SiLU"],
        rows: [
          ["0.003", "2.31%", "2.23%"],
          ["0.005", "7.35%", "5.38%"],
          ["0.01", "80.71%", "10.55%"],
          ["0.02", "20.17%", "52.36%"],
        ],
      },
      closingParagraphs: [
        "Raising SiLU's rate from 0.01 to 0.02 improved its peak on all three seeds. On seeds 17 and 23 it peaked at 1,788 and 870 correct, below ReLU's 2,727 and 3,891 at 0.01. The four rates share the same evaluation split within each seed, so the means describe the checkpoints observed in this sweep.",
        "At 0.01 on seed 17, SiLU crossed 10% at update 320, 50 updates before ReLU. Its peak was 21.03%. A run can move faster at the start and still reach a lower accuracy at the end.",
      ],
      relatedArticle: "capri-milli-attention-ablations",
      sources: [
        { label: "Part 2 and attention mask 12290", href: "../../notes/capri-milli-attention-normalization-order/" },
        { label: "Experiment protocol and reproduction commands", href: protocol },
      ],
    },
  ],
};
