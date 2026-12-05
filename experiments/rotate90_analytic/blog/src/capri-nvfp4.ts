import type { Article } from "./articles.ts";

const snapshot = "https://github.com/fxeqxmulfx/transformer/blob/77f33fa7df2bd2fe0ec27446f4c697228801a5d5";

export const capriNvfp4: Article = {
  id: "capri-nvfp4",
  title: "Capri NVFP4 v1 (WIP)",
  lead: "A backward dot product should be 0.1. What makes four-bit rounding return 0.1 on average, and does that help a model learn division?",
  topic: "methods",
  createdAt: "2026-12-05T07:02:00Z",
  updatedAt: "2026-12-05T07:02:00Z",
  minutes: 5,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri NVFP4 v1 keeps Four Over Six rounding in the forward pass. In each backward matrix product, both operands share a random Hadamard transform, then round independently at scales large enough to cover every value. Lean proves that the resulting dot product has the correct mean for any fixed pair of inputs.",
        "At peak learning rate 0.035, Capri solved the entire modular-division table on 64/64 seeds across two new cohorts. Mosaic solved 62/64 and matched-precision Quartet II solved 60/64. Both took fewer epochs on average. Capri had solved 30/32 on an earlier cohort at the same rate. The rotation’s effect on training is still an open question.",
      ],
    },
    {
      title: "Why share the rotation and draw the rounding coins separately?",
      paragraphs: [
        "Suppose a value of 1.25 lies halfway between the available codes 1 and 1.5. A fair coin can choose either code and preserve 1.25 in expectation. Now multiply two copies of 1.25. What happens if both copies use the same coin?",
        "Half the time the product is 1 × 1, and half the time it is 1.5 × 1.5. Their mean is 1.625. The target was 1.25² = 1.5625. With two independent coins, the two mixed products of 1 × 1.5 also occur. The four equally likely products average to exactly 1.5625.",
        "The rotation has the opposite requirement. Before rounding, Capri applies the same signed, normalized 128-point Hadamard transform to both operands along the dimension being summed. An orthogonal transform preserves the dot product when both vectors use the same coordinates. This holds for every sign pattern, so the equality survives even after fixing the signs.",
      ],
    },
    {
      title: "What goes through the forward and backward passes?",
      paragraphs: [
        "In the forward pass, Four Over Six groups 16 values at a time. It tries scaling the group peak to a nominal magnitude of four and to a nominal magnitude of six, rounds the values, and keeps the candidate with the smaller squared reconstruction error.",
        "In the backward pass, the input gradient pairs the incoming gradient with the saved, decoded forward weight. The weight gradient pairs the raw forward activation with the incoming gradient. After rotation, each operand takes its own tensor maximum magnitude divided by 2,688, the product of the largest FP4 magnitude (6) and the largest E4M3 scale (448). Each nonzero group takes the smallest representable E4M3 scale that covers its peak. A zero group decodes to zero.",
        "Coverage puts each value between two decoded FP4 neighbors. For a value x between distinct neighbors l and h, Capri picks h with probability (x − l)/(h − l) and l otherwise. Exact grid values stay fixed. That gives each rounded value mean x. Independent draws across the two operands preserve each coordinate product in expectation. Summing the products gives the input dot.",
        "The Lean theorem conditions on the operands actually supplied to that multiplication. The saved forward weight can already differ from the original weight. The proof uses exact scale arithmetic and ideal independent coins. The GPU uses FP32 arithmetic and separately keyed 24-bit pseudorandom draws. The identity ablation skips the rotation and retains the same mean guarantee.",
      ],
      sources: [
        { label: "Lean proofs for covering scales and both backward dot products", href: snapshot + "/src/Transformer/MosaicNVFP4/Section4_Gradients.lean" },
        { label: "Quartet II, §4.2 on forward quantization", href: "https://arxiv.org/abs/2601.22813v2" },
      ],
    },
    {
      title: "One dot product distinguishes Capri from Mosaic",
      paragraphs: [
        "Take a 128-entry gradient beginning (1, 0.1, 0, …) and a weight beginning (0, 1, 0, …). The weight picks out the second entry, so the dot is 0.1. Mosaic represents this weight exactly in both passes. Its MS-EDEN encoding of the gradient gives an expected dot of 101/510, about 0.19804. Lean verifies this for every shared sign pattern, averaging over the initial scale-rounding coins. Mosaic reuses a scale-coin pattern across steps in its main experiments.",
      ],
      table: {
        caption: "Weight-gradient dot over 2,048 GPU seeds. Each ± value is one Monte Carlo standard error.",
        headings: ["Backward recipe", "Exact mean", "GPU mean ± SE"],
        rows: [
          ["Mosaic NVFP4", "101/510", "0.197919 ± 0.000076"],
          ["Capri NVFP4 v1", "1/10", "0.100044 ± 0.000248"],
          ["Identity ablation", "1/10", "0.100993 ± 0.000753"],
        ],
      },
      closingParagraphs: [
        "On this input the rotation reduces the spread of Capri’s estimate. To see what that buys during training, we need a test that lasts longer than one multiplication.",
      ],
      sources: [
        { label: "Mosaic NVFP4 recipe, Table 1 and §4.1", href: "https://arxiv.org/abs/2610.24343v1" },
      ],
    },
    {
      title: "Can it learn every quotient modulo 97?",
      paragraphs: [
        "There are 97 numerators and 96 nonzero denominators, giving 9,312 equations. We trained a four-block SiLU Capri Micro with width 32, feed-forward width 64 and 19,488 parameters. Seven residual projections used the tested FP4 recipe. The final down projection and the tied output head used BF16. Each paired seed gave all recipes the same initialization, train/held-out split and minibatches.",
        "A run solved the task when one checkpoint answered all 9,312 equations correctly, including all 4,656 held-out pairs. We stopped at a solve or at 200 epochs. The table uses a common peak learning rate of 0.035 and weight decay of 0.03. Its mean includes the full 200 epochs for every unsuccessful run.",
      ],
      table: {
        caption: "Full-table solves and mean capped epochs. Each seed range contains 32 runs per recipe.",
        headings: ["Recipe", "62000–62031", "63000–63031", "Mean epochs across 64"],
        rows: [
          ["Capri NVFP4 v1", "32/32", "32/32", "129.25"],
          ["Identity ablation", "30/32", "30/32", "126.16"],
          ["Mosaic NVFP4", "30/32", "32/32", "120.17"],
          ["Quartet II, matched precision", "30/32", "30/32", "119.14"],
        ],
      },
      closingParagraphs: [
        "Four seeds distinguished Capri from its identity ablation, all favoring rotation (two-sided exact McNemar p = 0.125). On the earlier 32 seeds the ablation solved 31 and Capri solved 30. In the first new cohort, runs averaged 1.275 seconds with rotation and 1.118 seconds without it. The RTX 5070 Ti decoded FP4 operands before matrix multiplication and accumulated in FP32. The times include evaluation and early stopping.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "What changed when we tuned the learning rate?",
      paragraphs: [
        "On nine historical seeds we tried four schedules for each recipe, selecting first by solve count and then by mean capped epochs. Capri with rotation selected peak rate 0.025. The identity ablation, Mosaic and Quartet selected 0.035. With those choices frozen, the second new cohort gave Capri 29/32 solves, identity and Quartet 30/32 each, and Mosaic 32/32.",
        "We then filled in the two missing rate–rotation combinations on those same seeds. At 0.025, rotation solved 29/32 and identity 28/32. At 0.035, they solved 32/32 and 30/32. That last rotation run contributes the second 32/32 cell above. The 64/64 result therefore describes a fixed-rate comparison. The nine-seed tuning rule produced a different outcome.",
        "Both Capri modes have the same expected backward dot. What remains to measure is which matrices accumulate enough rounding variance for rotation to change the training trajectory.",
      ],
      sources: [
        { label: "Training protocol, per-cohort results and reproduction commands", href: snapshot + "/experiments/rotate90_analytic/README.md#capri-nvfp4-wip-and-mosaic-on-modular-division" },
      ],
    },
  ],
};
