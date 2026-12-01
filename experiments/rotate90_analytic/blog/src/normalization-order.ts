import type { Article } from "./articles.ts";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "Pre-Norm, Post-Norm, and Peri-Norm put the same operation in different places. A 74-mask replay shows what moving that operation can change at 128 and 256 layers.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 4,
  sections: [
    {
      title: "The task and training data",
      paragraphs: [
        "Rotate90 predicts q in a / b mod 97 = q. Each seed shuffles the 9,312 cells of the solution table. Training uses exactly 50% of the cells (4,656), and the remaining 4,656 are held out for evaluation.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "Explore the normalization graph",
      paragraphs: [
        "Select the ReLU, SiLU, or SwiGLU node in the FFN branch. ReLU and SiLU use 128 FFN channels (×4). SwiGLU uses 96 (×3), and bit 16 applies a separate RMSNorm to each of the gate and value outputs. Set the depth and toggle RMSNorm or residual scaling on the graph. The same mask applies throughout the stack.",
      ],
      maskGrid: true,
    },
    {
      title: "Three common arrangements",
      paragraphs: [
        "A residual layer adds a learned update to its input. Write x for the state, F for the feed-forward network, N for normalization, and α for the multiplier on the update. Where should N go? The names below describe placement. The experiments use parameter-free RMSNorm for N.",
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
      title: "Peri-Norm across the stack",
      paragraphs: [
        "Kim et al. define Peri-LN around each attention or MLP sublayer in §3.3. They also normalize the final hidden state and make the initial embedding norm optional. In the Rotate90 graph, the initial norm acts once on the sum of the numerator embedding and the rotated denominator embedding.",
        "The Peri-Norm presets apply the two FFN norms (516), add the final hidden-state norm (580), or add both the final and optional combined-input norms (2628). Appendix G.5 compares Peri-LN with and without that initial norm. The paper also studies QK normalization in the attention sublayer in Appendix G.7 and Appendix H.",
        "The graph offers the same three choices for Pre-Norm and Post-Norm. For Post-Norm, the final-state option adds a separate RMSNorm before scoring, after the last block's post-addition RMSNorm.",
      ],
      source: { label: "Kim et al., Peri-LN, §3.3 and Appendices G.5, G.7 and H", href: "https://arxiv.org/pdf/2502.02732v3#page=4" },
    },
    {
      title: "How the familiar layouts fared",
      paragraphs: [
        "At 256 layers and seed 11, the Pre-Norm block on its own got just 114 of 4,656 held-out equations right. The Peri-Norm block came close, with four equations still wrong at its best checkpoint. A single norm after Down reached a perfect score at update 740.",
        "The normalization before scoring also mattered. Adding it took both block layouts to 100%, at 8,990 updates for the Pre-Norm analogue and 2,700 for the Peri-Norm analogue. The skip switch applies N to x before the addition. The expanded grid adds the Post-Norm switch after the full sum.",
      ],
      table: {
        caption: "Rotate90 at depth 256, seed 11",
        headings: ["Layout", "Mask", "Peak correct", "First 100%"],
        rows: [
          ["Pre-Norm block only", "4", "114 / 4,656", "Cap"],
          ["Pre-Norm + final state", "68", "4,656 / 4,656", "8,990"],
          ["Peri-Norm block only", "516", "4,652 / 4,656", "Cap"],
          ["Peri-Norm + final state", "580", "4,656 / 4,656", "2,700"],
          ["After Down only", "512", "4,656 / 4,656", "740"],
        ],
      },
    },
    {
      title: "Replaying the sweep at two depths",
      paragraphs: [
        "Each residual block applies Up, ReLU, and Down with a residual width of 32 and an inner width of 64. The original sweep evaluated all 1,024 combinations of ten RMSNorm switches. We selected 74 masks that reached 100% at depth 256 on seed 11 and used the same norm setting for both operand embeddings.",
        "We replayed those 74 masks at depths 128 and 256 with two fresh seeds, 17 and 23. Within a seed the configurations share the data split and minibatch order. The residual gain is 1/√(2 × depth), so this compares the two depth settings with their corresponding gains. All runs used Fast AdamW and stopped at the first perfect held-out evaluation or at 10,000 updates. We scored every ten updates.",
        "The replay uses the original ten RMSNorm sites and applies the same mask in every layer.",
      ],
      table: {
        caption: "Perfect scores among the 74 selected masks",
        headings: ["Depth", "Seed 17", "Seed 23", "Perfect on both"],
        rows: [
          ["128", "46 / 74", "47 / 74", "35 / 74"],
          ["256", "39 / 74", "38 / 74", "30 / 74"],
        ],
      },
    },
    {
      title: "Move one norm across Down",
      paragraphs: [
        "Mask 16 puts its only norm just before ReLU. Mask 512 moves that one norm to the output of Down. Holding an activation fixed and doubling Down doubles the magnitude of the first mask’s update. For the second mask, RMSNorm absorbs almost all of the doubling before the update is scaled and added to the state. The interactive figure uses the depth-256 gain and shows both paths.",
        "Across the four replays, the after-Down mask reached 100% every time. The pre-ReLU mask reached 100% once, and it got there faster in that run. The three capped runs came within five held-out equations of a perfect score.",
      ],
      table: {
        caption: "Updates to the first perfect score with one norm",
        headings: ["Depth", "Seed", "Before ReLU · 16", "After Down · 512"],
        rows: [
          ["128", "17", "Cap · 4,654 correct", "2,820"],
          ["128", "23", "Cap · 4,654 correct", "1,200"],
          ["256", "17", "1,270", "2,080"],
          ["256", "23", "Cap · 4,651 correct", "790"],
        ],
      },
      figure: true,
    },
    {
      title: "The preferred side of ReLU can change",
      paragraphs: [
        "Masks 656 and 672 both normalize the class embeddings and the output of Down. They place their remaining norm on opposite sides of ReLU. Moving it after ReLU sped up both 128-layer runs. At 256 layers, the move slowed seed 17 and left one equation wrong on seed 23.",
        "With fixed weights, exact arithmetic, and zero epsilon, the two ReLU placements differ by a positive multiplier that the norm after Down cancels for nonzero writes. Training uses nonzero epsilon and BF16 forward operands. The replay measures the resulting trajectories, and their order varies with depth and seed.",
      ],
      table: {
        caption: "Updates to the first perfect score with the same class and Down norms",
        headings: ["Depth", "Seed", "Before ReLU · 656", "After ReLU · 672"],
        rows: [
          ["128", "17", "650", "550"],
          ["128", "23", "1,010", "700"],
          ["256", "17", "920", "1,290"],
          ["256", "23", "1,150", "Cap · 4,655 correct"],
        ],
      },
    },
    {
      title: "Which placements repeat?",
      paragraphs: [
        "Twenty-two masks solved every held-out equation in all four replays. Mask 676 had the fastest worst case, reaching 100% in 710–770 updates. It normalizes the FFN input, activations after ReLU, the output of Down, and the class embeddings.",
        "The 128-layer setting produced more perfect scores on both new seeds. Seed 17 also had nine masks that reached 100% only at depth 256, and seed 23 had seven. The placement comparisons changed which runs reached 100% even with the norm count held fixed. These results describe the 74 masks selected from the original sweep.",
      ],
    },
  ],
};
