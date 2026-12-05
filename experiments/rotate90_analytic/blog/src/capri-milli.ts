import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";
import microProtocol from "../../README.md?url&no-inline";
import leanModel from "../../../../src/Transformer/CapriMilli.lean?url&no-inline";
import leanV1 from "../../../../src/Transformer/CapriMilli/V1.lean?url&no-inline";
import leanInit from "../../../../src/Transformer/CapriInitialization/V1.lean?url&no-inline";
import forwardBounds from "../../../../src/Transformer/CapriMilli/V1/ForwardBounds.lean?url&no-inline";
import rmsBackward from "../../../../src/Transformer/CapriMilli/V1/RMSBackward.lean?url&no-inline";
import backwardBounds from "../../../../src/Transformer/CapriMilli/V1/BackwardBounds.lean?url&no-inline";
import readoutDerivative from "../../../../src/Transformer/CapriMilli/V1/ReadoutDerivative.lean?url&no-inline";

export const capriMilli: Article = {
  id: "capri-milli-attention-ablations",
  title: "Capri-Milli v1 (WIP)",
  lead: "Follow a token through the v1 block, from its attention scores to the SiLU feed-forward update.",
  topic: "experiments",
  createdAt: "2026-12-02T14:23:00Z",
  updatedAt: "2026-12-05T21:16:47Z",
  minutes: 10,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Work in progress (WIP).",
        "Capri-Milli v1 runs its first and last blocks once and applies the middle stack p times. Its attention branch jointly normalizes projected Q and K, applies LeRoPE, then normalizes the raw dot products with ε = 10⁻⁸. On query row n, counted from zero, SSMax multiplies those scores by s × ln(n + e) before softmax, where s is the learned head gain and e is Euler’s number. RMSNorm follows the attention output projection. The feed-forward path is Up → SiLU → RMSNorm → Down → RMSNorm. Input lookup and output logits share RMS-normalized embedding rows.",
        "Capri-Initialization v1 draws centered Gaussian entries with variance 1/d for the tied table, Up and the attention matrices, and 1/H for Down. Here d is the residual width and H is the feed-forward width.",
        "The published Milli division runs used FP32. The mixed-precision recipe proposed for Milli uses BF16 inputs for forward projections and TF32 inputs for their backward matrix products. Both accumulate in FP32. RMSNorm and AdamW also run in FP32, with a separate epsilon for each purpose.",
      ],
      sources: [
        { label: "The SiLU example and division results", href: "../../notes/capri-milli-relu-to-silu/" },
        { label: "Part 2 and the attention normalization layout", href: "../../notes/capri-milli-attention-normalization-order/" },
        { label: "Capri-Milli block in Lean with the earlier SSMax multiplier", href: leanV1 },
      ],
    },
    {
      title: "Where does a token go?",
      paragraphs: [
        "Which token in a division prompt has both operands in its causal prefix? The second one, b. Follow the two tokens through the tied embedding table and the stored blocks. The classifier scores each possible quotient from the final state at b.",
      ],
      capriMilliGraph: true,
      closingParagraphs: [
        "The division configuration stores 32 blocks, so the middle stack has 30. With one middle pass, the model applies 32 blocks. Three middle passes would give 1 + 3 × 30 + 1 = 92 applications using the same stored blocks. The pass count p includes the first pass.",
        "Each pass starts from the saved first-block output. From the second pass onward, each middle block also receives the previous pass's final middle state at the same token, scaled by γ. The residual gain uses the number L of stored blocks, so it is 1/8 in both examples.",
        "Suppose one token projects to a query (3, 4) and a key (0, 2) in one head. Their lengths are 5 and 2. Take the mean of the four squared coordinates, add a small constant and take the square root. Divide both vectors by that number, about 2.69, and the query remains two and a half times as long as the key.",
        "LeRoPE rotates those vectors before we take the dot products. For query row n, collect the scores of keys 0 through n and apply RMSNorm across that row. SSMax multiplies every normalized score in the row by s × ln(n + e), then takes softmax over those keys.",
        "In the division prompt [a, b], a is row 0. Its multiplier is s × ln(e) = s, and its only key gets weight 1. At b, row 1, two keys compete and the multiplier is s × ln(1 + e) ≈ 1.3133s. Here e ≈ 2.71828 is the base of the natural logarithm.",
        "The attention weights mix the values. RMSNorm after the output projection controls the size of that write before the depth gain γ scales it. The feed-forward branch reads the sum of the attention write and the skip, then makes its own scaled write. The two skip lines show which state each write is added to.",
      ],
      sources: [
        { label: "Capri-Norm and mask 675", href: "../../notes/normalization-order-and-residual-scaling-matter/" },
        { label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" },
        { label: "Karypis et al., LeRoPE: Learnable RoPE Frequencies Improve Language Modeling", href: "https://arxiv.org/abs/2607.10134" },
      ],
    },
    {
      title: "How do the parameters start?",
      paragraphs: [
        "Imagine a model with residual width 32 and feed-forward width 64. The output projection combines the full 32-channel row, even when it receives values from several heads. Down combines 64 inputs, so it starts with smaller weight variance.",
        "Capri-Initialization v1 draws the matrix and table entries independently from centered Gaussians. The second entry in N(0, v) below is the variance v. Every SSMax head starts at gain 1. Every LeRoPE log-frequency offset starts at 0, so the model begins with the base rotary frequencies.",
      ],
      table: {
        caption: "The parameter law used by Capri-Milli v1.",
        headings: ["Parameters", "Initial law at widths d and H", "Example with d = 32 and H = 64"],
        rows: [
          ["Tied table, Up, Q, K, V and output", "N(0, 1/d)", "N(0, 1/32)"],
          ["Down", "N(0, 1/H)", "N(0, 1/64)"],
          ["SSMax head gains", "1", "1"],
          ["LeRoPE log-frequency offsets", "0", "0"],
        ],
      },
      sources: [
        { label: "Capri-Initialization v1 in Lean", href: leanInit },
      ],
    },
    {
      title: "What does epsilon do to the score row?",
      paragraphs: [
        "Suppose every visible key gives a score of zero. The mean square of the scores is also zero. Add 10⁻⁸ before the square root and the divisor is 10⁻⁴, so all normalized scores stay at zero and softmax gives equal weights.",
        "For a score row with mean square m, the score passed to SSMax is rᵢ / √(m + 10⁻⁸), where rᵢ is the raw dot product for visible key i.",
      ],
      table: {
        caption: "Where each epsilon enters a Capri-Milli v1 training step.",
        headings: ["Site", "Epsilon", "FP32 denominator"],
        rows: [
          ["Projected Q and K, one divisor per token and head", "2⁻²³ ≈ 1.19 × 10⁻⁷", "√(joint mean square of Q and K + ε)"],
          ["Raw attention scores over visible keys", "10⁻⁸", "√(mean squared score + ε)"],
          ["Tied embedding rows, projected attention output, SiLU output and Down output", "10⁻⁵", "√(row mean square + ε)"],
          ["AdamW update of each parameter", "10⁻⁸", "√v̂ + ε, where v̂ is the bias-corrected second moment"],
        ],
      },
      closingParagraphs: [
        "Try the score epsilon at two scales. At mean square zero, adding 10⁻⁸ gives a divisor of about 10⁻⁴. At mean square one, the next FP32 number is 1 + 2⁻²³, so adding 10⁻⁸ rounds back to one. The precision of this addition stays FP32 when a preceding projection uses BF16 or TF32.",
        "The published SiLU division comparison first divided the dot products by √head_width and used 10⁻⁵ on that scaled row. Its runner and the linked Lean attention definition both use the earlier SSMax multiplier s × ln(n + 1), where n + 1 counts visible keys.",
      ],
      sources: [
        { label: "The score row and block definitions in Lean", href: leanV1 },
        { label: "Capri-Milli division and AdamW settings", href: protocol },
      ],
    },
    {
      title: "Where do BF16, TF32 and FP32 enter a training step?",
      paragraphs: [
        "Follow a row through Up. In the mixed-precision recipe, the input and weight entries are rounded to BF16 for the forward product. The products accumulate into an FP32 row, which SiLU and RMSNorm can use directly. During backward, Up multiplies the incoming gradient by the transposed weights to get the input gradient. A second product uses the saved input and the incoming gradient to get the weight gradient. Both products take TF32 inputs and accumulate in FP32.",
        "The width-16 Capri Micro division experiment tested this split on its FFN and tied classifier. The table gives the proposed extension to Milli, including its attention branch. The Milli division results reported in this article used FP32 for both passes.",
      ],
      table: {
        caption: "Proposed mixed-precision recipe for Milli. Stored parameters, gradients and AdamW moments are FP32.",
        headings: ["Operation", "Forward", "Backward or update"],
        rows: [
          ["Q, K, V, attention output, FFN Up and Down, and the tied classifier", "BF16 inputs, FP32 accumulation and output", "TF32 inputs for the input- and weight-gradient matrix products, FP32 accumulation and output"],
          ["Attention dot products QKᵀ and weighted sum of values", "FP32 products and sums", "FP32 products and sums"],
          ["RMSNorm, LeRoPE, SSMax and softmax, SiLU, residual and replay additions", "FP32 arithmetic and reductions", "FP32 derivatives and reductions"],
          ["Cross-entropy and tied embeddings", "FP32 loss and normalized embedding lookup", "FP32 loss gradient and sum of lookup and classifier contributions to the tied table"],
          ["AdamW", "FP32 master weights", "FP32 first and second moments, bias correction, weight decay and parameter update"],
        ],
      },
      closingParagraphs: [
        "The TF32-forward variant changes only the projection row of the table. It feeds TF32 operands to the forward matrix products and still returns FP32 sums. Both forward choices use the same FP32 normalization and optimizer denominators shown above.",
      ],
      sources: [
        { label: "Capri Micro BF16 and TF32 kernels, controls and division results", href: microProtocol },
        { label: "Capri-Milli FP32 training protocol", href: protocol },
      ],
    },
    {
      title: "How large can a logit get?",
      paragraphs: [
        "Start with an embedding row whose RMS is at most one. Each block can add two vectors with RMS at most γ, one from attention and one from the FFN. At 32 blocks and one pass, γ is 1/8. The final row has RMS at most 1 + 32 × 2/8 = 9.",
        "The tied classifier takes the dot product of that row with another normalized embedding. Cauchy–Schwarz bounds the absolute logit by the product of the two Euclidean norms. A row of width 32 has Euclidean norm √32 times its RMS, so the logit lies between −288 and 288.",
        "What changes on a second middle pass? The stack starts from the saved first-block state, but the previous middle output is added before each of the 30 middle blocks. If that output has RMS at most R, the next middle output has RMS at most 8.75 + 30γ × R. The last block then adds up to another 2γ.",
      ],
      table: {
        caption: "Real-arithmetic bounds for the width-32 division model.",
        headings: ["Middle passes", "Final row RMS", "Logit interval"],
        rows: [
          ["1", "≤ 9", "[−288, 288]"],
          ["3", "≤ 164.859375", "[−5,275.5, 5,275.5]"],
        ],
      },
      closingParagraphs: [
        "These are upper bounds for arbitrary weights. When the weights are zero, every logit is zero. The estimates allow all residual writes and replay messages to align, so a checkpoint can stay far inside the displayed intervals.",
      ],
      sources: [
        { label: "General forward bounds in Lean", href: forwardBounds },
        { label: "Numerical logit bounds for division in Lean", href: backwardBounds },
      ],
    },
    {
      title: "How much can RMSNorm amplify a gradient?",
      paragraphs: [
        "At a zero input row, RMSNorm acts to first order like multiplication by 1/√ε. At score epsilon 10⁻⁸, that factor is 10,000. Can the same normalization amplify a gradient by more at a nonzero row?",
        "Write r for the RMSNorm denominator. The Jacobian scales directions perpendicular to the input by 1/r and the direction along the input by ε/r³. Both factors are at most 1/√ε, and the zero row attains that bound. The backward step uses the adjoint of the Jacobian, which has the same operator norm.",
      ],
      table: {
        caption: "Maximum local amplification in Euclidean norm at each RMSNorm site.",
        headings: ["Site", "Epsilon", "Amplification bound"],
        rows: [
          ["Shared Q/K normalization", "2⁻²³", "≈ 2,896.31"],
          ["Raw score normalization", "10⁻⁸", "10,000"],
          ["Embedding, attention output and FFN normalizations", "10⁻⁵", "≈ 316.23"],
        ],
      },
      closingParagraphs: [
        "Now give the last block a zero value projection and a large output projection. The attention write stays zero on the forward pass. In backward, the output matrix still multiplies the gradient that reaches the value matrix. Even with the forward logit bounded, a gradient of the full division model can exceed any fixed constant as we vary the weights. The lower bound on the full gradient norm is zero, attained at the all-zero checkpoint.",
      ],
      sources: [
        { label: "The RMSNorm Jacobian and its sharp bound in Lean", href: rmsBackward },
        { label: "The unbounded backward witness in Lean", href: backwardBounds },
        { label: "Zero and unbounded full-model gradients in Lean", href: readoutDerivative },
      ],
    },
    {
      title: "Which configuration did we test?",
      paragraphs: [
        "The ReLU-to-SiLU test used the dimensions shown above with one middle pass. It used batches of up to 512 examples and ran for up to 1,000 AdamW updates. The rate warmed up for ten updates and then stayed at one of the four tested values, 0.003, 0.005, 0.01 or 0.02.",
        "The results below are five experiments on the separate ReLU prototype.",
      ],
      relatedArticle: "capri-milli-relu-to-silu",
    },
    {
      title: "What did each component do in the prototype?",
      paragraphs: [
        "The prototype used ReLU, separate RMSNorm on projected Q and K, and raw score rows and attention outputs. In trained runs, the four attention matrices started at standard deviation 0.02. We trained retrieval and replay models with three stored blocks and three middle passes. The two fixed-weight probes each used one block.",
        "Each test pair gives the model two prompts. The prompts trade the symbols in the target and distractor slots, so the required answer changes. A pair counts only when both prompts receive the correct answer.",
      ],
      sources: [
        { label: "Rotary, replay and normalization in the Lean prototype", href: leanModel },
        { label: "Experiment protocol and reproduction commands", href: protocol },
      ],
    },
    {
      title: "Which key looks more like the query?",
      paragraphs: [
        "Imagine the query points straight right. The right key is (1, 0). Now place a distractor at (4, 8). Before reading on, which one gets the larger dot product?",
        "The distractor. With query (1, 0), its dot product is 4 and the target's is 1. Shorten both keys to unit length and the distractor's horizontal component drops to about 0.45. The target still points straight right. Q/K RMSNorm does the same comparison of directions, up to a common scale and the small epsilon in the denominator.",
        "Henry et al. use L2 normalization on queries and keys with a learned logit scale. In the prototype, every projected query and key is divided by its own root mean square, with a small epsilon inside the square root. The division happens before the rotary step.",
        "We loaded this geometry into one prototype layer and let the target and distractor's values carry opposite answers. The positions changed with the seed, while slow rotary bands kept the angle changes small. Q/K RMSNorm answered 64/64 pairs per seed. Raw Q/K answered 0/64 in each. These weights were prescribed to make the two score rules disagree.",
        "In the trained proportional-position task, Q/K normalization and raw Q/K both reached 120/120 at length 128 with full YaRN. In the lag-six task at length 64 with familiar distractor distances, seed 11 scored 420 with normalization and 295 with raw Q/K. Seed 17 tied at 420, and seed 23 scored 416 with normalization and 420 with raw Q/K. Training can find solutions that rely on the direction match to different degrees.",
      ],
      sources: [
        { label: "Henry et al., Query-Key Normalization for Transformers", href: "https://aclanthology.org/2020.findings-emnlp.379/" },
        { label: "Zhang and Sennrich, Root Mean Square Layer Normalization", href: "https://arxiv.org/abs/1910.07467" },
      ],
    },
    {
      title: "How many copies of a weaker key could the prototype ignore?",
      paragraphs: [
        "The prototype used the visible-key count in its logarithm. A target has a score 1.2 above each of six distractors. With the query itself visible, there are eight keys. The query's value carries neither answer. Multiply the gap by the natural log of 8 and softmax gives the target about 12 times the weight of one distractor, enough to beat six copies that carry the opposite answer. What happens when there are 126 copies?",
        "For a sixteenfold stretch, the probe's YaRN gain is (1 + 0.1 × ln(16))², about 1.63, in both arms. Keeping the original length multiplier of ln(8) gives the target about 59 times the weight of one copy. Replacing it with ln(128), as in Ken M. Nakanishi's Scalable-Softmax (SSMax), raises that ratio to about 13,300. The two ratios fall on opposite sides of 126.",
        "The one-block probe uses prescribed weights and slow rotary bands to keep the unscaled gap near 1.2. Both arms got 64/64 at length 8 on every seed. At length 128, SSMax got 64/64 and the matched constant multiplier got 0/64 in each seed. The trained lag-one comparison below also isolates the length multiplier. Both trained arms learn a head gain and are evaluated without YaRN.",
      ],
      table: {
        caption: "Lag-one task at length 64 with familiar distractor distances. Each cell counts correct pairs out of 420.",
        headings: ["Attention", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["SSMax", "420", "420", "417"],
          ["Constant-gain softmax", "24", "320", "26"],
        ],
      },
      sources: [
        { label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" },
      ],
    },
    {
      title: "Can position 63 ask the same question as position 15?",
      paragraphs: [
        "Take the question “what is the token one step before me?” During training, “me” is position 15. In the shifted test, it is position 63. The answer stays one step away. Some distractors come from familiar distances. Others are more than 20 positions back, beyond every distance the model saw in training.",
        "Take a rotary band that turns 0.2 radians per token. A four-token gap then produces a relative turn of 0.8 radians. Halve the frequency and the same gap gives 0.4 radians. Fixed RoPE chooses the frequencies in advance. LeRoPE, introduced by Petros Karypis and colleagues, learns a multiplier for each frequency.",
        "We trained both schemes on the same minibatches, alongside a third control that adds a learned vector to each input position. Position 63 receives no training gradient in that table. We evaluate all three schemes without YaRN.",
        "On the far-distractor lag-one split, LeRoPE beat both controls at every seed. The in-window test was much closer, and LeRoPE reached perfect validation earlier in some runs and later in others.",
      ],
      table: {
        caption: "The label stays at lag one, while the distractor is at one of eight unseen lags at length 64. Each cell is out of 240 pairs.",
        headings: ["Position scheme", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["LeRoPE", "218", "240", "239"],
          ["Fixed RoPE", "209", "228", "213"],
          ["Learned absolute positions", "5", "3", "13"],
        ],
      },
      closingParagraphs: [
        "We asked the same question at lag six. With a far distractor, LeRoPE got 229, 235 and 239 out of 240. Fixed RoPE got 229, 193 and 162. The absolute rows got 3, 9 and 6. The three models can solve much of the task while the query sits at position 15. Move it to position 63 and the way they encode distance starts to matter.",
      ],
      sources: [
        { label: "Karypis et al., LeRoPE: Learnable RoPE Frequencies Improve Language Modeling", href: "https://arxiv.org/abs/2607.10134" },
        { label: "Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding", href: "https://arxiv.org/abs/2104.09864" },
      ],
    },
    {
      title: "What if the distances themselves stretch?",
      paragraphs: [
        "At length 8 put the target six steps from the query and the distractor two steps away. At length 128 the same relative slots are 96 and 32 steps away. A rotary band turns through sixteen times the original angle over the longer gap.",
        "Divide the frequency of a slow band by sixteen and it turns through its original angle across the stretched gap. YaRN's NTK-by-parts rule makes that full adjustment in the slowest bands, tapers it across intermediate bands and keeps the fastest bands unchanged. Full YaRN also multiplies the logits before softmax. We scored the original, frequency-adjusted and full recipes on identical prompts.",
      ],
      table: {
        caption: "The full prototype trained at length 8 and evaluated at length 128. Each cell is out of 120 pairs.",
        headings: ["Inference recipe", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["No adaptation", "0", "1", "104"],
          ["NTK-by-parts", "120", "120", "120"],
          ["Full YaRN", "120", "120", "120"],
        ],
      },
      closingParagraphs: [
        "For the SSMax checkpoints, frequency adjustment alone recovered all 120 pairs at length 128 on every seed. The separately trained constant-gain checkpoints got 85, 92 and 100 with frequency adjustment alone. Adding YaRN's logit multiplier brought each to 120.",
      ],
      sources: [
        { label: "Peng et al., YaRN: Efficient Context Window Extension of Large Language Models", href: "https://arxiv.org/abs/2309.00071" },
        { label: "Karypis et al., LeRoPE, Appendix D.2 (Extrapolation Details)", href: "https://arxiv.org/abs/2607.10134v1" },
      ],
    },
    {
      title: "How many attention steps does a signal need?",
      paragraphs: [
        "Draw two lanes of tokens feeding into one query. Each source is four edges from the query, and each attention application can carry information along one edge. After three applications, what changes at the query if you swap the two source symbols?",
        "The query state stays the same, so its prediction is the same for both prompts in a pair. Three stored blocks with three passes through the middle give five applications. The repeat adds the previous pass's raw output at the same token before applying the middle block again. The new attention applications extend the reach across tokens.",
        "With five applications the prototype got 16/16 held-out pairs on every seed. With one middle pass it got 0/16 on the same checkpoints. Reusing the middle weights gave the source symbols time to reach the query.",
      ],
      sources: [
        { label: "Thinking Machines Lab, Introducing Inkling 2 Mini (Looping design)", href: "https://thinkingmachines.ai/news/inkling-2-mini/#looping-design" },
      ],
    },
  ],
};
