import type { Article } from "./articles.ts";
import experiment from "../../README.md?url&no-inline";
import leanCapriNorm from "../../../../src/Transformer/Rotate90/CapriMicro/CapriNorm.lean?url&no-inline";

export const capriInitialization: Article = {
  id: "initializing-capri-norm",
  title: "How should we initialize Capri-norm?",
  lead: "Divide two vectors by their own size and they can become almost indistinguishable. What happens when you take a training step from each one?",
  topic: "experiments",
  createdAt: "2026-12-02T10:30:00Z",
  updatedAt: "2026-12-02T10:30:00Z",
  minutes: 7,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "At depth eight, Capri-norm with He normal FFN weights and Gaussian embeddings of variance 1/32 solved all three held-out splits by epoch 47. At depth four, the fastest recipe across all three seeds gave the embeddings variance 2/32 and both FFN matrices variance 1/32. It solved all three by epoch 50.",
        "Rescaling the FFN changed the starting loss by less than 0.001 within each seed, yet on one seed a rescaling stretched the run from 42 epochs to 107. Two sets of weights can start at almost the same loss and train at different speeds.",
      ],
    },
    {
      title: "Can you hide the scale of a weight?",
      paragraphs: [
        "Put the two numbers (3, 4) into a vector. Square them, average the squares and take the square root. You get √12.5, about 3.54. Divide both numbers by that size and you get about (0.85, 1.13). This operation is called root mean square normalization, or RMSNorm.",
        "Before reading on, try the same operation on (0.75, 1). The vector is four times smaller. What happens to its normalized coordinates?",
        "The divisor is four times smaller too, so both vectors give the same pair. Think of them as two arrows on the same ray. The operation places both arrows at the same distance from the origin.",
        "The real model adds ε = 0.00001 under the square root. If you multiply a vector x by a positive number c, then RMSNorm(cx) = x / √(mean(x²) + ε/c²). Read the denominator as the square root of the average squared entry of x plus epsilon divided by the square of the scale. For c = 1/4, epsilon counts sixteen times as much. The two arrows still come out almost the same when the average squared entry is large compared with that term.",
      ],
    },
    {
      title: "Where do the weights enter?",
      paragraphs: [
        "The test is division modulo 97. Each seed hides 4,656 equations and trains on the other 4,656. A model that gets 100% has answered every hidden equation correctly at an evaluation.",
        "Start with two rows from the shared embedding table, one for each operand. Normalize each row, turn the denominator's row by a quarter-turn in each pair of channels, and add. In each block, Up maps the state to a new vector. ReLU keeps positive coordinates and zeros the rest. A normalization follows ReLU. Down maps back to the state's width and its output gets another normalization. The block scales that vector and adds it to the state. At the end the scores are dot products with the same normalized rows we started with.",
        "Try to follow a positive rescaling of Up through the block. ReLU sends twice its input to twice its output. The normalization after ReLU then absorbs most of the change. The same reasoning applies to Down, and each embedding row has its own divisor. The cancellation is exact in real arithmetic with epsilon set to zero wherever the vectors being normalized are nonzero. The GPU uses BF16 operands for the forward matrix products in these blocks.",
      ],
      relatedArticle: "normalization-order-and-residual-scaling-matter",
      sources: [{ label: "Capri-norm forward equations in Lean", href: leanCapriNorm }],
    },
    {
      title: "The first training step can tell them apart",
      paragraphs: [
        "Imagine two vectors with lengths 1 and 4 pointing the same way. Give both the same sideways nudge, of length 0.1. Which turns farther? The short vector turns by about 5.7°, and the long one by about 1.4°. The ratio of the step size to the weight size matters even when the model reads a normalized direction.",
        "There is an algebraic version. In the idealized scale-invariant case, rescaling one weight group by c divides its gradient by c. AdamW divides a running gradient average by a running measure of gradient size. When its epsilon is negligible, much of that gradient rescaling cancels too. Comparable absolute steps can then produce very different relative steps. This suggests a way scale can affect training even when it barely changes the initial loss.",
        "Zero is a special case. If both Up and Down are zero, Down receives a zero activation, and the gradient going back to Up is multiplied by the zero Down matrix. The two projections stay at zero under this AdamW rule, which starts its moments at zero and shrinks weights multiplicatively. The embeddings can still move. The all-zero FFN is a control with no learned residual writes.",
      ],
    },
    {
      title: "Twenty ways to start",
      paragraphs: [
        "We used 32 channels in the state and in each FFN, with eight blocks and the same Capri-norm placements throughout. Start by drawing centered Gaussian weights. Each embedding coordinate has variance 1/32, and each entry of Up and Down has variance 2/32. That choice for the FFN is called He normal. Xavier normal in these square matrices reduces the FFN variance to 1/32.",
        "We reran all twenty Capri-mini initialization recipes. A change to the FFN applies to both Up and Down. A change to the embeddings keeps the FFN draw fixed. Within each seed, all the variants train on the same batches in the same order with the same AdamW settings. We check the hidden half of the table after every epoch of ten updates and allow 200 epochs.",
        "Find seed 17 in the table. The He normal baseline and the quarter-scale FFN start at cross-entropies of 31.38316 and 31.38333 nats per held-out equation. Cross-entropy averages minus the natural logarithm of the probability assigned to the correct answer. How similar would you expect their times to be? One finishes in 42 epochs and the other in 107. Across all five positive FFN rescalings and the baseline, the spread in starting loss is under 0.001 on each seed.",
      ],
      table: {
        caption: "Selected runs at depth eight. Entries give the first epoch with every held-out answer correct. A fraction gives the best count within the budget.",
        headings: ["Initialization", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["He normal", "47", "42", "44"],
          ["Xavier normal", "78", "35", "179"],
          ["Orthogonal FFN", "51", "84", "46"],
          ["FFN × 1/16", "49", "63", "86"],
          ["FFN × 1/4", "45", "107", "94"],
          ["FFN × 4", "60", "80", "117"],
          ["Embeddings × 1/4", "139", "99", "1,110/4,656"],
          ["Equal-RMS embedding rows", "41", "85", "48"],
          ["Zero FFN", "91/4,656", "90/4,656", "85/4,656"],
        ],
      },
      closingParagraphs: [
        "Fifty-one of the 60 runs reached 100%, and 15 of the 20 recipes solved all three seeds. Xavier normal supplied the fastest individual run at epoch 35. If you have to wait for the last seed to finish, He normal finishes first at epoch 47. That comparison belongs to this model, this optimizer and these three seeds.",
      ],
    },
    {
      title: "What changes with depth?",
      paragraphs: [
        "Suppose we double the embedding variance and halve the FFN variance. At depth eight, that moves the last perfect score from epoch 47 to 105. Before looking at the four-block runs, would you expect the same change to slow them down?",
        "We crossed the two variances, 1/32 and 2/32, at both depths, and also tested uniform, equal-RMS and random-sign embedding rows. The follow-up kept the peak learning rate and decay fixed and allowed 300 epochs at both depths. The cooldown still occupied the last tenth of the budget.",
      ],
      table: {
        caption: "First perfect epochs for seeds 11, 17 and 23 in the four Gaussian recipes.",
        headings: ["Embedding variance", "FFN variance", "Depth four", "Depth eight"],
        rows: [
          ["1/32", "2/32", "156, 116, 122", "47, 42, 44"],
          ["1/32", "1/32", "54, 91, 79", "78, 35, 179"],
          ["2/32", "2/32", "76, 141, 83", "52, 95, 58"],
          ["2/32", "1/32", "45, 40, 50", "49, 88, 105"],
        ],
      },
      closingParagraphs: [
        "At depth four the last seed finishes at epoch 50 with the swapped variances. It takes 156 epochs with the original variances. The order reverses, even though both stacks normalize in the same places. These runs stop at the first perfect evaluation, so the numbers describe when the models first solve their splits.",
        "Come back to the two arrows. A forward pass can place them almost on top of each other. A training step pulls each arrow away from its own starting point. How far should that step turn an embedding row or an FFN matrix? That question remains even after we choose where to normalize.",
      ],
      sources: [{ label: "Full results and commands to reproduce the experiments", href: experiment }],
    },
  ],
};
