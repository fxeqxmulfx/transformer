import type { Article } from "./articles.ts";
import leanEmbeddingScale from "../../../../src/Transformer/Rotate90/CapriMicro/EmbeddingScale.lean?url&no-inline";
import leanEmbeddingTraining from "../../../../src/Transformer/Rotate90/CapriMicro/EmbeddingScaleTraining.lean?url&no-inline";
import leanRescaling from "../../../../src/Transformer/Grokking/AdamW/Rescaling.lean?url&no-inline";
import leanInvariantGradient from "../../../../src/Transformer/Grokking/AdamW/InvariantGradient.lean?url&no-inline";

const experimentSource = "https://github.com/fxeqxmulfx/transformer/blob/f64c08b6e/experiments/rotate90_analytic";

export const embeddingScale: Article = {
  id: "capri-norm-embedding-scale",
  title: "Can we drop the √2 from Capri-norm’s embeddings?",
  lead: "Capri-micro draws its embedding table with standard deviation √2/√width. Capri-norm normalizes every row before reading it. Where does the √2 go?",
  topic: "methods",
  createdAt: "2026-12-02T11:45:00Z",
  updatedAt: "2026-12-02T11:45:00Z",
  minutes: 9,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-micro draws each embedding entry with standard deviation 1/√width and multiplies it by √2. The √2 copies the He normal rule of the FFN, but a table lookup has no fan-in for that rule to use.",
        "Capri-norm reads every row through RMSNorm, which removes the √2 except inside its ε. That ε acts as ε/2. For a row with mean square 1/32, typical at width 32, the normalized row changes by a factor below 1.00008.",
        "Training still sees the √2. Lean proves, with RMSNorm’s ε set to zero, that AdamW from the √2 table is exactly √2 times AdamW from the 1/√width table whose learning rate is divided by √2 and whose decay and Adam ε are multiplied by √2. So we can drop the √2, as long as we remember it was a learning-rate factor.",
      ],
      sources: [
        { label: "Lean: the table scale inside RMSNorm", href: leanEmbeddingScale },
        { label: "Lean: training from a rescaled table", href: leanEmbeddingTraining },
      ],
    },
    {
      title: "Where does the √2 come from?",
      paragraphs: [
        "Up, the first FFN matrix, mixes all of the state’s channels into each of its outputs. Down mixes all of the FFN’s channels into each of its own. Every output is a sum with one product per input. That number of inputs is called the fan-in. If each weight has variance 1/fan-in, the size of the sum doesn’t grow with the number of terms. He normal initialization uses 2/fan-in, and the extra factor 2 makes up for the half of its inputs that a ReLU zeroes. Capri-micro applies the rule to both matrices: 2/width for Up and 2/(FFN width) for Down.",
        "Capri-micro gives its embedding table variance 2/width too, the variance of Up. Before reading on, try to answer: when the model looks up row 5 of the table, how many inputs does each output mix?",
        "Just one. Write the lookup as a matrix product and the input is a one-hot vector, 96 zeros and a single 1. Each output coordinate is one table entry times 1. The width in 2/width is the length of the row, not a count of inputs, so the argument behind He normal has nothing to say about the table.",
        "In the code the table is drawn with standard deviation 1/√width and then multiplied by √2. Can we just leave the √2 out?",
      ],
      sources: [
        { label: "Rust initializer: FFN variances and the √2 on the table", href: experimentSource + "/src/engine/projected.rs#L40-L61" },
      ],
      relatedArticle: "normalization-order-and-residual-scaling-matter",
    },
    {
      title: "RMSNorm hides the √2",
      paragraphs: [
        "Take a two-channel row, (0.15, 0.2). Its mean square is (0.0225 + 0.04)/2 = 1/32, exactly what we expect at width 32 from a row drawn with standard deviation 1/√32. RMSNorm divides the row by the square root of its mean square, about 0.177, and returns about (0.849, 1.131).",
        "Now multiply the row by √2 to get about (0.212, 0.283). Before reading on, what does RMSNorm return now?",
        "The same pair. The mean square doubles to 1/16, so its square root grows by √2, and the two factors of √2 cancel.",
        "The real model adds ε = 0.00001 under the square root, and that changes the bookkeeping slightly. For a positive number c, RMSNorm(c·x) = x / √(mean(x²) + ε/c²). Read it as: x divided by the square root of its mean square plus ε over c squared. With c = √2, ε/c² is ε/2. So the √2 survives only as a halved ε.",
        "For our row that is √(1/32 + 0.00001) against √(1/32 + 0.000005). The normalized row with the √2 is larger by a factor of about 1.00008. Lean gives the exact factor, √(ε + m)/√(ε/2 + m) for a row with mean square m, and shows that its square is at most 1 + ε/(2m).",
        "Capri-norm normalizes the rows wherever it reads them: for the two operands and for the tied readout that scores all 97 answers. So with ε = 0, Lean shows the logits don’t depend on the scale of the table at all.",
      ],
      sources: [
        { label: "Lean: rmsNorm_mul, rows_sqrtTwo and sqrtTwo_factor_bounds", href: leanEmbeddingScale },
        { label: "Lean: capriLogits_zero_embeddingScale", href: leanEmbeddingTraining },
      ],
    },
    {
      title: "Training can tell the difference",
      paragraphs: [
        "On the surface the √2 now looks dead. But a training step doesn’t change the normalized row. It changes the stored one.",
        "Picture the row (3, 4), with length 5, and √2 times it, with length about 7.07. Both point the same way. Push each sideways by 0.1. The short arrow turns by about 0.020 radians and the long one by about 0.014, a ratio of about 1/√2. Anything the model computes from the direction changes 1/√2 as fast when we push the longer arrow, so the gradient with respect to the longer row is 1/√2 as large.",
        "AdamW turns gradients into steps in a particular way. The step is the learning rate times a running average of gradients, divided by a small ε plus the square root of a running average of squared gradients. Shrink every gradient by 1/√2. The gradient average shrinks by 1/√2, the squared-gradient average by 1/2, and its square root by 1/√2 again. Apart from ε, the ratio and so the step stay the same. The same step on an arrow √2 times longer turns it 1/√2 as far. That is what a learning rate 1/√2 as large would do to the short arrow.",
        "Two loose ends make the equivalence exact. Weight decay multiplies each weight by 1 − learning rate × decay. If we divide the learning rate by √2, we must multiply the decay by √2 to keep that product. Adam’s ε sits next to the square root of the squared-gradient average, which is 1/√2 as large in the long-arrow run, so ε counts √2 times as much there. To match it, the short-arrow run multiplies its ε by √2.",
      ],
      table: {
        caption: "Two AdamW runs that stay equal: at every step the first table is √2 times the second, and the FFN weights are identical. Proved in Lean in real arithmetic, with RMSNorm’s ε set to zero.",
        headings: ["Setting", "Table drawn at √2/√width", "Table drawn at 1/√width"],
        rows: [
          ["Table learning rate", "η", "η/√2"],
          ["Table weight decay", "λ", "√2·λ"],
          ["Adam ε on the table", "ε", "√2·ε"],
          ["FFN settings", "unchanged", "unchanged"],
        ],
      },
      closingParagraphs: [
        "Lean proves one AdamW step on a coordinate √2 times larger, with a gradient √2 times smaller, and then whole runs by induction. It also proves the gradient rule for every loss that ignores the table’s scale. The loss may change at every step, so the equality holds for any minibatch order.",
      ],
      sources: [
        { label: "Lean: scalarNativeStep_rescale and coordinateRun_rescale", href: leanRescaling },
        { label: "Lean: partialDeriv_scale and coordinateRun_invariant", href: leanInvariantGradient },
        { label: "Lean: adamW_initialWeights", href: leanEmbeddingTraining },
      ],
    },
    {
      title: "What the proof leaves out",
      paragraphs: [
        "The training equality assumes ε = 0 in every RMSNorm. At ε = 0.00001 the two runs start with rows that differ by the factor above, and we have not bounded how far that difference can grow over training.",
        "The proof works in real arithmetic. The GPU rounds forward products to BF16 and computes the backward pass in FP32, and that rounding is not modeled. Lean also takes gradients as derivatives, which are zero by convention where the loss has a kink. The CUDA backward pass picks its own value at ReLU’s kink, and we haven’t formalized that choice.",
        "Finally, the trainer uses one learning rate and one Adam ε for every weight, with a separate decay only for the table. Reproducing a √2 run from a 1/√width table would need a table learning rate and a table ε of its own.",
      ],
    },
    {
      title: "So can we drop it?",
      paragraphs: [
        "Yes. The √2 was never a statement about how large the signal is, because RMSNorm erases that. It sets how fast the table learns.",
        "Drop it and keep the shared learning rate of 0.1, and each Adam step moves an entry by about the same amount, but the entries start smaller. Measured in the table’s initial standard deviation at width 32, a step of 0.1 is 0.1·√32 ≈ 0.57 at 1/√32 and 0.40 at √2/√32. For a normalized table, the number we draw at is really a speed, so it deserves to be chosen as one.",
      ],
    },
  ],
};
