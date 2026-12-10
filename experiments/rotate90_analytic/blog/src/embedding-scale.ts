import type { Article } from "./articles.ts";
import leanEmbeddingScale from "../../../../src/Transformer/Rotate90/CapriMicro/EmbeddingScale.lean?url&no-inline";
import leanEmbeddingTraining from "../../../../src/Transformer/Rotate90/CapriMicro/EmbeddingScaleTraining.lean?url&no-inline";
import leanWeightScale from "../../../../src/Transformer/Rotate90/CapriMicro/WeightScale.lean?url&no-inline";
import leanWeightScaleTraining from "../../../../src/Transformer/Rotate90/CapriMicro/WeightScaleTraining.lean?url&no-inline";
import leanRescaling from "../../../../src/Transformer/Grokking/AdamW/Rescaling.lean?url&no-inline";
import leanInvariantGradient from "../../../../src/Transformer/Grokking/AdamW/InvariantGradient.lean?url&no-inline";
import leanCapriInitialization from "../../../../src/Transformer/CapriInitialization/Law.lean?url&no-inline";
import leanCapriInitializationRescaling from "../../../../src/Transformer/CapriInitialization/Rescaling.lean?url&no-inline";

const experimentSource = "https://github.com/fxeqxmulfx/transformer/blob/fb5986a7039181cdc2eb15f83653e37199cd4e52/experiments/rotate90_analytic";

export const embeddingScale: Article = {
  id: "capri-norm-embedding-scale",
  title: "Can we drop the √2 from Capri-Norm’s embeddings? (WIP)",
  lead: "Capri-Micro draws its embedding table with standard deviation √2/√width. Capri-Norm normalizes every row before reading it. Where does the √2 go?",
  topic: "methods",
  createdAt: "2026-12-02T11:37:00Z",
  updatedAt: "2026-12-05T21:27:07Z",
  minutes: 15,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Micro draws each embedding entry with standard deviation 1/√width and multiplies it by √2. The √2 copies the He normal rule of the FFN, but a table lookup has no fan-in for that rule to use.",
        "Capri-Norm reads every row through RMSNorm, which removes the √2 except inside its ε. That ε acts as ε/2. For a row with mean square 1/32, typical at width 32, the normalized row changes by a factor below 1.00008.",
        "Training still sees the √2, as a learning rate. Lean proves, with RMSNorm’s ε set to zero, that AdamW from the √2 table keeps its table weights exactly √2 times those of AdamW from the 1/√width table, if that second run divides the table’s learning rate by √2 and multiplies its decay and Adam ε by √2. The FFN weights of the two runs are identical, and Adam’s two running averages on the table are 1/√2 and 1/2 as large in the √2 run. The table isn’t special: Capri-Norm also normalizes after ReLU and after Down, so the He √2 on those matrices is a learning-rate factor too.",
        "On the GPU the equality can’t hold run by run. Dropping the √2, or changing the learning rate by one part in a million, makes the held-out scores of two runs part within a few epochs. On forty seeds at depths 4 and 8, with peak learning rate 0.05 and 300 epochs, runs without the √2 did as well as three copies of the runs with it, though only differences larger than the copies’ own spread could have shown. So we can drop the √2, as long as we remember it was a learning-rate factor.",
        "Capri-Initialization makes this choice for Capri-Milli’s table, Up and Down. The retrieval experiments use Capri’s original attention initialization. The division grid extends the fan-in rule to attention.",
      ],
      sources: [
        { label: "Lean: the table scale inside RMSNorm", href: leanEmbeddingScale },
        { label: "Lean: training from a rescaled table", href: leanEmbeddingTraining },
        { label: "Lean: every weight scale is a learning-rate factor", href: leanWeightScaleTraining },
      ],
    },
    {
      title: "Where does the √2 come from?",
      paragraphs: [
        "Up, the first FFN matrix, mixes all of the state’s channels into each of its outputs. Down mixes all of the FFN’s channels into each of its own. Every output is a sum with one product per input. That number of inputs is called the fan-in. If each weight has variance 1/fan-in, the size of the sum doesn’t grow with the number of terms. He normal initialization uses 2/fan-in. The extra factor 2 is meant for a matrix whose inputs come out of a ReLU, which zeroes about half of them. That fits Down. Up reads the residual state, where no ReLU has zeroed anything, but Capri-Micro applies the rule to both matrices: 2/width for Up and 2/(FFN width) for Down.",
        "Capri-Micro gives its embedding table variance 2/width too, the variance of Up. Before reading on, try to answer: when the model looks up row 5 of the table, how many inputs does each output mix?",
        "Just one. Write the lookup as a matrix product and the input is a one-hot vector, 96 zeros and a single 1. Each output coordinate is one table entry times 1. The width in 2/width is the length of the row, not a count of inputs, so the argument behind He normal has nothing to say about the table.",
        "In the code the table is drawn with standard deviation 1/√width and then multiplied by √2. Can we just leave the √2 out?",
      ],
      sources: [
        { label: "He et al., Delving Deep into Rectifiers", href: "https://arxiv.org/abs/1502.01852" },
        { label: "Rust draw: the table at standard deviation 1/√width", href: experimentSource + "/src/data.rs#L42" },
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
        "Capri-Norm normalizes the rows wherever it reads them: for the two operands and for the tied readout that scores all 97 answers. So with ε = 0, Lean shows the logits don’t depend on the scale of the table at all.",
      ],
      sources: [
        { label: "Zhang and Sennrich, Root Mean Square Layer Normalization", href: "https://arxiv.org/abs/1910.07467" },
        { label: "Lean: rmsNorm_mul, rows_sqrtTwo and sqrtTwo_factor_bounds", href: leanEmbeddingScale },
        { label: "Lean: capriLogits_zero_embeddingScale", href: leanEmbeddingTraining },
      ],
    },
    {
      title: "Training sees the √2 as a learning rate",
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
        { label: "Loshchilov and Hutter, Decoupled Weight Decay Regularization (AdamW)", href: "https://arxiv.org/abs/1711.05101" },
        { label: "Lean: scalarNativeStep_rescale and coordinateRun_rescale", href: leanRescaling },
        { label: "Lean: partialDeriv_scale and coordinateRun_invariant", href: leanInvariantGradient },
        { label: "Lean: adamW_initialWeights", href: leanEmbeddingTraining },
      ],
    },
    {
      title: "The table isn’t the exception",
      paragraphs: [
        "So far the table looked special, because a lookup has no fan-in. You might reasonably ask whether the √2 on Up and Down is any different. Look at what Capri-Norm does right after each of them.",
        "Up feeds ReLU, and ReLU lets a positive factor straight through: ReLU(2·(−3, 1)) = (0, 2) = 2·ReLU(−3, 1). Right after ReLU comes an RMSNorm, which removes the factor just as it removed the √2 from the rows. Down feeds an RMSNorm of its own. So with ε = 0, Lean proves that the logits ignore a positive factor on the table, another on every Up and another on every Down.",
        "Every step of the last section then applies to every weight. The Capri-Micro initializer is √2 times a draw with the same seeds and variance 1/fan-in: 1/width for the table and for Up, 1/(FFN width) for Down. So the whole run is √2 times a run from that draw, with the shared learning rate divided by √2 and the shared decay and Adam ε multiplied by √2. No group of weights needs settings of its own.",
        "That also settles the factor 2 that He normal meant for Down. In Capri-Norm an RMSNorm stands between ReLU and Down, so there is no shrunken signal for the factor to make up for. On every matrix, the √2 sets a speed.",
      ],
      sources: [
        { label: "Lean: projectedBlock_scaleLayer and capriLogits_zero_blockScale", href: leanWeightScale },
        { label: "Lean: adamW_uniformScale and adamW_initialWeights_fanIn", href: leanWeightScaleTraining },
      ],
    },
    {
      title: "What the proof leaves out",
      paragraphs: [
        "The training equality assumes ε = 0 in every RMSNorm. With ε = 0.00001, in real arithmetic, the stored rows of the two runs start exactly √2 apart, but their normalized rows differ by the factor above. Worse, the loss is no longer blind to the scale of the weights, so the gradient rule fails a little at every step, not only at the first. Lean doesn’t bound how far that carries the runs apart.",
        "The proof works in real arithmetic, and the GPU doesn’t. It rounds forward products to BF16 and computes the backward pass and the AdamW update in FP32. Even the starting point isn’t exact: the initializer multiplies each float32 draw by √2 and rounds the product back to float32. Lean also takes gradients as derivatives, which are zero by convention where the loss has a kink. The CUDA backward pass picks its own value at ReLU’s kink, and we haven’t formalized that choice.",
        "Finally, the trainer uses one learning rate and one Adam ε for every weight, with a separate decay only for the table. That is enough to reproduce a run of the full initializer from the 1/fan-in draw, because the √2 sits on every weight. Dropping the √2 from the table alone while keeping the run would need a table learning rate and a table ε of its own.",
      ],
      sources: [
        { label: "Rust initializer: the √2 rounded to float32", href: experimentSource + "/src/engine/projected.rs#L53-L55" },
      ],
    },
    {
      title: "What happens on the GPU?",
      paragraphs: [
        "Lean leaves two gaps, ε and rounding. How much do they matter? Before reading on, guess: train the same seed twice, with the √2 and without it. How many epochs pass before the two runs get a different number of held-out answers right?",
        "We trained Capri-Norm at width 32 with an FFN of width 32 and four or eight blocks, on seeds 101 to 140. Each run had 300 epochs of ten updates under AdamW with betas 0.9 and 0.98, decay 0.01 and Adam ε 10⁻⁸. The learning rate warms up to 0.05 over the first 100 updates, holds, and falls to zero along a cosine over the last 300. One arm keeps the √2 and the other drops it, with the same draws. To see how far a change that can’t matter moves a run, two more copies of the √2 arm multiply the learning rate by 1 + 10⁻⁶ and 1 − 10⁻⁶.",
      ],
      table: {
        caption: "Forty seeds per depth. The median counts a run that never reached 100% as slower than every other run.",
        headings: ["Run", "Depth 4: reached 100%", "Depth 4: median epoch", "Depth 8: reached 100%", "Depth 8: median epoch"],
        rows: [
          ["√2 kept", "38 / 40", "112", "39 / 40", "80"],
          ["√2 kept, learning rate × (1 + 10⁻⁶)", "39 / 40", "87.5", "39 / 40", "62"],
          ["√2 kept, learning rate × (1 − 10⁻⁶)", "39 / 40", "154", "39 / 40", "74.5"],
          ["√2 dropped", "38 / 40", "124", "40 / 40", "70.5"],
        ],
      },
      closingParagraphs: [
        "Changing the learning rate by one part in a million moved the median at depth 4 from 112 to 87.5 in one direction and to 154 in the other. The runs without the √2 land inside the spread of three runs that differ by nothing that matters, at both depths. These runs can’t see the √2. They cover only depths 4 and 8 at a peak learning rate of 0.05 and 300 epochs. Capri-Norm itself was screened at depths 32 to 128 with a learning rate that rises to 0.1 over ten updates and then stays there, and we haven’t made this comparison there. And the resolution is coarse: at depth 4 the three copies already span medians from 87.5 to 154, so a smaller effect would not show.",
        "Why so noisy? Compare the held-out counts seed by seed. The two learning-rate copies first score differently from the √2 run after 1 to 7 epochs. The run without the √2 first scores differently after 0 to 4. Equal counts can hide different answers, so the runs may part even earlier. In two seeds at each depth the run without the √2 differs before any training at all. The two runs don’t normalize alike: rows scaled by √2 and normalized with ε behave like unscaled rows normalized with ε/2, so the run that keeps the √2 in effect has half the ε. That and the rounding of the √2 already flip an answer. Everywhere else, training amplifies a tiny difference until the runs stop tracking each other, so on the GPU the equivalence can hold only in distribution, never run by run. That answers the ε question in practice: whatever drift ε adds, the runs separate within a few epochs anyway.",
        "Even the exact equivalent behaves this way. Divide every initial weight by √2, divide the learning rate by √2, and multiply the decay and Adam ε by √2. On seeds 11, 17 and 23 at both depths, those curves leave the √2 run’s after 1 to 7 epochs, just like the copies, and all six runs reach 100%.",
      ],
      sources: [
        { label: "Forty-seed rerun: protocol, results and commands", href: experimentSource + "/README.md#L1906-L1970" },
        { label: "Lean: adamW_initialWeights_fanIn", href: leanWeightScaleTraining },
      ],
    },
    {
      title: "How does Capri-Initialization pick the starting scales?",
      paragraphs: [
        "Imagine a Capri-Milli with 32 residual channels and 64 channels inside the FFN. Up combines 32 inputs to produce each output. How many inputs does Down combine?",
        "Sixty-four. Give each weight variance equal to one divided by the number of inputs it combines. Up gets 1/32 and Down gets 1/64. The tied table is a lookup, so we choose 1/32 based on its row width. This is the starting recipe called Capri-Initialization.",
      ],
      table: {
        caption: "The Gaussian entries are independent and centered at zero. D is the residual width and H is the FFN width.",
        headings: ["Parameters", "Initial draw", "Example with D = 32 and H = 64"],
        rows: [
          ["Tied embeddings and Up", "Variance 1/D", "1/32"],
          ["Down", "Variance 1/H", "1/64"],
          ["Q, K, V and attention output in retrieval", "Standard deviation 0.02", "0.02"],
          ["Q, K, V and attention output in the division grid", "Variance 1/D", "1/32"],
          ["Learned SSMax head gain s", "Start at 1", "1"],
          ["LeRoPE log-frequency offsets", "Start at 0", "0"],
        ],
      },
      closingParagraphs: [
        "With the current Capri-Milli v1 rule, the initial s = 1 gives a score multiplier of ln(n + e) on zero-based query row n. The first row starts at ln(e) = 1 and the second at ln(1 + e) ≈ 1.3133.",
        "Take a draw with the original attention standard deviation and multiply its table, Up and Down by √2. Lean proves this gives Capri’s He initialization law. At the original RMSNorm ε of 10⁻⁵, the larger weights give the same Capri-Milli logits as the smaller weights at ε = 5 × 10⁻⁶ in the table, post-ReLU and post-Down norms. The identity holds through replay and full YaRN. Q/K normalization uses its own ε.",
        "For training, Lean sets those three RMSNorm epsilons to zero. To match the He trajectory with the smaller draws, divide the learning rate for the table, Up and Down by √2 and multiply their weight decay and Adam ε by √2. The comparison uses the same attention settings on both sides. The GPU comparison above was on Capri-Micro. The Capri-Milli attention tests use Capri-Initialization in every arm.",
      ],
      relatedArticle: "capri-milli-attention-ablations",
      sources: [
        { label: "Lean weight law and the He coupling", href: leanCapriInitialization },
        { label: "Lean proofs for Capri-Milli logits and AdamW", href: leanCapriInitializationRescaling },
      ],
    },
    {
      title: "How many inputs go into one query coordinate?",
      paragraphs: [
        "Split a 32-channel state into two attention heads of width 16. Before reading on, how many input channels does the projection combine to produce one query coordinate?",
        "Thirty-two. Each query coordinate can read the entire state. The same count applies to the key and value projections. At the output, the projection reads both 16-channel heads together, so it has 32 inputs too. The division grid uses independent zero-mean Gaussian weights of variance 1/32 in all four projections. At width D that gives 1/D. SSMax starts with a head scale of one, and the LeRoPE offsets start at zero.",
        "If the input has RMS one, one such projection produces coordinates whose expected squares are one over initialization draws. Inside attention, the values are mixed across tokens before the output projection. Their size then depends on how the weights of that sum are distributed. This gives us a reason to test the size of the attention write separately from the FFN write.",
      ],
      sources: [
        { label: "Lean: the attention fan-in weight law and its marginals", href: leanCapriInitialization },
      ],
    },
    {
      title: "So can we drop it?",
      paragraphs: [
        "Yes. The √2 was never a statement about how large the signal is, because RMSNorm erases that. It sets how fast the table learns.",
        "Drop it and keep the initialization sweep’s peak learning rate of 0.05, and each Adam step moves an entry by about the same amount, but the entries start smaller. Measured in the table’s initial standard deviation at width 32, a step of 0.05 is 0.05·√32 ≈ 0.28 at 1/√32 and 0.20 at √2/√32. On forty seeds at depths 4 and 8 that difference didn’t show, though these runs can only see large effects. In Capri-Micro’s Capri-Norm stack every matrix sits in front of an RMSNorm, so every number we draw at is really a speed, and it deserves to be chosen as one.",
      ],
    },
  ],
};
