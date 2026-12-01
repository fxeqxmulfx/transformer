import type { Article } from "./articles.ts";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "Follow one update through a residual network, then use the modular-division sweep to fix one choice at a time.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 13,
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
        "Each mask is one set of switches. We test each mask at three depths and with three seeds, giving nine runs per mask. We'll use those runs to narrow the choices before moving to the next switch.",
      ],
      maskGrid: true,
    },
    {
      title: "RMSNorm before and after scale",
      paragraphs: [
        "Take an update leaving Down with an RMS of 2. Put RMSNorm before scale so the RMS starts near 1. At depth 128, the multiplier is 1/16, which takes it down to about 0.0625. What reaches the residual addition if we turn on a second RMSNorm right after that?",
        "RMSNorm divides each coordinate by √(r² + ε), where r is the update's root mean square and ε is a small positive constant. When r² is much larger than ε, the divisor is close to r, so the output RMS is close to 1.",
      ],
      normalizationFigure: "residual-norm-order",
    },
    {
      title: "Does residual scaling help?",
      paragraphs: [
        "Keep the placement we just chose. An update leaving Down with an RMS of 2 is brought close to 1 by the first RMSNorm. At depth 128, scale then multiplies it by 1/16. What reaches the addition if we switch that multiplier off?",
        "The multiplier is 1/√(2L), where L is the number of blocks. Change the depth and watch what happens to both rows for the same Down output.",
      ],
      normalizationFigure: "scale-outcomes",
    },
    {
      title: "Should the skip path be normalized?",
      paragraphs: [
        "Take a layer whose incoming state and Down output both have an RMS of 2. With the choices we've kept, the update reaches the addition with an RMS near 0.0625 at depth 128. What happens if we normalize the other input to that sum?",
        "With the skip RMSNorm off, the incoming state goes straight to the addition. With it on, the same state arrives with an RMS near 1. Try a state with an RMS below 1 and see which way the skip RMS moves.",
      ],
      normalizationFigure: "skip-norm-outcomes",
    },
    {
      title: "What if we normalize the sum?",
      paragraphs: [
        "Keep the skip path as it is. Suppose the incoming state has an RMS of 2 and the update has an RMS of about 0.0625. If they point in the same direction, the sum has an RMS of about 2.0625. What will the next block receive if we normalize that sum?",
        "This time, RMSNorm resizes both contributions together. Try making the update point the opposite way. Watch what happens to the sum and then to its normalized version.",
      ],
      normalizationFigure: "post-addition-outcomes",
    },
    {
      title: "Should we normalize the logits?",
      paragraphs: [
        "Suppose three classes get scores of 2, 1, and 0. The first class wins, even though the middle one is correct. Divide all three scores by the same positive number. Which class wins now? What happens to the probability of the middle class?",
        "These scores are called logits. In the experiment, the readout takes the dot product of the final state with each of the 97 class embeddings E[q]. RMSNorm on the logits divides the resulting score vector by one shared number. With the embedding switch on, each of E[a], E[b], and E[q] is normalized when it is read, using that row's own RMS.",
        "Softmax turns scores into probabilities by exponentiating them and dividing by the sum of those exponentials. Try changing the size of all three scores together. What happens to the probability of the correct class in each column?",
      ],
      normalizationFigure: "logits-norm-outcomes",
    },
    {
      title: "Should we normalize the final state?",
      paragraphs: [
        "Suppose the final state is h = (2, 0), and the class rows for A and B are (2, 0) and (1, 1). The dot products give scores of 4 and 2. What happens to these scores if we normalize h before taking the dot products?",
        "Every class uses the same h. Dividing h by one positive number also divides all its scores by that number. Keep the class rows fixed and change the size of h. Which column's scores grow with it?",
      ],
      normalizationFigure: "final-state-outcomes",
    },
    {
      title: "Should we normalize the embedding rows?",
      paragraphs: [
        "Take two rows of the shared embedding table, E[a] = (2, 2) and E[b] = (1, 0). The first has RMS 2 and the second has RMS about 0.707. Later these rows can also be class candidates. Hold the final state at h = (2, 0). Which candidate gets the larger score if both rows are brought close to RMS 1?",
        "At the input the model adds E[a] to a quarter-turn of E[b]. At the readout it scores each candidate q by taking the dot product of h and E[q]. In this sweep a single switch turns RMSNorm on at all three reads. Each row has its own divisor.",
        "Change the length of E[a]. The quarter-turn J leaves the denominator's RMS the same, so the first two rows in the figure show the sizes entering the operand sum. The last rows show how those same embeddings score when we hold h fixed.",
      ],
      normalizationFigure: "embedding-outcomes",
    },
    {
      title: "Should we normalize the operand sum?",
      paragraphs: [
        "Take two vectors whose RMS is exactly 1. When they point in the same direction, their sum has RMS 2. How small can the sum get if you turn one vector?",
        "At the input these two vectors are the normalized reads E[a] and J E[b]. The next switch applies RMSNorm once more, to their sum before the first block. Move the angle toward 180° and see what each setting sends into the stack.",
      ],
      normalizationFigure: "operand-sum-outcomes",
    },
    {
      title: "Should we normalize before ReLU?",
      paragraphs: [
        "Suppose Up produces (2, −1). ReLU sends the positive coordinate through and sets the negative one to zero. Which coordinate survives if we first divide both by their RMSNorm divisor?",
        "The divisor is positive, so the same coordinate survives with a different size. Down is linear and passes that common rescaling along. Follow it to the RMSNorm after Down that we kept earlier.",
      ],
      normalizationFigure: "pre-relu-outcomes",
    },
    {
      title: "Should we normalize the FFN input?",
      paragraphs: [
        "Suppose the state entering a block has RMS 2. One copy goes toward Up and another goes straight toward the addition. If we normalize the FFN input, which path carries the original size into the sum?",
        "This switch resizes the copy that goes to Up. The skip path carries the original state in both columns. Change the incoming RMS and follow the two paths to the addition.",
      ],
      normalizationFigure: "ffn-input-outcomes",
    },
    {
      title: "Should we normalize after ReLU?",
      paragraphs: [
        "Suppose Up produces (2, −1). ReLU takes it to (2, 0). The RMSNorm here sees those two output values, including the zero. What happens to the first entry into Down when the second coordinate starts coming through ReLU?",
        "Move the second Up coordinate through zero. As that coordinate becomes positive, it starts contributing to the divisor for both coordinates. Follow the two cases through Down to the size of the update at the addition.",
      ],
      normalizationFigure: "post-relu-outcomes",
    },
  ],
};
