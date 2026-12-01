import type { Article } from "./articles.ts";
import leanProof from "../../../../src/Transformer/Rotate90/Scale/ProjectedModel.lean?url&no-inline";
import leanForward from "../../../../src/Transformer/Rotate90/Scale/ProjectedForward.lean?url&no-inline";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "Follow one update through a residual network, then use the modular-division sweep to fix one choice at a time.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 8,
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
        "Each mask is one set of switches. We test each mask at three depths and with three seeds, giving nine runs per mask. For each switch we start with the full sweep and pair runs that differ only in that switch.",
      ],
      maskGrid: true,
    },
    {
      title: "Step 1. Should we scale the residual update?",
      paragraphs: [
        "At depth 128, imagine an update with an RMS of 2 about to enter the scale node. With the switch on, the update is multiplied by 1/16, so its RMS becomes 0.125. With the switch off, it stays at 2. What would happen to those two numbers if we used just 32 blocks?",
        "The multiplier is 1/√(2L), where L is the number of blocks. The 128 blocks in our example give √(2 × 128) = 16. To compare the switch in training, we flip only bit 16384. The two runs in each pair use the same depth, seed and every RMSNorm setting.",
      ],
      residualComparison: "scale",
      closingParagraphs: [
        "Can that change which answer the model gives? Take a depth-32 model with every RMSNorm switch off. For the input 0 / 1, give token 0 the unit vector e₁, pointing along the first coordinate, and token 1 the zero vector. Give token 2 the unit vector e₂ along the second coordinate. All other embedding rows are zero. The operand sum starts at e₁.",
        "Let the first 31 blocks write zero. In the last block, Up copies the first coordinate to one inner channel. ReLU passes that 1 through, and Down writes 2e₂. If g is the residual multiplier, the final state is e₁ + 2g e₂. The tied readout takes its dot product with each token's embedding. Token 0 scores 1, token 2 scores 2g, and every other token scores 0. With scale, g = 1/8 and token 0 wins. With scale off, g = 1 and token 2 wins. The two models use exactly the same weights.",
        "Now suppose we can change the weights. For any fixed mask whose Down output goes straight into the multiplier, call the row entering Down h and its matrix D. The scaled write is g(hD) = h(gD). With scale off, multiplying every Down matrix by g therefore gives the same update at the first block. Both models enter the next block in the same state, so the same argument applies there. It carries all the way to the tied readout, even if the mask applies more operations after the multiplier.",
        "The gain is positive, so dividing every Down matrix by g reverses the change of weights. In exact real arithmetic these masks can represent the same functions either way, even though a single set of weights can predict different answers. The paired runs start from the same weights and reach 100% more often with scale on, so we keep it on.",
      ],
      source: { label: "Lean proof", href: leanForward },
    },
    {
      title: "Step 2. Should we normalize after scale?",
      paragraphs: [
        "At depth 128, scale turns an update with RMS 2 into one with RMS 0.125. Suppose we now send it through RMSNorm before adding it to the skip path. How much of that shrinkage reaches the sum? Try the figure at 0.125, then try a write with RMS 2.",
        "Call the RMS entering this node r. RMSNorm divides every coordinate by the same positive number, √(r² + ε), with ε = 10⁻⁵. So the new RMS is r/√(r² + ε), and its square is r²/(r² + ε). The update keeps its direction. At r = 0.125 the result is about 0.9997, while at r = 2 it comes down to about 1.",
        "For the training comparison, flip only bit 8192. Each pair shares the depth, seed and all other switches. The full sweep includes pairs with scale on and pairs with scale off.",
      ],
      residualComparison: "afterScale",
      closingParagraphs: [
        "Can that change the model's answer? Return to the depth-32 example from Step 1. Keep scale at 1/8 and keep the same weights. The skip carries e₁, and the write arriving at the new node is ¼e₂. With the node off, token 0 scores 1 and token 2 scores ¼.",
        "With the node on, only one of the 32 coordinates in the write is nonzero, so its squared RMS is (¼)²/32 = 1/512. RMSNorm divides that write by √(1/512 + 10⁻⁵). The tied readout gives token 2 a score of (¼)/√(1/512 + 10⁻⁵) ≈ 5.64. The skip still gives token 0 a score of 1, and all other scores are zero. Token 2 now wins.",
        "For any input to a block, the normalized write's squared RMS is below 1 because ε is positive. The example shows why a cap on the write's RMS can still let a small write overtake the skip at readout. In the full sweep, more paired runs reached 100% with this RMSNorm off. We leave it off.",
      ],
      source: { label: "Lean proof", href: leanProof },
    },
  ],
};
