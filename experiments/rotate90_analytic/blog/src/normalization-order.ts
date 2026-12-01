import type { Article } from "./articles.ts";
import leanProof from "../../../../src/Transformer/Rotate90/Scale/ProjectedModel.lean?url&no-inline";
import leanForward from "../../../../src/Transformer/Rotate90/Scale/ProjectedForward.lean?url&no-inline";
import leanSkip from "../../../../src/Transformer/Rotate90/Scale/ProjectedSkip.lean?url&no-inline";
import leanPostNorm from "../../../../src/Transformer/Rotate90/Scale/ProjectedPostNorm.lean?url&no-inline";
import leanPostNormWitness from "../../../../src/Transformer/Rotate90/Scale/ProjectedPostNormWitness.lean?url&no-inline";
import leanLogits from "../../../../src/Transformer/Rotate90/Scale/ProjectedLogitNorm.lean?url&no-inline";
import leanFinalState from "../../../../src/Transformer/Rotate90/Scale/ProjectedFinalNorm.lean?url&no-inline";
import leanEmbeddingRows from "../../../../src/Transformer/Rotate90/Scale/ProjectedEmbeddingNorm.lean?url&no-inline";
import leanFirstEight from "../../../../src/Transformer/Rotate90/Scale/ProjectedFirstEight.lean?url&no-inline";
import leanFfnInput from "../../../../src/Transformer/Rotate90/Scale/ProjectedFfnInputNorm.lean?url&no-inline";
import leanFirstNine from "../../../../src/Transformer/Rotate90/Scale/ProjectedFirstNine.lean?url&no-inline";
import leanOperandSum from "../../../../src/Transformer/Rotate90/Scale/ProjectedOperandSumNorm.lean?url&no-inline";
import leanFirstTen from "../../../../src/Transformer/Rotate90/Scale/ProjectedFirstTen.lean?url&no-inline";
import leanAfterRelu from "../../../../src/Transformer/Rotate90/Scale/ProjectedAfterReluNorm.lean?url&no-inline";
import leanFirstEleven from "../../../../src/Transformer/Rotate90/Scale/ProjectedFirstEleven.lean?url&no-inline";
import leanPreRelu from "../../../../src/Transformer/Rotate90/Scale/ProjectedPreReluNorm.lean?url&no-inline";
import leanFirstTwelve from "../../../../src/Transformer/Rotate90/Scale/ProjectedFirstTwelve.lean?url&no-inline";
import leanCapriNorm from "../../../../src/Transformer/Rotate90/CapriMicro/CapriNorm.lean?url&no-inline";

export const normalizationOrder: Article = {
  id: "normalization-order-matters",
  title: "Normalization order and residual scaling",
  lead: "capri-norm is mask 675 of capri-micro. Follow one update through the model and see how twelve choices about normalization and scale led to this configuration.",
  topic: "experiments",
  date: "2026-12-01",
  minutes: 30,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "capri-norm is mask 675 of capri-micro, a width-32 ReLU model for division modulo 97. It normalizes the shared embedding rows, the activations after ReLU, and the output of Down. Each block adds its write with a scale of 1/√(2L) at depth L.",
        "Within 1,000 updates, capri-norm reached 100% held-out accuracy in 8 of 9 runs across three seeds and depths 32, 64, and 128. On the same seed and depth pairs, the best of the twelve preset variants for each layout reached 2 of 9 for Pre-Norm, 0 of 9 for Post-Norm, and 5 of 9 for Peri-Norm.",
        "Masks 675 and 691 each reached 100% held-out accuracy in 81 of 90 runs within 10,000 updates. In the 74 pairs where both succeeded, they averaged 1,123.1 and 1,123.6 updates, respectively. We chose 675 because disabling RMSNorm before ReLU saves work in both CUDA passes. Lean verifies the forward equations and proves that the sum of squared RMS values of the residual writes is below ½.",
      ],
      sources: [{ label: "Lean proof of the capri-norm forward pass", href: leanCapriNorm }],
    },
    {
      title: "Can capri-norm fill the blank cells?",
      paragraphs: [
        "Cover the answer to 1 / 2 mod 97. What number could you double to get a remainder of 1? Forty-nine works because 2 × 49 is 98, one past 97.",
        "Now hide half of the 9,312 answers in that table. Can a network fill in the rest? We train capri-micro on 4,656 examples and ask it to predict the other 4,656. The seed determines how the table is shuffled before the split.",
        "capri-micro is a width-32 ReLU model. It adds the numerator's embedding to a quarter-turn of the denominator's embedding and passes the result through each block once, in order. In capri-norm, the model normalizes the shared embedding rows it reads, the activations just after ReLU, and the output of Down. Each block scales that output before adding it to the state.",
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
        "The graph opens on capri-norm, mask 675. Follow the two paths into Residual addition. The branch on the left normalizes after ReLU and after Down, then scales the update. The skip carries the state straight to the addition. Toggle Before ReLU to see mask 691, or use the capri-norm button to return to 675.",
        "Each mask is one set of switches. The results beside the graph come from the original sweep of three seeds at each of three depths, capped at 1,000 updates. We pair runs that differ only in the switch under study. The later steps follow the retained masks for as many as 10,000 updates.",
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
      sources: [{ label: "Lean proof", href: leanForward }],
    },
    {
      title: "Step 2. Should we normalize after scale?",
      paragraphs: [
        "Suppose a write has an RMS of 0.125 just after the scale node. If we apply RMSNorm before adding it to the skip path, how large is the write at the sum? Try the figure at 0.125, then try a write with RMS 2.",
        "Call the RMS entering this node r. RMSNorm divides every coordinate by the same positive number, √(r² + ε), with ε = 10⁻⁵. So the new RMS is r/√(r² + ε), and its square is r²/(r² + ε). The update keeps its direction. At r = 0.125 the result is about 0.9997, while at r = 2 it comes down to about 1.",
        "For the training comparison, flip only bit 8192. Each pair shares the depth, seed and all other switches. The full sweep includes pairs with scale on and pairs with scale off.",
      ],
      residualComparison: "afterScale",
      closingParagraphs: [
        "Can that change the model's answer? Take a width-32, depth-32 model with gain 1/8 and a tied embedding table. Token 0 has the first coordinate vector e₁, token 2 has the second coordinate vector e₂, and every other row is zero. The input 0 / 1 starts at e₁. Let the first 31 blocks write zero and let the last block write 2e₂ before scale. The skip carries e₁ and the scaled write is ¼e₂. With RMSNorm after scale off, token 0 scores 1 and token 2 scores ¼.",
        "With the node on, only one of the 32 coordinates in the write is nonzero, so its squared RMS is (¼)²/32 = 1/512. RMSNorm divides that write by √(1/512 + 10⁻⁵). The tied readout gives token 2 a score of (¼)/√(1/512 + 10⁻⁵) ≈ 5.64. The skip still gives token 0 a score of 1, and all other scores are zero. Token 2 now wins.",
        "For any input to a block, the normalized write's squared RMS is below 1 because ε is positive. The example shows why a cap on the write's RMS can still let a small write overtake the skip at readout. In the full sweep, more paired runs reached 100% with this RMSNorm off. We leave it off.",
        "Within the same sweep, the pairs with depth scaling give 732 perfect runs with this RMSNorm off and 53 with it on. The pairs with unit gain give 51 and 66. Each pair still changes only the normalization after scale.",
      ],
      sources: [{ label: "Lean proof", href: leanProof }],
    },
    {
      title: "Step 3. Should we normalize the Down output?",
      paragraphs: [
        "Suppose Down returns an update with RMS 2. Set the multiplier to 1/16 for both branches. If we send the update straight to scale, its RMS becomes 0.125. What if we apply RMSNorm first? Try the same comparison with a Down output whose RMS is 0.25.",
        "Let r be the RMS leaving Down and g the fixed multiplier. With RMSNorm off, the RMS just after scale is gr. With it on, RMSNorm first divides by √(r² + ε), where ε = 10⁻⁵. The RMS just after scale is gr/√(r² + ε), and its square is g²r²/(r² + ε). For any positive g and ε, that RMS stays below g. In the example with r = 2, it is about 0.0625.",
        "To compare training runs, flip only bit 512. Each pair shares the depth, seed and all other settings. We use every pair in the sweep, including both settings of the scale switch.",
      ],
      residualComparison: "beforeScale",
      closingParagraphs: [
        "Could this switch change the model's answer at fixed weights? Use a width-32, depth-32 model with the multiplier fixed at 1. For the input 0 / 1, give token 0 the unit vector e₁, token 1 the zero vector, and token 2 the unit vector e₂. The two unit vectors point along the first and second coordinates. All other embedding rows are zero, so the initial state is e₁.",
        "Let the first 31 blocks write zero. In the last block, Up copies the first coordinate, ReLU passes it through, and Down writes ½e₂. The tied readout scores token 0 at 1 and token 2 at ½ when Down's RMSNorm is off. With it on, the write's squared RMS before normalization is (½)²/32 = 1/128. Token 2 now scores (½)/√(1/128 + 10⁻⁵) ≈ 5.65. Token 0 still scores 1, and every other token scores zero. The prediction changes from token 0 to token 2.",
        "The two models in the example differ only at Down's RMSNorm. Across the paired training runs, enabling this switch yields more perfect runs at each depth. We choose to enable it.",
      ],
      sources: [{ label: "Lean proof", href: leanProof }],
    },
    {
      title: "Step 4. Should we normalize the skip path?",
      paragraphs: [
        "Imagine an incoming state with RMS 2 and an FFN write with RMS 0.25. The state forks into the skip and FFN paths. If we apply RMSNorm on the skip path, which number at the addition changes? Try the figure at RMS 2 and then at 0.25.",
        "Call the incoming state x and the write w. Let r be the RMS of x and d = √(r² + ε), with ε = 10⁻⁵. With skip RMSNorm off, the sum is x + w. With it on, the sum is x/d + w. Subtract the two sums and we get (1/d − 1)x. The skip RMS moves from 2 to about 1 in the example. For the same block input, the FFN write stays at 0.25.",
        "For the training comparison, flip only bit 8. Each pair shares its depth, seed and all other switches. The result counts every pair in the sweep.",
      ],
      residualComparison: "skip",
      closingParagraphs: [
        "Does rescaling the skip alone ever change the predicted token? Take a width-32 model with 32 blocks, unit gain and ε = 10⁻⁵. Keep every other RMSNorm switch off. Let p = √(32(1 − ε)). Give token 0 the vector p e₁ and token 2 the vector p e₂ along the first two axes. Every other row is zero. The input 0 / 1 starts at p e₁. Its squared RMS is p²/32 = 1 − ε, so the skip divisor is exactly 1. The first 30 blocks write zero and both settings carry the same state through them.",
        "The penultimate block writes p e₁, so the last block starts at 2p e₁ in both settings. Choose its FFN weights to write (3/2)p e₂. With the skip norm off, the tied readout scores token 0 at 2p² and token 2 at (3/2)p². Token 0 wins.",
        "With the skip norm on, its divisor in that last block is √(ε + 4p²/32) = √(4 − 3ε), which is greater than 4/3. So the score of token 0 drops below (3/2)p², while token 2 still scores (3/2)p². All other tokens score zero. The model now predicts token 2 at the same weights.",
        "More paired runs reach perfect accuracy with this switch off at every tested depth. We leave the skip RMSNorm off.",
      ],
      sources: [{ label: "Lean proof", href: leanSkip }],
    },
    {
      title: "Step 5. Should we normalize the residual sum?",
      paragraphs: [
        "The skip brings (2, 0) and the FFN writes (0, 1). The residual addition gives (2, 1). Now put RMSNorm just after that addition. Can the second coordinate become larger than the first?",
        "Let u be the sum and r its RMS. The switch replaces u by u/√(r² + ε), with ε = 10⁻⁵. Both coordinates share the same positive divisor, so the first coordinate is still twice the second. The next block sees a new RMS, r/√(r² + ε). Try the figure with a sum below RMS 1 and then above it.",
        "For the training comparison, flip only bit 1024. Each pair shares its depth, seed and all other switches. We count every pair in the full sweep.",
      ],
      residualComparison: "afterAddition",
      closingParagraphs: [
        "Does preserving direction in one block preserve the model's answer? Suppose every other RMSNorm switch is off. If you multiply the input of a block by a positive number, its linear projections, ReLU and residual addition all pass that factor through. So if the two models enter a block with states that are positive multiples of one another, they leave it that way too. They start at the same state, so this holds all the way to the tied readout. All logits for the input are multiplied by one positive factor and their order stays the same.",
        "For a different example, hold FFN-input RMSNorm on in both models. The only other RMSNorm site in play is the switch after addition. Take 32 channels, 32 blocks and unit gain. Let p = √(32(1 − ε)). Give token 0 the embedding p e₁, token 2 the embedding p e₂ along the second coordinate, and every other token the zero row. For input 0 / 1, the state starts at p e₁ and has squared RMS 1 − ε. The first 30 blocks write zero, so this state stays fixed with either setting.",
        "Choose the penultimate block to copy the first coordinate back into the same coordinate through its FFN. Its input RMSNorm has divisor 1, so the block's residual sum is 2p e₁. The last block receives a e₁, where a = 2p with the switch off and a = 2p/√(4 − 3ε) with it on.",
        "In the last block, let the FFN write (3/2)(a/d)e₂, where d = √(ε + a²/32) is the divisor at the FFN input. The ratio of token 2's score to token 0's score is (3/2)/d. With the switch off, d = √(4 − 3ε) > 3/2 and token 0 wins. With it on, the incoming state has RMS below 1, so d < √(1 + ε) < 3/2 and token 2 wins. The last post-addition RMSNorm multiplies both scores by the same positive factor and keeps their order.",
        "The paired sweep gives fewer perfect runs with post-addition RMSNorm on at every tested depth. We leave this switch off.",
      ],
      sources: [
        { label: "Lean proof of logit order", href: leanPostNorm },
        { label: "Lean proof of the prediction change", href: leanPostNormWitness },
      ],
    },
    {
      title: "Step 6. Should we normalize the logits?",
      paragraphs: [
        "Suppose three answers have scores 2, 1 and 0, and the first answer is correct. If we divide all three scores by 1.29, the same answer still wins. What happens to the probability that softmax assigns to it?",
        "Write zⱼ for the score of answer j. These scores are the logits. RMSNorm replaces each zⱼ by zⱼ/d, where d = √(r² + ε), r is the RMS of the whole score vector and ε = 10⁻⁵. Since d is positive, every comparison and every tie is preserved. Softmax instead gives each answer a weight e^(zⱼ/d) and divides by the sum of these weights. In the three-answer example, the winning probability falls from about 66.5% to 59.8%.",
        "For the training comparison, flip only bit 256. Every pair shares its depth, seed and all other switches. The count includes all pairs of the full sweep.",
      ],
      residualComparison: "logits",
      closingParagraphs: [
        "Take the ratio of the probabilities of two answers i and j. Their shared softmax denominator cancels, leaving P(i)/P(j) = e^((zᵢ − zⱼ)/d) with RMSNorm on. With it off, the divisor is 1. This gives the same ordering but changes how far apart the probabilities are. Try scaling down all three raw scores in the figure until d is below 1 and watch the effect reverse.",
        "For a correct target t, the cross-entropy is −ln P(t). Divide all the exponentials in the normalizer by the target's exponential and this becomes ln Σⱼ e^((zⱼ − zₜ)/d). If the target already has a largest logit, every gap zⱼ − zₜ is nonpositive. A larger d brings each negative gap closer to zero. Each such exponential grows, so the loss strictly increases whenever at least one competitor has a lower logit.",
        "The same effect occurs with all 97 classes. Consider a width-32 model with 32 zero-write blocks. Give token 0 the embedding 4e₁ along the first coordinate and every other token the zero row. With all other RMSNorm switches off, the input 0 / 1 reaches the tied readout as 4e₁. Token 0 scores 16 and the other 96 scores are zero. The divisor √(256/97 + ε) exceeds 1. At the same weights, token 0 wins either way and its loss is higher with normalization.",
        "More paired runs reach perfect accuracy with logit RMSNorm off at every tested depth. We leave this switch off.",
      ],
      sources: [{ label: "Lean proof", href: leanLogits }],
    },
    {
      title: "Step 7. Should we normalize the final state?",
      paragraphs: [
        "Take three class embedding rows, (1, 0), (½, 0) and (0, 0). The tied readout takes their dot products with the final state. Both (2, 0) and (2, 2) give the scores 2, 1 and 0. Can the second coordinate affect those scores if we normalize the state first?",
        "Call the state h and let d = √(RMS(h)² + ε), with ε = 10⁻⁵. With final-state RMSNorm on, the readout takes the dot product of h/d with each class row. This divides every raw score by d. For (2, 0), d is about 1.414. For (2, 2), d is about 2. Slide the second coordinate in the figure and watch the raw scores stay fixed while the normalized scores move.",
        "For the training comparison, flip only bit 64. The two runs in each pair share their depth, seed and all other switches. We count every pair in the full sweep.",
      ],
      residualComparison: "finalState",
      closingParagraphs: [
        "At a fixed input and weights, the final-state divisor is positive and shared by every class. Thus every score comparison and every tie is preserved. The second coordinate in the example changes the divisor despite contributing nothing to the dot products. Softmax can give the winning answer a different probability.",
        "What if the logits also pass through their own RMSNorm? Keep that setting fixed and let m be the mean of the squares of the raw scores zⱼ. With final-state RMSNorm off, each output score is zⱼ/√(ε + m). With it on, the logits enter the second RMSNorm as zⱼ/d, with mean square m/d². The two divisors multiply to d√(ε + m/d²) = √(εd² + m). The output is therefore zⱼ/√(εd² + m). Both denominators are positive, so this case also preserves the ordering. The final-state divisor persists in the epsilon term.",
        "At 1,000 updates, more runs reach 100% with final-state RMSNorm on across the full sweep. This is the first step where we choose a setting after fixing the preceding steps. Among the 64 ReLU masks compatible with steps 1–6, the off setting gives 126 perfect runs and the on setting gives 76, out of 288 per setting.",
        "The off setting leads at each depth. The counts with the switch off and on are 63 and 31 at depth 32, 44 and 27 at depth 64, and 19 and 18 at depth 128. Mask 675 reaches 100% in eight of nine runs and its partner 739 in three. We leave bit 64 clear. The 10,000-update follow-up reported here covers the 32 masks with that bit clear.",
      ],
      sources: [{ label: "Lean proof", href: leanFinalState }],
    },
    {
      title: "Step 8. Should we normalize the shared embedding rows?",
      paragraphs: [
        "Take the input 0 / 1. Give token 0 the embedding (2, 0), token 1 the zero row, and token 2 the row (3, 3). All other rows are zero. Suppose the residual blocks write zero, so the state arriving at the readout is (2, 0). Token 0 scores 4 and token 2 scores 6. Which token wins if we normalize each row whenever we read it?",
        "Write Ē[t] for the row E[t] divided by √(RMS(E[t])² + ε), with ε = 10⁻⁵. One switch handles all three reads. The model uses Ē[a] for the numerator and quarter-turns Ē[b] for the denominator. Before any optional normalization of the operand sum, the input is Ē[a] + JĒ[b], where J is the quarter-turn. At the readout, the score of candidate q uses Ē[q].",
        "For the paired runs we flip bits 1, 2 and 128 together. The depth, seed and every other switch are shared within a pair. Holding steps 1–6 fixed lets us see how the row comparison changes when we switch final-state RMSNorm.",
      ],
      table: {
        caption: "Runs reaching 100% by 1,000 updates with steps 1–6 fixed",
        headings: ["Final-state RMSNorm", "Raw rows (out of 144)", "Normalized rows (out of 144)"],
        rows: [
          ["Off", "48", "78"],
          ["On", "45", "31"],
        ],
      },
      residualComparison: "embeddingRows",
      closingParagraphs: [
        "At a fixed hidden state h, the score of class q becomes ⟨h, E[q]⟩/√(RMS(E[q])² + ε). In words, divide the raw dot product by the divisor of that candidate's row. These divisors can differ across classes.",
        "In the example, the state with the switch on still points along the first axis because the denominator row is zero. The normalized first coordinates of tokens 0 and 2 are 2/√(2 + ε) and 3/√(9 + ε). Squaring and cross-multiplying compares 4(9 + ε) with 9(2 + ε). The first is larger because 18 > 5ε. Both scores multiply these coordinates by the same positive component of the state, so token 0 now wins.",
        "The row choice depends on step 7. At 1,000 updates, normalized rows lead with final-state RMSNorm off and raw rows lead with it on. The 10,000-update comparison uses the 32 masks with final-state RMSNorm off.",
        "At the longer cutoff, normalized rows give 123 perfect runs and raw rows give 118. In the 102 pairs where both runs reach 100%, the normalized run gets there first in 67 pairs, the raw run in 34, and one pair ties.",
        "With the selected final-state setting, we turn on shared embedding-row RMSNorm. Mask 675 reaches 100% in all nine runs by the extended cutoff. Its raw-row match, mask 544, reaches it in eight.",
      ],
      sources: [
        { label: "Lean proof of the embedding-row effect", href: leanEmbeddingRows },
        { label: "Lean proof for steps 1–8 and mask 675", href: leanFirstEight },
      ],
    },
    {
      title: "Step 9. Should we normalize the input to Up?",
      paragraphs: [
        "Take a width-32 state whose only nonzero coordinate is the first, with value 2. Up reads that coordinate into one ReLU unit. Down writes half of the result to the second coordinate. The skip carries the incoming state, so the block ends at (2, 1, 0, …). What happens to the second coordinate if we normalize the state before Up?",
        "Call the incoming state x and write d = √(RMS(x)² + ε), with ε = 10⁻⁵. Bit 4 sends x/d to Up. Hold the other normalizations off and use unit residual gain. In the example d = √(4/32 + ε), about 0.354. The ReLU unit is still active and Down now writes 1/d, about 2.828, to the second coordinate. The first coordinate stays at 2.",
        "For the training comparison, flip only bit 4. Depth, seed and the other switches match within each pair. The first comparison uses the full sweep through 1,000 updates.",
      ],
      residualComparison: "ffnInput",
      closingParagraphs: [
        "Let U and D denote Up and Down. With both normalization sites next to ReLU off, the raw branch is w = D ReLU(Ux). Up is linear, so U(x/d) gives (Ux)/d. Because d is positive, ReLU(z/d) = ReLU(z)/d for every coordinate z. Down is linear as well, giving w/d. With unit gain and the other sites off, the two residual sums are x + w and x + w/d.",
        "To see a change in prediction, take the input 0 / 1 with row 0 equal to (2, 0, …), row 2 equal to (0, 2, …), and every other row zero. The first 31 blocks add nothing and the last block is the one above. The tied logits for classes 0 and 2 are 4 and 2 with the switch off. With it on they are 4 and 2/d. Since d² = 4/32 + ε < 1/4 and d is positive, d < 1/2. So 2/d > 4 and class 2 now wins.",
        "At 10,000 updates, the 16 masks compatible with steps 1–8 give 65 perfect runs out of 72 with bit 4 clear and 58 with it set. Normalization just before ReLU gives the same split. The full-sweep gap for that switch is 10 runs, so the input switch ranks first among the remaining choices.",
        "With the normalized rows selected in step 8, the off and on counts are 23 and 23 at depth 32, 22 and 20 at depth 64, and 20 and 15 at depth 128. With raw rows and steps 1–7 fixed, the pooled counts are 58 off and 60 on.",
        "We leave FFN-input RMSNorm off with the selected row setting. On the three original seeds, mask 675 reaches 100% in nine of nine runs by 10,000 updates. Mask 679, which adds only bit 4, reaches it in eight.",
      ],
      sources: [
        { label: "Lean proof of the FFN-input effect", href: leanFfnInput },
        { label: "Lean proof for steps 1–9 and mask 675", href: leanFirstNine },
      ],
    },
    {
      title: "Step 10. Should we normalize the sum of the operand rows?",
      paragraphs: [
        "Take the input 0 / 1 in a width-32 model. Give token 0 the row (½, 0, …), token 2 the row (0, ½, …), and every other token the zero row. The first 31 blocks add nothing. In the last block, Up copies the positive first coordinate to one ReLU unit, and Down copies that unit to the second coordinate. Keep Down-output RMSNorm on, use the depth-32 gain 1/8, and leave the other normalization sites off apart from the switch we are testing. Which class wins if we normalize the starting state as well?",
        "In general, write u = Ẽ[a] + JẼ[b], where Ẽ is the table as read and J quarter-turns the denominator row. Bit 2048 acts once on this sum. With the bit off the stack starts at u. With it on, the stack starts at u/√(RMS(u)² + ε), with ε = 10⁻⁵. This state supplies both paths of the first block.",
        "For each training pair, flip only bit 2048 and match the depth, seed and every other switch. The eight masks compatible with steps 1–9 were tested on ten seeds at each depth, giving 120 pairs at the 10,000-update cutoff.",
      ],
      table: {
        caption: "Runs reaching 100% by 10,000 updates with steps 1–9 fixed",
        headings: ["Depth", "Pairs", "Operand-sum RMSNorm off", "Operand-sum RMSNorm on"],
        rows: [
          ["32", "40", "40", "36"],
          ["64", "40", "35", "32"],
          ["128", "40", "34", "31"],
          ["All", "120", "109", "99"],
        ],
      },
      residualComparison: "operandSum",
      closingParagraphs: [
        "In the example, let R(s) = s/√(ε + s²/32). This is the first coordinate after RMSNorm when the only nonzero coordinate has value s. For input 0 / 1 the denominator row is zero. The stack starts at (s, 0, …), where s is ½ with the switch off and R(½) with it on. The last block's skip keeps s and its normalized Down write adds R(s)/8 on the second coordinate. The tied logits of classes 0 and 2 are half of these coordinates.",
        "For s ≥ 0, R(s) < 8 because ε + s²/32 exceeds (s/8)². Also R(½) > 4 because ε + 1/128 < 1/64. With the switch off, the write R(½)/8 is larger than ½, so class 2 wins. With the switch on, the first coordinate exceeds 4 and the write on the second coordinate is below 1. Class 0 wins.",
        "The off setting leads at every depth. For the five added seeds alone it gives 53 perfect runs and the on setting gives 47. In the direct pair, mask 675 reaches 100% in 28 of 30 runs and mask 2723 in 27. On the added seeds alone those counts are 13 and 14. The result over all four mask pairs supports leaving bit 2048 off.",
        "After steps 1–10, the fixed bits that are set add up to 643 = 512 + 128 + 2 + 1. Bits 16 and 32 on either side of ReLU are still free. Adding either, both, or neither to 643 gives exactly the four masks 643, 659, 675 and 691.",
      ],
      sources: [
        { label: "Lean proof of the operand-sum effect", href: leanOperandSum },
        { label: "Lean proof for steps 1–10 and the four retained masks", href: leanFirstTen },
      ],
    },
    {
      title: "Step 11. Should we normalize the output of ReLU?",
      paragraphs: [
        "Suppose ReLU leaves just one active coordinate, with value ½. A Down weight of 1/100 sends 0.005 to the second coordinate of the residual stream. We already have an RMSNorm after Down. If we add another one before Down, can the prediction change?",
        "Call the ReLU output a and the raw Down write w = Da, where D is the Down projection. Bit 32 sends a/d to Down, with d = √(RMS(a)² + ε) and ε = 10⁻⁵. Down is linear, so its raw write becomes w/d. The same positive divisor applies to every activation and the zero coordinates stay zero.",
        "We flip just bit 32 in each training pair. On the four masks compatible with steps 1–10, three depths and ten seeds give 60 pairs at the 10,000-update cutoff.",
      ],
      table: {
        caption: "Runs reaching 100% by 10,000 updates with steps 1–10 fixed",
        headings: ["Depth", "Pairs", "Post-ReLU RMSNorm off", "Post-ReLU RMSNorm on"],
        rows: [
          ["32", "20", "20", "20"],
          ["64", "20", "17", "18"],
          ["128", "20", "16", "18"],
          ["All", "60", "53", "56"],
        ],
      },
      residualComparison: "afterRelu",
      closingParagraphs: [
        "With Down RMSNorm on, the write before scale is w/√(ε + RMS(w)²) if bit 32 is off. With the bit on, the write entering that RMSNorm is w/d and its squared RMS is RMS(w)²/d². Multiplying the two denominators gives √(εd² + RMS(w)²). The factor d therefore changes the epsilon term, which matters when the write is small.",
        "Take input 0 / 1 in a width-32, depth-32 model with tied rows (½, 0, …) and (0, ½, …) for classes 0 and 2, and zero for the other rows. Let 31 blocks add nothing and the last Up copy the first coordinate to the one active unit. Keep the depth gain 1/8 and Down-output RMSNorm, and hold the other normalization sites off. The skip gives class 0 a score of ¼ in both settings.",
        "For a single nonzero coordinate y ≥ 0, its value after RMSNorm is R(y) = y/√(ε + y²/32). Squaring the comparison with 4 gives R(y) > 4 exactly when y² > 32ε. With bit 32 off, Down writes 0.005 before its own RMSNorm, and 0.005² < 32ε. The second coordinate after scale is below ½ and class 0 wins. With bit 32 on, the activation becomes R(½) > 4, so the raw Down write is above 0.04. Its square exceeds 32ε, and the scaled, normalized second coordinate exceeds ½. Class 2 now wins.",
        "The longer runs favor turning on bit 32 at both settings of pre-ReLU RMSNorm. With pre-ReLU RMSNorm off, mask 643 gives 27 perfect runs and 675 gives 28. With it on, mask 659 gives 26 and 691 gives 28. We enable bit 32. The two masks that pass all eleven steps are 675 and 691, which differ at bit 16 before ReLU.",
      ],
      sources: [
        { label: "Lean proof of the post-ReLU effect", href: leanAfterRelu },
        { label: "Lean proof for steps 1–11 and the two retained masks", href: leanFirstEleven },
      ],
    },
    {
      title: "Step 12. What does one more RMSNorm buy?",
      paragraphs: [
        "Mask 675 and mask 691 both solve every held-out problem in 81 of 90 runs. If the two reach the finish at about the same rate, what does each update cost?",
        "We tested the two masks on the same thirty seeds at depths 32, 64 and 128, including twenty seeds added for this comparison. Each pair starts from the same weights and sees the same split. The single switch is bit 16, the RMSNorm between Up and ReLU. We check held-out accuracy every ten updates through update 10,000.",
      ],
      table: {
        caption: "Matched runs through 10,000 updates",
        headings: ["Measure", "675 · Before ReLU off", "691 · Before ReLU on"],
        rows: [
          ["100% at depth 32", "28 / 30", "29 / 30"],
          ["100% at depth 64", "28 / 30", "28 / 30"],
          ["100% at depth 128", "25 / 30", "24 / 30"],
          ["100% on twenty added seeds", "53 / 60", "53 / 60"],
          ["100% across all runs", "81 / 90", "81 / 90"],
          ["Reached 100% first among 74 pairs that both solved", "31", "43"],
          ["Mean updates in those same 74 pairs", "1,123.1", "1,123.6"],
        ],
      },
      closingParagraphs: [
        "Seven pairs succeed only with 675, seven only with 691, and two with neither. Among the 74 pairs with two successes, 691 finishes earlier more often. Each pair contributes one race win. The mean also accounts for the size of the lead, and those leads nearly offset over the 74 pairs. The runs give the same overall attainment rate and effectively the same mean update count on their shared successes.",
        "Could the first normalization disappear from the equations? At a common incoming state x, call the raw Up output u and its rectified vector a = ReLU(u). Take one channel where u is 2. Dividing by a positive number before ReLU divides that channel's activation by the same number. A negative channel still becomes zero. For the whole vector, ReLU(u/d) = a/d, where the pre-ReLU RMSNorm uses d = √(ε + RMS(u)²).",
        "The next RMSNorm acts on either a or a/d. Read its denominator as the square root of the activation's mean square plus ε. Applied to a/d, it gives a/√(RMS(a)² + εd²). So Down receives a divided by one positive number in either path. Since Down is linear, that divisor factors out of its output too.",
        "Now call the raw projection w = Down(a), and let g = 1/√(2L) be the residual gain at depth L. If the vector entering Down was a divided by s, the following RMSNorm gives w/√(RMS(w)² + εs²). The block adds g times that vector to x. In this expression the effective epsilon is εs². For 675 it is ε₆₇₅ = ε(ε + RMS(a)²). For 691 it is ε₆₉₁ = ε(ε(ε + RMS(u)²) + RMS(a)²).",
        "Subtract the two epsilons and the RMS(a)² terms cancel. What remains is ε₆₉₁ − ε₆₇₅ = ε²(ε + RMS(u)² − 1). The effective epsilon can move in either direction depending on the raw Up vector. Each layer reads its own incoming state, so this calculation compares the two block rules at a common input.",
        "What does clearing bit 16 save? In the CUDA forward pass, 675 skips the extra sum-of-squares reduction and rescaling of the Up output. In the backward pass it also skips the extra normalization-gradient reduction and the recomputation of the Up tiles for that gradient. It executes the two dense projections and both later branch normalizations. With the observed attainment rates and mean update counts, we choose the path with less work per update.",
        "Clearing bit 16 leaves one mask after all twelve steps. We call it capri-norm. Every block reads the state it was given and adds its own scaled write once. The final state goes straight to the tied readout, which takes its dot product with each normalized candidate row.",
      ],
      sources: [
        { label: "Lean equations for the two pre-ReLU paths", href: leanPreRelu },
        { label: "Lean proof for steps 1–12", href: leanFirstTwelve },
        { label: "Lean forward pass of capri-norm", href: leanCapriNorm },
      ],
    },
  ],
};
