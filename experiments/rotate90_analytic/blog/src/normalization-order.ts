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

const experimentSource = "https://github.com/fxeqxmulfx/transformer/blob/b703b8f1a72b30f92c43ae3bcef797df4ae5bbb7/experiments/rotate90_analytic";

export const normalizationOrder: Article = {
  id: "normalization-order-and-residual-scaling-matter",
  title: "Normalization order and residual scaling matter",
  lead: "Capri-Norm is mask 675 of Capri-Micro. Where should we normalize a residual update, and how large should we let it be?",
  topic: "experiments",
  createdAt: "2026-12-01T21:17:25Z",
  updatedAt: "2026-12-05T06:08:22Z",
  minutes: 38,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Work in progress (WIP).",
        "Capri-Norm is mask 675 of Capri-Micro, a 32-channel ReLU model for division modulo 97. It applies RMSNorm to the shared embedding rows, after ReLU, and after Down. Each block scales its write before adding it to the state.",
        "By 1,000 updates, Capri-Norm reached 100% held-out accuracy in 8 of 9 runs. On the same nine seed and depth combinations, the best Pre-Norm variant reached it in 2 runs, the best Post-Norm variant in 0, and the best Peri-Norm variant in 5. These are the same nine runs that picked each winner: Capri-Norm out of 4,096 masks, and each preset’s best out of its twelve variants. So the comparison flatters every winner, and Capri-Norm, picked from far more candidates, most of all. On twenty fresh seeds Capri-Norm reached 100% in 53 of 60 runs by 10,000 updates, but no preset was rerun on them.",
        "Masks 675 and 691 differ only in RMSNorm before ReLU. Each reached 100% in 81 of 90 runs by 10,000 updates. On runs both solved, 691 needed fewer updates on average on the ten seeds of the earlier steps, and 675 on twenty fresh seeds. Pooled, the two means differ by half an update. We kept 675 because skipping that RMSNorm leaves fewer operations in both CUDA passes. We counted the operations but didn’t time the two masks. None of the choices from step 9 on clears chance. If a switch did nothing, a split at least as uneven as the ones that decided steps 9–11 would turn up with probability 0.065 to 0.55. In real arithmetic, Lean bounds the sum of squared RMS values of the individual writes below ½.",
      ],
      sources: [
        { label: "Lean proof of the Capri-Norm forward pass", href: leanCapriNorm },
      ],
    },
    {
      title: "Can Capri-Norm fill the blank cells?",
      paragraphs: [
        "What's 1 / 2 mod 97? Find a number you can double to get a remainder of 1. Forty-nine works because 2 × 49 is 98, one past 97.",
        "Now hide half the answers in the division table. Can the model fill them in? A seed shuffles the table and splits it into two halves of 4,656 examples each. The model trains on one half and we check its answers on the other.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "What does one forward pass look like?",
      paragraphs: [
        "For a small example, use two channels and one block with normalization and depth scaling off. For the input 1 / 2, look up row E[1] = (4, 1) for the numerator and row E[2] = (2, 1) for the denominator. Before reading on, try a quarter-turn of the denominator row. What do you get when you add it to the numerator row?",
        "A quarter-turn sends (u, v) to (−v, u). In Capri-Micro it acts on each adjacent pair of channels. Our denominator becomes (−1, 2), so the block starts at (4, 1) + (−1, 2) = (3, 3).",
        "Let the Up projection copy the first coordinate into one unit. ReLU takes the larger of that 3 and zero, leaving 3. Let Down put it in the second coordinate to give the residual write (0, 3). The block adds its write to the state, giving (3, 6).",
        "Set E[49] = (0, 4) and the remaining 94 rows to zero. To score a candidate, multiply the corresponding coordinates of its row and the final state, then add the products. This dot product uses the same table we read for the operands, so it's called a tied readout. Against (3, 6), row 49 scores 3 × 0 + 6 × 4 = 24. Rows 1 and 2 score 18 and 12, and the rest score zero. The model predicts 49.",
        "How large was the write (0, 3)? Square the coordinates to get 0 and 9, average them to get 4.5, and take the square root to get about 2.12. That's the root mean square, or RMS. We'll use it to track the size of a write as it moves through the switches.",
      ],
      sources: [
        { label: "Quarter-turn and operand sum in the Rust reference", href: experimentSource + "/src/stacks/plain.rs#L164-L177" },
      ],
    },
    {
      title: "Optimizer settings",
      paragraphs: [
        "Every mask trains with AdamW Fast. Its learning rate rises linearly to 0.1 over the first ten updates and then stays there.",
        "AdamW uses β₁ = 0.9 for the moving average of gradients and β₂ = 0.98 for the average of squared gradients. It uses ε = 10⁻⁸ and weight decay of 10⁻⁴ on the shared embeddings and both projection matrices.",
      ],
      sources: [
        { label: "Loshchilov and Hutter, Decoupled Weight Decay Regularization (AdamW)", href: "https://arxiv.org/abs/1711.05101" },
      ],
    },
    {
      title: "Initialization",
      paragraphs: [
        "Up and Down form the feed-forward network, or FFN. Up maps the state’s channels to the FFN’s channels and Down maps them back. So each output of Up mixes as many inputs as the state has channels, its width, and each output of Down mixes as many as the FFN has. We draw each matrix from a Gaussian centered at zero with variance 2 divided by its number of inputs: 2/width for Up and 2/(FFN width) for Down. This is He normal initialization. The sweep in this article uses width 32 and FFN width 32, so both variances are 2/32 = 1/16.",
        "The embedding table is looked up rather than multiplied, so no count of inputs applies to it. Each entry is a centered Gaussian draw with standard deviation 1/√width, multiplied by √2. At width 32 that is √2/√32 = 1/4, variance 2/32. At a given depth, masks with the same seed start from the same weights.",
      ],
      relatedArticle: "capri-norm-embedding-scale",
      sources: [
        { label: "He et al., Delving Deep into Rectifiers", href: "https://arxiv.org/abs/1502.01852" },
      ],
    },
    {
      title: "Follow one update through the graph",
      paragraphs: [
        "The graph opens on Capri-Norm at 64 layers. Follow both paths into Residual addition. The branch normalizes after ReLU and after Down, then scales the write. The skip carries the state straight to the sum. Toggle Before ReLU to see mask 691. The Capri-Norm button takes you back to 675.",
        "In the preset table, Pre-Norm normalizes the FFN input. Post-Norm normalizes the state after residual addition. Peri-Norm normalizes both the FFN input and the Down output before scaling.",
        "A mask records which switches are on. Each layout has twelve variants. Choose one of three stack settings (block norms only, add a final-state norm, or add both an operand-sum norm and a final-state norm), one of two embedding-row settings (raw or normalized), and one of two gains (depth scaling or unit gain). We chose each layout’s best variant by its count of perfect runs on the nine seed and depth combinations used in the TL;DR.",
        "The results beside the graph use a 36,864-row CSV snapshot of the width-32 ReLU sweep. The snapshot query reads the SQLite export and keeps one row per mask, seed, and depth. There are 4,096 masks for each of the nine seed and depth combinations.",
        "The sweep used seeds 11, 17 and 23 at depths 32, 64 and 128. It evaluated held-out accuracy every ten updates, up to 1,000. The forward pass used BF16 tensor-core products and the backward pass used FP32 products.",
        "A success is the first recorded evaluation at 100% accuracy on the held-out split used to compare masks. A run stops at that evaluation, at the update cap, or at an evaluation with nonfinite loss. The screening database records 398 runs that stopped on nonfinite loss.",
        "To test a switch, we pair runs with the same depth, seed, and other settings. Steps 1–6 look at every pair. The later steps narrow the comparison and give the retained masks up to 10,000 updates. Steps 1–11 each keep the setting with more perfect runs, however small the margin; step 12 finds a tie and decides on cost. The last section asks how many of those margins chance alone could produce.",
        "As fewer masks remain, each new seed costs fewer runs, so we add seeds in three groups, each chosen before its runs. Seeds 29 and 31 join for step 10. Seeds 37, 41, 43, 47 and 53 join for step 11, and with them we have ten seeds. The twenty primes from 59 to 151 join for step 12.",
      ],
      maskGrid: true,
      sources: [
        { label: "Xiong et al., On Layer Normalization in the Transformer Architecture (Pre-LN and Post-LN)", href: "https://arxiv.org/abs/2002.04745" },
        { label: "Kim et al., Peri-LN: Revisiting Normalization Layer in the Transformer Architecture", href: "https://proceedings.mlr.press/v267/kim25u.html" },
        { label: "Width-32 ReLU sweep protocol", href: experimentSource + "/README.md#L950-L975" },
        { label: "Evaluation and stopping logic in Rust", href: experimentSource + "/src/stacks/run.rs#L304-L332" },
        { label: "Sweep to SQLite export script", href: experimentSource + "/export_embedding_grid_db.sh" },
        { label: "SQL query that produces the graph snapshot", href: experimentSource + "/blog/snapshot-embedding-grid.sh#L9-L17" },
        { label: "Graph snapshot (CSV)", href: experimentSource + "/blog/src/embedding-grid.csv" },
      ],
    },
    {
      title: "Step 1. Should we scale the residual update?",
      paragraphs: [
        "Imagine a write whose RMS is 2. At depth 128, Scale multiplies it by 1/16, so its RMS falls to 0.125. Turn Scale off and it stays at 2. What would you get with 32 blocks?",
        "At depth L, divide by the square root of twice the number of blocks. That's 1/√(2L) as a multiplier, or 1/8 at depth 32. Setting bit 16384 disables depth scaling and uses a multiplier of 1. Clearing the bit turns depth scaling back on.",
      ],
      residualComparison: "scale",
      closingParagraphs: [
        "In Capri-Norm, RMSNorm after Down brings the RMS below 1 before scaling. After multiplying by 1/√(2L), each write has squared RMS below 1/(2L). Add that squared size for each of the L individual writes and the total is below 1/2. Lean proves this bound for the real-arithmetic forward pass.",
        "Can scale change the answer at fixed weights? Take 32 channels and 32 blocks with RMSNorm off. Give token 0 the unit vector e₁ along the first axis, token 2 the unit vector e₂ along the second, and every other token a zero row. For input 0 / 1, the state starts at e₁.",
        "The first 31 blocks write zero. In the last, Up copies the 1, ReLU passes it through, and Down writes 2e₂. With multiplier g, the final state is e₁ + 2g e₂.",
        "The tied readout gives token 0 a score of 1 and token 2 a score of 2g. With g = 1/8, token 0 wins. With g = 1, token 2 wins.",
        "Now let the weights change. When Down feeds directly into scale, multiplying its output by g is the same as multiplying its matrix by g. In symbols, g(hD) = h(gD), where h is the row entering Down and D is its matrix. With scale off, use gD in each block to recover the same state at every layer. Dividing those matrices by positive g reverses the change, so the two settings can represent the same functions in exact arithmetic.",
        "The paired runs start from shared weights. More reach 100% with scale on, so we keep it on.",
      ],
      sources: [
        { label: "Lean proof of the Capri-Norm forward bound", href: leanCapriNorm },
        { label: "Lean proof of the fixed-weight prediction change", href: leanProof },
        { label: "Lean proof of the change-of-weights equivalence", href: leanForward },
      ],
    },
    {
      title: "Step 2. Should we normalize after scale?",
      paragraphs: [
        "Can RMSNorm undo the shrinkage from Scale? Try a write whose RMS is 0.125 after scaling. Then try one with RMS 2.",
        "If the input RMS is r, RMSNorm divides every coordinate by √(r² + ε), with ε = 10⁻⁵. The direction stays the same and the new RMS is r/√(r² + ε). Both examples land just below 1, since the squared RMS is r²/(r² + ε).",
        "Try an input RMS of 4. The normalized RMS is about 0.9999997, which the table rounds to 1.0000.",
        "The training comparison flips bit 8192 and includes both settings of Scale.",
      ],
      residualComparison: "afterScale",
      closingParagraphs: [
        "Take 32 channels and 32 blocks, with all other RMSNorm sites off. Give tokens 0 and 2 the unit vectors e₁ and e₂, and every other token a zero row. The input 0 / 1 starts at e₁. Only the last block writes anything. Its 2e₂ becomes ¼e₂ after scaling by 1/8, so tokens 0 and 2 score 1 and ¼.",
        "Turn on RMSNorm after Scale. The write has one nonzero coordinate, so its squared RMS is (¼)²/32 = 1/512. Token 2's score becomes (¼)/√(1/512 + 10⁻⁵), about 5.64. The skip still gives token 0 a score of 1. Token 2 now wins even though the write's RMS is below 1.",
        "With depth scaling, the sweep gives 732 perfect runs with this RMSNorm off and 53 with it on. With unit gain, the counts are 51 and 66. The full sweep favors leaving the switch off.",
      ],
      sources: [
        { label: "Zhang and Sennrich, Root Mean Square Layer Normalization", href: "https://arxiv.org/abs/1910.07467" },
        { label: "Lean proof", href: leanProof },
      ],
    },
    {
      title: "Step 3. Should we normalize the Down output?",
      paragraphs: [
        "Down writes a vector with RMS 2. Scaling by 1/16 brings it to 0.125. What if RMSNorm comes before Scale? Try it with an RMS of 2, then with 0.25.",
        "Call the raw RMS r and the multiplier g. Without RMSNorm, Scale gives gr. RMSNorm first gives r/√(r² + ε), so Scale gives gr/√(r² + ε). With positive g and ε, the result stays below g. For r = 2 and g = 1/16, it's just under 0.0625.",
        "The training comparison flips bit 512, including runs with either setting of Scale.",
      ],
      residualComparison: "beforeScale",
      closingParagraphs: [
        "Use 32 channels, 32 blocks, unit gain, and turn the other RMSNorm sites off. Give tokens 0 and 2 the unit vectors e₁ and e₂ and all other tokens zero rows. Input 0 / 1 starts at e₁. Only the last block writes anything. Up copies the 1 through ReLU and Down writes ½e₂.",
        "Tokens 0 and 2 start with scores 1 and ½. The write's squared RMS is (½)²/32 = 1/128, so Down-output RMSNorm raises token 2's score to (½)/√(1/128 + 10⁻⁵), about 5.65. Token 2 now wins at the same weights.",
        "More paired runs reach 100% with Down-output RMSNorm at every tested depth. We turn it on.",
      ],
      sources: [{ label: "Lean proof", href: leanProof }],
    },
    {
      title: "Step 4. Should we normalize the skip path?",
      paragraphs: [
        "The skip carries a state with RMS 2. The FFN brings a write with RMS 0.25. Which number changes when you normalize the skip? Try it in the figure.",
        "Call the state x and the write w. The skip divisor is d = √(RMS(x)² + ε). Turning on bit 8 changes the sum from x + w to x/d + w, a difference of (1/d − 1)x. In the example the skip RMS drops from 2 to about 1. At the same input, the write still has RMS 0.25.",
      ],
      residualComparison: "skip",
      closingParagraphs: [
        "Can the skip change the prediction? Use 32 channels, 32 blocks, unit gain and no other RMSNorm sites. Give tokens 0 and 2 the rows p e₁ and p e₂, where p = √(32(1 − ε)), and all other tokens zero rows. Input 0 / 1 starts at p e₁. Its squared RMS is 1 − ε, so its divisor is exactly 1.",
        "The first 30 blocks write zero. The next writes p e₁, giving the last block the same input 2p e₁ in both settings. Let the last write be (3/2)p e₂. With the skip norm off, tokens 0 and 2 score 2p² and (3/2)p². Token 0 wins.",
        "With the skip norm on, its last divisor is √(4 − 3ε). This exceeds 4/3, so token 0's score falls below (3/2)p². Token 2 keeps that score and wins.",
        "The sweep gives more perfect runs with skip RMSNorm off at every tested depth. We leave it off.",
      ],
      sources: [{ label: "Lean proof", href: leanSkip }],
    },
    {
      title: "Step 5. Should we normalize the residual sum?",
      paragraphs: [
        "The skip brings (2, 0) and the FFN writes (0, 1). Their sum is (2, 1). Can RMSNorm after the sum make the second coordinate larger than the first?",
        "Bit 1024 divides the sum by one positive number, so the first coordinate is still twice the second. If the sum has RMS r, the next block sees RMS r/√(r² + ε). Try a sum below RMS 1 and then above it.",
      ],
      residualComparison: "afterAddition",
      closingParagraphs: [
        "Does a shared divisor preserve the prediction through the whole stack? With every other RMSNorm off, multiply a block's input by any positive factor. The linear projections, ReLU and addition all pass the factor through. The two states start equal and are positive multiples of each other after each block. The tied readout then scales every score by the same positive factor, preserving their order.",
        "Now turn on FFN-input RMSNorm in both models. Use 32 channels, 32 blocks and unit gain. Give tokens 0 and 2 the rows p e₁ and p e₂, with p = √(32(1 − ε)), and all other tokens zero rows. Input 0 / 1 starts at p e₁ and the first 30 blocks write zero. The divisor is 1 there.",
        "The next block copies the first coordinate into its own write, giving the sum 2p e₁. The last block receives a e₁. Turning on RMSNorm after the sum changes a from 2p to 2p/√(4 − 3ε).",
        "Let the last FFN write (3/2)(a/d)e₂, where d = √(ε + a²/32) is its input divisor. Token 2's score divided by token 0's score is (3/2)/d. With post-addition RMSNorm off, d = √(4 − 3ε) > 3/2, so token 0 wins. With it on, the last input has RMS below 1, so d < √(1 + ε) < 3/2 and token 2 wins. A shared divisor at the last sum keeps that order.",
        "Fewer runs reach 100% with post-addition RMSNorm at every tested depth. We leave it off.",
      ],
      sources: [
        { label: "Lean proof of logit order", href: leanPostNorm },
        { label: "Lean proof of the prediction change", href: leanPostNormWitness },
      ],
    },
    {
      title: "Step 6. Should we normalize the logits?",
      paragraphs: [
        "Three answers score 2, 1 and 0. Divide the scores by 1.29 and the first answer still wins. What happens to its probability?",
        "These scores are called logits. Bit 256 divides each logit zⱼ by d = √(r² + ε), where r is the RMS across all logits. In exact real arithmetic, the common positive divisor preserves strict comparisons and ties. Softmax turns each new score into a weight e^(zⱼ/d) and divides by the total weight. The winning probability drops from 66.5% to 59.8%.",
        "The CUDA scorer multiplies by the reciprocal of the divisor in FP32 before finding the maximum. Two distinct scores can round to the same value in that multiplication.",
      ],
      residualComparison: "logits",
      closingParagraphs: [
        "To compare answers i and j, take the ratio P(i)/P(j). Their shared denominator cancels. The ratio is e^((zᵢ − zⱼ)/d), the exponential of the gap divided by d. Without RMSNorm, d is 1. Try shrinking all the raw scores until d falls below 1 and watch the effect reverse.",
        "The loss for the correct answer t is −ln P(t). Divide the numerator and denominator of P(t) by the weight of t. The loss becomes ln Σⱼ e^((zⱼ − zₜ)/d), the log of the sum of exponentiated gaps. If t has a largest score, raising d brings each negative gap closer to zero. Its exponential grows, and the loss rises if any rival scores lower.",
        "For all 97 classes, give token 0 the row 4e₁ and every other token zero. Use 32 zero-write blocks with all other RMSNorm sites off. Input 0 / 1 reaches the readout as 4e₁. Token 0 scores 16 and the rest score zero. The divisor √(256/97 + ε) exceeds 1. Token 0 still wins and its loss rises.",
        "More paired runs reach 100% with logit RMSNorm off at every tested depth. We leave it off.",
      ],
      sources: [
        { label: "Lean proof in real arithmetic", href: leanLogits },
        { label: "CUDA logit scaling and maximum", href: experimentSource + "/src/stacks/program.rs#L1583-L1614" },
      ],
    },
    {
      title: "Step 7. Should we normalize the final state?",
      paragraphs: [
        "Take three class rows, (1, 0), (½, 0) and (0, 0). Their dot products give scores 2, 1 and 0 for either final state (2, 0) or (2, 2). Can that second coordinate matter if we normalize the state first?",
        "Bit 64 divides the state by d = √(RMS(h)² + ε), where h is the final state. In exact real arithmetic this divides every score by d. For (2, 0), the divisor is about 1.414. For (2, 2), it's about 2. Move the second coordinate in the figure and watch the two sets of scores.",
      ],
      residualComparison: "finalState",
      closingParagraphs: [
        "The second coordinate changes the divisor even though its contribution to each dot product is zero. In exact real arithmetic the divisor is shared and positive, so every comparison and tie survives. Softmax can still give the winner a different probability.",
        "The CUDA readout rounds the scaled state to BF16 before forming the dot products. To see how rounding can break a tie, pad the state (1, 1.01) and keys (4.03125, 0) and (0, 4) with zeros to 32 channels. In a check using BF16 rounding, both raw scores are 4.03125. With final-state RMSNorm at ε = 10⁻⁵, the rounded state gives scores of about 16.062 and 16.125.",
        "Suppose logit RMSNorm is on as well. Let m be the mean square of the raw scores zⱼ. Without final-state RMSNorm, the logit divisor is √(ε + m). In exact real arithmetic, with the state norm on, each zⱼ is divided by d before the second norm, so the mean square entering it is m/d². The combined divisor is d√(ε + m/d²) = √(εd² + m). Again every score shares one positive divisor, and d survives in the epsilon term.",
        "At 1,000 updates, the full sweep favors final-state RMSNorm. How does the comparison look once we fix steps 1–6? There are 64 masks left. With the final norm off, 126 of 288 runs reach 100%. With it on, 76 of 288 reach it.",
        "The off and on counts are 63 and 31 at depth 32, 44 and 27 at depth 64, and 19 and 18 at depth 128. Mask 675 reaches 100% in eight of nine runs and mask 739 in three. We leave bit 64 off and give the 32 masks with that setting up to 10,000 updates.",
      ],
      sources: [
        { label: "Lean proof in real arithmetic", href: leanFinalState },
        { label: "CUDA readout with BF16 fragments", href: experimentSource + "/src/stacks/program.rs#L1540-L1575" },
      ],
    },
    {
      title: "Step 8. Should we normalize the shared embedding rows?",
      paragraphs: [
        "In a two-channel example, give token 0 the row (2, 0), token 2 the row (3, 3), and all other tokens zero. For input 0 / 1, let every block write zero. The state (2, 0) gives scores 4 and 6 for tokens 0 and 2. Which token wins if you normalize each row when you read it?",
        "Write Ē[t] for E[t] divided by its own RMSNorm divisor. One switch flips bits 1, 2 and 128 together. The operand sum becomes Ē[a] + JĒ[b], with J the quarter-turn. The readout takes a dot product with Ē[q] for each candidate q.",
        "Fix steps 1–6 and compare the row settings with the final-state norm both on and off.",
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
        "At a fixed state h, the raw dot product ⟨h, E[q]⟩ is divided by √(RMS(E[q])² + ε). Each candidate now has its own divisor.",
        "The denominator row in the example is zero, so the state still points along the first axis. Tokens 0 and 2 have normalized first coordinates 2/√(2 + ε) and 3/√(9 + ε). The first is larger, since squaring and cross-multiplying gives 4(9 + ε) > 9(2 + ε). The state multiplies both by the same positive number. Token 0 now wins.",
        "With the default row (3, 3), the target probability falls from 9.87% to 6.94% even as token 0 becomes the winner. The two positive logits get smaller, and each of the 95 zero logits still contributes e⁰ = 1 to the softmax denominator. The linked Lean witness proves the change in predicted class in a separate 32-channel, 32-block example.",
        "At 1,000 updates, normalized rows lead when the final-state norm is off. Raw rows lead when it's on. The figure beside this step counts the whole sweep, and there raw rows lead, 479 to 423. Is that just chance? Count only the pairs of runs that differ in this switch alone and in which exactly one run reaches 100%. If the switch did nothing, each such pair would be a coin flip. In the sweep, 381 pairs succeed only with raw rows and 325 only with normalized ones. A fair coin gives a split at least that uneven, in either direction, with probability 0.038.",
        "But that test treats every pair as its own coin, and these pairs aren’t independent. All of them come from three seeds at three depths, and the pairs in one of those nine seed-and-depth cells share their initial weights and their data split. The cells really do differ. At seed 17, raw rows win 21 to 5 at depth 128 and lose 19 to 44 at depth 64. If all nine cells tossed one shared coin, cells this different would turn up with probability about 0.0003. So the 0.038 tells us the switch does something. It doesn’t tell us raw rows would lead again on new seeds. For that, the cell is the unit. Raw rows lead in 6 of the 9 cells, and in all three seeds. Take the raw-row lead in each cell and ask whether the nine leads sit further from zero than their own scatter allows. That question is a t-test, and here it gives 0.25: no evidence of a direction, even though every seed agrees. Keep that in mind, because agreement among three seeds is weak evidence on its own. If the direction were a coin toss for each seed, all three would still agree with probability 1/4, so no test that takes the seed as its unit could go below 0.25.",
        "Now the pool that decides this step, with steps 1–7 fixed. There normalized rows win 49 pairs to 19. Counted by cells, they lead in 6 of the 9, in all three seeds, with a t-test of 0.047. With the final-state norm on instead, raw rows lead 34 pairs to 20, but in only 5 of the 9 cells and 2 of the 3 seeds. Does the row switch really act differently in the two pools? In each cell, take how much more normalized rows gain with the final-state norm off than with it on. That difference is positive in 7 of the 9 cells and in all three seeds, with a t-test of 0.032. Leave the deciding pool out, and the rest of the sweep favors raw rows in 8 of the 9 cells and in all three seeds, with a t-test of 0.065.",
        "So the row switch isn’t inert. All three seeds agree that normalized rows gain less with the final-state norm on, and in two of them the lead turns around. In seed 17 normalized rows still lead with the final-state norm on, 10 to 7, just by less than the 17 to 6 they have with it off. As the sweep showed, agreement among three seeds is weak evidence, and it is all we have here. Even the t-tests above assume the nine cells are independent, which they aren’t quite: three of them share each seed. Whether normalizing the rows helps depends on what else is switched on, and the sweep’s total mixes all of those settings.",
        "At 10,000 updates with the final-state norm off, the counts are 123 with normalized rows and 118 with raw rows. That is a split of 21 pairs to 16, which chance explains easily. The difference is speed: in the 102 pairs where both reach 100%, normalized rows finish first 67 times, raw rows 34 times, and one pair ties. Normalized rows finish first more often in 7 of the 9 cells and in all three seeds, with a t-test of 0.042.",
        "We enable the shared row norms. At the longer cutoff, mask 675 reaches 100% in all nine runs. Its raw-row partner, mask 544, reaches it in eight.",
      ],
      sources: [
        { label: "Lean embedding-row prediction witness (32 channels)", href: leanEmbeddingRows },
        { label: "Lean proof for steps 1–8 and mask 675", href: leanFirstEight },
      ],
    },
    {
      title: "Step 9. Should we normalize the input to Up?",
      paragraphs: [
        "Start with (2, 0, …) in 32 channels. Up copies the 2 into one ReLU unit, and Down writes half of it to the second coordinate. With unit gain and RMSNorm off, the sum is (2, 1, 0, …). What happens to the 1 if we normalize before Up?",
        "Bit 4 sends x/d to Up, where x is the input and d = √(RMS(x)² + ε). Here d = √(4/32 + ε), about 0.354. The skip keeps the 2. The write grows from 1 to 1/d, about 2.828.",
      ],
      residualComparison: "ffnInput",
      closingParagraphs: [
        "A positive divisor passes through Up and Down because they're linear. It also passes through ReLU because ReLU clips negative values to zero and keeps positive values. With unit gain and the other sites off, the sums are x + w and x + w/d, with w the raw write.",
        "Give tokens 0 and 2 the rows (2, 0, …) and (0, 2, …), and every other token zero. Use input 0 / 1, then 31 zero writes and the block above. The scores are 4 and 2 with the switch off, or 4 and 2/d with it on. Since d² < 1/4, we have d < 1/2 and class 2 wins with the switch on.",
        "At 10,000 updates, the 16 masks left by steps 1–8 give the same split for FFN-input and pre-ReLU RMSNorm. For either switch, 65 of 72 runs reach 100% with it off and 58 of 72 with it on.",
        "In the full 1,000-update sweep, the FFN-input switch favors off by 32 perfect runs, and the pre-ReLU switch favors on by 10. We use the larger absolute gap to decide which switch to fix first. That puts FFN-input RMSNorm first.",
        "You might notice that the pre-ReLU numbers disagree: on leads by 10 in the sweep, off leads by 7 at 10,000 updates. Does that call for an explanation? Count the one-sided pairs as in step 8. In the sweep, 270 pairs succeed only with the switch off and 280 only with it on. At 10,000 updates the split is 12 to 5. A fair coin gives splits at least that uneven, in either direction, with probability 0.70 and 0.14. So chance explains both gaps, and neither decides the pre-ReLU switch. It stays open until step 12.",
        "With normalized rows, the off and on counts by depth are 23 and 23 at 32, 22 and 20 at 64, and 20 and 15 at 128. With raw rows and steps 1–7 fixed, the totals are 58 off and 60 on. We leave FFN-input RMSNorm off with the normalized rows. On seeds 11, 17 and 23, 675 reaches 100% in nine of nine runs by 10,000 updates, and 679 with bit 4 on reaches it in eight.",
      ],
      sources: [
        { label: "Lean proof of the FFN-input effect", href: leanFfnInput },
        { label: "Lean proof for steps 1–9 and mask 675", href: leanFirstNine },
      ],
    },
    {
      title: "Step 10. Should we normalize the sum of the operand rows?",
      paragraphs: [
        "Suppose the operand sum is (½, 0, …) in 32 channels. Only the last of 32 blocks writes anything. Up copies the first coordinate through ReLU, then Down copies it into the second coordinate. Keep RMSNorm after Down and scale by 1/8. What changes if we normalize the starting state too?",
        "Bit 2048 acts on the sum of the two operand rows after the denominator's quarter-turn. If the sum is u, the switch sends u/√(RMS(u)² + ε) into both paths of the first block. The other RMSNorm sites are off in our example.",
        "Steps 1–9 leave eight masks, four pairs that differ only at bit 2048. On the sweep’s seeds 11, 17 and 23, the off setting reaches 100% by 10,000 updates in 33 of 36 runs and the on setting in 32. Seeds 29 and 31 bring this to five seeds at each depth, or 60 pairs. We fixed the switch on the table below.",
      ],
      table: {
        caption: "Runs reaching 100% by 10,000 updates with steps 1–9 fixed, on seeds 11, 17, 23, 29 and 31",
        headings: ["Depth", "Pairs", "Operand-sum RMSNorm off", "Operand-sum RMSNorm on"],
        rows: [
          ["32", "20", "20", "18"],
          ["64", "20", "19", "18"],
          ["128", "20", "17", "16"],
          ["All", "60", "56", "52"],
        ],
      },
      residualComparison: "operandSum",
      closingParagraphs: [
        "Give tokens 0 and 2 the rows (½, 0, …) and (0, ½, …), and all other tokens zero rows. Input 0 / 1 gives the sum above. With one nonzero coordinate s, RMSNorm changes it to R(s) = s/√(ε + s²/32). The last block keeps s on the first axis and writes R(s)/8 on the second. The two class scores are half of these coordinates.",
        "For s ≥ 0, R(s) < 8 because ε + s²/32 exceeds (s/8)². With ε = 10⁻⁵ we also have R(½) > 4, since ε + 1/128 < 1/64. Start with s = ½ and the write R(½)/8 exceeds ½. Class 2 wins. Start with s = R(½) and the first coordinate exceeds 4, with a write below 1. Class 0 wins.",
        "Off leads at every depth, so we leave bit 2048 off. That is the rule at work, not a clear effect: 8 pairs succeed only with the switch off and 4 only with it on, a split a fair coin gives with probability 0.39. Only after fixing it did we run seeds 37, 41, 43, 47 and 53, first for the four masks left by step 10 and then for their partners with bit 2048 on. Those seeds are a check the decision didn’t see. They give 53 perfect runs off and 47 on. Across all ten seeds the counts are 109 and 99 of 120, with off ahead at every depth: 40 to 36, 35 to 32, and 34 to 31. The check doesn’t hold for every pair, though. On the five new seeds, 675 reaches 100% in 13 runs and its partner 2723 in 14. Across all ten seeds, 675 leads 28 to 27 out of 30.",
        "The set bits now sum to 643 = 512 + 128 + 2 + 1. The two switches around ReLU add 16, 32, both, or neither. That gives masks 643, 659, 675 and 691.",
      ],
      sources: [
        { label: "Seed protocol for steps 10 and 11", href: experimentSource + "/README.md#L1124-L1258" },
        { label: "Lean proof of the operand-sum effect", href: leanOperandSum },
        { label: "Lean proof for steps 1–10 and the four retained masks", href: leanFirstTen },
      ],
    },
    {
      title: "Step 11. Should we normalize the output of ReLU?",
      paragraphs: [
        "ReLU leaves one active coordinate, with value ½. A Down weight of 1/100 sends 0.005 to the second coordinate. With RMSNorm already after Down, can adding another before Down change the prediction?",
        "Bit 32 divides the activations a by d = √(RMS(a)² + ε). Down is linear, so dividing its input by d divides its raw write w by d too.",
        "The full 1,000-update sweep has 453 perfect runs with post-ReLU RMSNorm off and 449 with it on. At the same cutoff, the four masks left by steps 1–10 have 11 off and 12 on across seeds 11, 17 and 23. Both gaps are the size chance produces. In the sweep, 300 pairs succeed only with the switch off and 296 only with it on.",
        "The table follows those four masks through 10,000 updates on all ten seeds, from 11 to 53, at each of three depths. Across these 60 matched pairs, on leads by three, with 53 perfect runs off and 56 on.",
      ],
      table: {
        caption: "Runs reaching 100% by 10,000 updates with steps 1–10 fixed, on the ten seeds from 11 to 53",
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
        "After Down, RMSNorm divides w by √(ε + RMS(w)²). If Down gives w/d instead, the two divisors multiply to d√(ε + RMS(w)²/d²) = √(εd² + RMS(w)²). Adding the first norm changes the epsilon term. That matters most for a small write.",
        "Give classes 0 and 2 the rows (½, 0, …) and (0, ½, …) in 32 channels, with all other rows zero. On input 0 / 1, let 31 blocks write zero and the last Up copy ½ into one ReLU unit. Use scale 1/8 and Down-output RMSNorm with the other sites off. The skip gives class 0 a score of ¼.",
        "A single coordinate y ≥ 0 becomes R(y) = y/√(ε + y²/32). Squaring shows R(y) > 4 exactly when y² > 32ε. With bit 32 off, Down writes 0.005 and 0.005² < 32ε. After RMSNorm and scale, the second coordinate is below ½. Class 0 wins.",
        "With bit 32 on, the activation becomes R(½) > 4, so Down writes more than 0.04. Its square exceeds 32ε, and the second coordinate after RMSNorm and scale exceeds ½. Class 2 wins.",
        "At 10,000 updates, the post-ReLU norm raises the perfect-run count from 27 to 28 with the pre-ReLU norm off (643 versus 675), and from 26 to 28 with it on (659 versus 691). We enable bit 32, but only by the rule: 4 pairs succeed only with it off and 7 only with it on, a split a fair coin gives with probability 0.55. The two masks left, 675 and 691, differ at bit 16 before ReLU.",
      ],
      sources: [
        { label: "Lean proof of the post-ReLU effect", href: leanAfterRelu },
        { label: "Lean proof for steps 1–11 and the two retained masks", href: leanFirstEleven },
      ],
    },
    {
      title: "Step 12. What does one more RMSNorm buy?",
      paragraphs: [
        "Both masks solve every held-out problem in 81 of 90 runs. With the same number of perfect runs, what does each update cost?",
        "Before running either mask, we chose twenty new seeds, the primes from 59 to 151. With the ten seeds from steps 10 and 11, that gives thirty seeds at each of depths 32, 64 and 128. The masks differ at bit 16, between Up and ReLU. We check held-out accuracy every ten updates, up to 10,000.",
        "We match runs at the same seed and depth. Each mean uses the updates to success only in pairs where both masks reached 100% by the cutoff.",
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
          ["Mean updates · ten earlier seeds (26 shared successes)", "1,280.4", "915.0"],
          ["Mean updates · twenty added seeds (48 shared successes)", "1,037.9", "1,236.7"],
          ["Mean updates · all thirty seeds (74 shared successes)", "1,123.1", "1,123.6"],
        ],
      },
      closingParagraphs: [
        "Seven pairs reach 100% only with 675, seven only with 691, and two with neither. In pairs where both masks succeed, 691 reaches 100% first in 17 of 26 on the ten earlier seeds and 26 of 48 on the twenty added seeds.",
        "The mean number of updates is lower for 691 on the ten earlier seeds and lower for 675 on the twenty added seeds. The pooled means differ by half an update.",
        "Could RMSNorm before ReLU disappear from the equations? Try dividing (−3, 2) by 2 before ReLU. You get (0, 1), just as if you'd divided after ReLU. For an Up output u and its activations a = ReLU(u), this gives ReLU(u/d) = a/d with the positive divisor d = √(ε + RMS(u)²).",
        "The next norm receives a or a/d. For a/d, its divisor is √(ε + RMS(a)²/d²). Multiply numerator and denominator by d to get a/√(RMS(a)² + εd²). Down therefore receives a/s in either mask. For 675, s² = RMS(a)² + ε. For 691, s² = RMS(a)² + εd².",
        "Write w = Down(a). Down sends w/s into its own RMSNorm, which gives w/√(RMS(w)² + εs²). The block scales this vector by g = 1/√(2L) at depth L and adds it to the incoming state x. In this equation the branch's RMSNorms act as one norm on w with an effective epsilon of εs².",
        "Subtract those effective epsilons at the same input x. The terms with RMS(a)² cancel, leaving ε₆₉₁ − ε₆₇₅ = ε²(ε + RMS(u)² − 1). The sign can go either way, depending on the size of the Up output.",
        "In CUDA, 675 skips a sum-of-squares reduction and a rescaling in the forward pass. In the backward pass it skips the extra gradient reduction and the recomputation of Up tiles for that gradient. We counted these operations in the kernels but did not time the two masks, so we can’t say how much faster 675 runs. One measure leans toward 691: among the 74 pairs both masks solved, 691 got there first in 43 and 675 in 31. A fair coin gives a split at least that uneven with probability 0.20, so we don’t count it as an effect. With the overall success counts tied and each mask having the lower mean number of updates in one cohort, we choose 675 because it does less work per update.",
        "Turning off bit 16 leaves one mask that satisfies all twelve choices. That's Capri-Norm, mask 675.",
      ],
      sources: [
        { label: "Finalist follow-up protocol and commands", href: experimentSource + "/README.md#L1260-L1340" },
        { label: "Lean equations for the two pre-ReLU paths", href: leanPreRelu },
        { label: "Lean proof for steps 1–12", href: leanFirstTwelve },
        { label: "Lean forward pass of Capri-Norm", href: leanCapriNorm },
      ],
    },
    {
      title: "How much do steps 7–12 really decide?",
      paragraphs: [
        "Steps 1–11 each kept the setting with more perfect runs, and step 12, a tie, went to cost. Step 10 kept its setting on a margin of 56 to 52. Before reading on, try to guess: if the operand-sum switch did nothing at all, how often would chance alone hand one side a margin like that?",
        "Only the pairs where exactly one setting reaches 100% tell the settings apart. Step 10’s decision seeds have twelve such pairs: eight for off and four for on. If the switch did nothing, each pair would be a coin flip. Twelve flips split 8 to 4 or more unevenly, in either direction, with probability 0.39. This count of one-sided pairs is called a sign test, and that probability is its two-sided p-value.",
      ],
      table: {
        caption: "Pairs in which exactly one setting reached 100%, and the probability of a split at least this uneven if the switch did nothing at all. The test treats each pair as an independent coin. Rows that name no update count use 10,000.",
        headings: ["Comparison", "Only off reached 100%", "Only on reached 100%", "Probability"],
        rows: [
          ["Step 7, final state (bit 64), 1,000 updates", "84", "34", "5·10⁻⁶"],
          ["Step 8, embedding rows, final norm off, 1,000 updates", "19", "49", "0.0004"],
          ["Step 8, the same pool at 10,000 updates", "16", "21", "0.51"],
          ["Step 9, FFN input (bit 4), seeds 11, 17, 23", "9", "2", "0.065"],
          ["Step 9, before ReLU (bit 16), left open", "12", "5", "0.14"],
          ["Step 10, operand sum (bit 2048), seeds 11 to 31", "8", "4", "0.39"],
          ["Step 10, check on seeds 37 to 53", "11", "5", "0.21"],
          ["Step 10, all ten seeds", "19", "9", "0.087"],
          ["Step 11, after ReLU (bit 32), ten seeds", "4", "7", "0.55"],
          ["Step 12, before ReLU (bit 16), thirty seeds", "7", "7", "1"],
        ],
      },
      closingParagraphs: [
        "Steps 7 and 8 pass this test easily, which says those switches aren’t inert. Their direction is a different question. All their pairs come from three seeds at three depths, so take each of those nine cells as one unit, as in step 8. Final-state RMSNorm off wins in 8 of them and normalized rows in 6. All three seeds agree on both, which by itself, as step 8’s sweep showed, means little. The t-tests on the cells give 0.019 and 0.047, far from the table’s 5·10⁻⁶ and 0.0004. Step 8’s pool stops separating on success by 10,000 updates, but its lead in speed holds in 7 of the 9 cells. From step 9 on, no probability falls below 0.05, the usual line, and the splits that decided steps 10 and 11 sit far above it. Pairs that share a seed and depth make lopsided splits easier to get by chance, so allowing for that would only weaken these further. Steps 9–11 are tie-breaks: the rule picked a side, and these runs would have allowed the other. Step 12 was a tie by its success count, and its one leaning measure, 43 to 31 for 691 on who finished first, has probability 0.20.",
        "So Capri-Norm is best read as one of the sixteen masks that survive step 8, chosen among them by margins that chance could have tipped, and then by cost. Whether those sixteen differ at all, the seeds we ran don’t answer.",
      ],
      sources: [
        { label: "Paired splits and the command that counts them", href: "https://github.com/fxeqxmulfx/transformer/blob/7b4b30b4955ea8da1b8c031bc778e0036b1e1cdd/experiments/rotate90_analytic/README.md#L1303-L1372" },
        { label: "paired_splits.sh", href: "https://github.com/fxeqxmulfx/transformer/blob/7b4b30b4955ea8da1b8c031bc778e0036b1e1cdd/experiments/rotate90_analytic/paired_splits.sh" },
      ],
    },
  ],
};
