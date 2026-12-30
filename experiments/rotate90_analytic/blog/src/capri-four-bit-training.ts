import type { Article } from "./articles.ts";

const snapshot = "https://github.com/fxeqxmulfx/transformer/blob/77f33fa7df2bd2fe0ec27446f4c697228801a5d5";
const coverageSnapshot = "https://github.com/fxeqxmulfx/transformer/blob/b44492d3429176d3ffc0c30a3b7bb85b46190f8b";
const dispersionSnapshot = "https://github.com/fxeqxmulfx/transformer/blob/10494d97833be609c98a400e64729510beadbfcc/experiments/rotate90_analytic";
const wordSnapshot = "https://github.com/fxeqxmulfx/transformer/blob/2eb28c235a5abb264899cfd5c00d5c9324d7dec9/experiments/rotate90_analytic";

const gradientProofs = "https://github.com/fxeqxmulfx/transformer/blob/5b79f5690292cf030220fe5dc2514d66eb7dd267/src/Transformer/CapriFourBit";
const gradientExperiment = "https://github.com/fxeqxmulfx/transformer/blob/15118a66bac9978d0ad325a8b95d45db81650f19/experiments/rotate90_analytic";

const backwardExperiment = "https://github.com/fxeqxmulfx/transformer/blob/d0e9d77c97f12f2f419c1b83ef815220978700fe/experiments/rotate90_analytic";

export const capriFourBitTraining: Article = {
  id: "capri-four-bit-training",
  title: "Capri Four-Bit Training (WIP)",
  lead: "A backward dot product should be 0.1. Can NVFP4, MXFP4 and INT4 all return 0.1 on average, and which of them learns every quotient modulo 97?",
  topic: "methods",
  createdAt: "2026-12-05T07:02:00Z",
  updatedAt: "2026-12-30T04:58:00Z",
  minutes: 29,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri NVFP4 v1 keeps Four Over Six rounding in the forward pass. In each backward matrix product, both operands share a random Hadamard transform, then round independently at scales large enough to cover every value. With exact rounding probabilities, Lean proves that the resulting dot product has the correct mean for any fixed pair of inputs.",
        "The full gradient can still be biased. One projection gives 4 on average where the original loss calls for 4.5. The corrected Capri NVFP4 recipe replays about half the batches in FP32. A fair bit makes the mean target the reference gradient, while the squared error per draw stays the same in exact arithmetic. In four paired trials the correction cost 28% more time and solved two tables versus three for v1.",
        "A second option keeps the training forward pass in FP32 and uses NVFP4 operands for every backward matrix product. It needs no reference gradient. In the same four pairs this cut fixed-budget time by 16.2% versus replay. Over 12 pairs this method and v1 each solved 11 tables.",
        "On the Blackwell GPU, batching the work that clears peak counters cut mean time to solve by 18.2% with mixed weights and 20.2% with all weights quantized. The default backward draw is now 4x8: one hash word serves eight coordinates, four bits each. Over 32 paired seeds per coverage it needed as many epochs as the 24-bit draw on average, but at this model's sizes its encoder is 27% slower, and mean time to solve rose by 0.7% with mixed weights and 0.8% with all weights.",
        "The opt-in 4x8-fit draw reduced both rounding variance and mean squared error on all 128 backward products we measured. Variance fell 75.6% for 32-term activation-gradient dots and 19.2% for 512-term weight-gradient dots. All-weights training cost 12.3% more per epoch in a paired 100-epoch run.",
        "A single shared word can also give every coordinate the existing 24-bit rounding probability. Spacing the draws across padded copies cut variance by 72% on held-out 32-term dots and 0.85% on full 512-term dots. Its paired encoder ran 16–24% faster at the measured Capri Micro sizes. Exact unbiasedness for arbitrary inputs would require probabilities such as one third, which a uniform 32-bit word cannot supply.",
        "In the earlier comparison with decoded operands, all ten mixed-precision methods solved every quotient on all 32 seeds within 1,000 epochs. With every weight use quantized, NVFP4 solved 32/32, MXFP4 solved 29–30/32 and symmetric INT4 solved 20–24/32, depending on the rotation.",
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
      title: "Why try four as well as six in the forward pass?",
      paragraphs: [
        "Take a group of 16 weights beginning (4, 3, 0, …). Suppose the largest magnitude elsewhere in the tensor is 2,688. The four-bit E2M1 magnitudes are 0, ½, 1, 1½, 2, 3, 4 and 6. Either sign is available. With a scale of 1 the group is exact. If we aim the peak at 6, the ideal scale is 4/6. Its nearest eight-bit scale is 11/16. The two weights now decode to 6 × 11/16 and 4 × 11/16, or 4⅛ and 2¾. Their total squared error is (⅛)² + (¼)² = 5/64. Four Over Six tries both and keeps the exact group.",
        "For the general rule, write M for the tensor’s largest magnitude and m for the peak in a group of 16 along the contraction. A nonzero tensor has a common scale t = M/(6 × 448), which was 1 in our example. The second factor in a decoded scale is an E4M3 number. Its nonnegative grid contains j/512 for j = 0,…,7 and (1 + j/8) × 2ᵉ for j = 0,…,7 and e = −6,…,8, up to and including 448. The largest E2M1 magnitude is 6. Those two endpoints explain the divisor 2,688.",
        "For each candidate cap c, either 4 or 6, round m/(ct) to the nearest E4M3 scale s and set d = ts. For each original entry vᵢ, the decoded candidate is zᵢ = d × nearest E2M1(vᵢ/d). The implementation chooses the even code at a midpoint and saturates at the grid endpoints. A zero candidate scale decodes the whole group to zero. An all-zero tensor also decodes to zero.",
        "Let E₄ and E₆ be the sums of (vᵢ − zᵢ)² for the two candidates. If E₄ ≤ E₆, we keep the cap-four encoding and incur E₄. Otherwise we keep cap six and incur E₆. Thus the achieved error is exactly min(E₄, E₆) in each group. With t fixed the groups are disjoint, so adding their minima gives the smallest tensor error attainable with those two choices per group.",
        "What does this tell us about the forward product? Let X and W be an activation and a weight matrix. Put hats on their decoded values, so the layer computes X̂Ŵ. Write A = X̂ − X and B = Ŵ − W. Multiplying out (X + A)(W + B) gives the exact error AW + XB + AB. For any matrix C, let ‖C‖ be the square root of the sum of its squared entries. Cauchy–Schwarz bounds each entry of a product CD squared by its row’s squared length times its column’s squared length. Summing gives ‖CD‖ ≤ ‖C‖‖D‖. Applying this and the triangle inequality gives 0 ≤ ‖X̂Ŵ − XW‖ ≤ ‖A‖‖W‖ + ‖X‖‖B‖ + ‖A‖‖B‖. The lower endpoint is attained when both operands are represented exactly.",
      ],
      sources: [
        { label: "Quartet II, §4.2 on forward quantization", href: "https://arxiv.org/abs/2601.22813v2" },
        { label: "Lean calculation for the (4, 3) forward example", href: snapshot + "/src/Transformer/NvidiaNVFP4/Section4_Training.lean" },
        { label: "GPU implementation of both forward candidates and their selection", href: snapshot + "/experiments/rotate90_analytic/src/engine/quartet_kernels.rs#L708" },
      ],
    },
    {
      title: "Why does the shared Hadamard transform preserve a dot?",
      paragraphs: [
        "With two coordinates, the transform sends (a, b) to ((a + b)/√2, (a − b)/√2). Try dotting that pair with the transformed (c, d). The cross terms cancel, leaving ac + bd. The 128-coordinate transform repeats this sum-and-difference operation across seven binary positions.",
        "Number the 128 rows and columns by seven-bit strings. The entry Hᵢⱼ of the normalized Hadamard matrix is (−1) raised to the parity of the bitwise dot of i and j, divided by √128. In the dot of a column with itself, each term is 1/128, so the sum is 1. For distinct columns j and k, choose a bit where they differ. Pair each row i with the row obtained by flipping that bit. Exactly one of its two column signs changes, so the paired terms cancel. Each row occurs in one pair. Every off-diagonal dot is zero, which proves HᵀH = I.",
        "The random part is a diagonal matrix D with entries +1 or −1. Multiplying by D flips selected input signs. Put R = HD. Its transpose times itself is DᵀHᵀHD = D² = I. Therefore (Rx)ᵀ(Ry) = xᵀy for every fixed choice of signs. The implementation draws one sign pattern per backward product and shares it across its rows, columns and 128-entry tiles. The last tile is padded on both sides with zeros before rotation. The original dot is the sum of the unpadded tile dots.",
      ],
      sources: [
        { label: "Lean proof of the signed Hadamard dot-product identity", href: snapshot + "/src/Transformer/Quartet/Hadamard.lean#L184" },
      ],
    },
    {
      title: "Proof that one backward dot has the correct mean with ideal coins",
      paragraphs: [
        "Fix a row x, a column y, and all the other entries of their operand tensors. Fix the signs of their shared transform R as well. The target is xᵀy, the sum of their coordinate products. We will prove that the mean of the rounded dot equals xᵀy. All expectations in this proof use fresh independent draws with the exact bracket probabilities.",
        "First we need two neighbors for every value. In either rotated tensor, let M be its largest absolute entry. If M is zero, every entry decodes to zero. Otherwise set the tensor scale to t = M/(6 × 448). In a nonzero group of 16 let m be its peak. Choose the smallest positive E4M3 scale s at least m/(6t). That scale exists because m ≤ M gives m/(6t) ≤ 448, and 448 is available. Hence 6ts ≥ m. The signed FP4 grid at scale ts reaches both −6ts and +6ts, so every value in the group lies inside its range. A zero group decodes exactly.",
        "Now fix one such value v. If it is on the grid, keep it. Otherwise let l < v < h be its two adjacent decoded values and put p = (v − l)/(h − l). The quantizer Q chooses h with probability p and l with probability 1 − p. Substituting p gives the mean.",
        "E[Q(v)] = (1 − p)l + ph = l + p(h − l) = v.",
        "Set a = Rx and b = Ry. For coordinate i, the left draw Qₗ(aᵢ) and right draw Qᵣ(bᵢ) are independent after fixing the tensors and R. Their expected product is therefore E[Qₗ(aᵢ)] E[Qᵣ(bᵢ)] = aᵢbᵢ. Summing this identity over the contraction gives",
        "E[∑ᵢ Qₗ(aᵢ) Qᵣ(bᵢ)] = ∑ᵢ aᵢbᵢ = (Rx)ᵀ(Ry) = xᵀRᵀRy = xᵀy.",
        "The last equality is the Hadamard identity we proved above. Summing the equalities over tiles gives the full dot, even when the two tensors have different global maxima. Setting R = I proves the identity ablation. Since the target xᵀy is the same for every sign pattern, averaging over the signs gives xᵀy again.",
      ],
      sources: [
        { label: "Lean proof that a representable covering scale exists", href: snapshot + "/src/Transformer/Quartet/Section3_SRCeilScale.lean#L50" },
        { label: "Lean proofs for the coordinate product, identity and shared-RHT dots", href: snapshot + "/src/Transformer/MosaicNVFP4/Section4_Gradients.lean#L71" },
      ],
    },
    {
      title: "Which two products does the local proof cover?",
      paragraphs: [
        "For an ordinary linear layer Y = XW, let Gᵢₖ be the incoming loss derivative for output entry Yᵢₖ. That output is the sum over j of XᵢⱼWⱼₖ. A small change to Xᵢⱼ contributes Wⱼₖ times that change. Multiplying by Gᵢₖ and summing over outputs k gives the input gradient (GWᵀ)ᵢⱼ. Changing Wⱼₖ instead contributes Xᵢⱼ times that change. Summing over examples i gives the weight gradient (XᵀG)ⱼₖ.",
        "Capri specifies the operands for those two backward products separately. The input gradient (Dgrad) uses the saved, decoded forward weight Ŵ. The weight gradient (Wgrad) uses the raw activation X that entered the projection. In Dgrad, apply the dot proof to row i of G and row j of Ŵ. The expected entry is ∑ₖ Gᵢₖ Ŵⱼₖ = (GŴᵀ)ᵢⱼ. In Wgrad, apply it to column j of X and column k of G. The expected entry is ∑ᵢ Xᵢⱼ Gᵢₖ = (XᵀG)ⱼₖ. This proves the two matrix identities entry by entry, conditional on the operands arriving at that multiplication.",
        "These are the targets of the chosen backward rule. In particular, differentiating a deterministic nearest-code cast as an ordinary scalar function would give zero inside a fixed rounding cell at fixed scale. The trainer passes derivatives through that cast. Forward errors can also change X and G before the local proof begins. The theorem uses real arithmetic and fresh independent uniform draws. The GPU uses FP32 arithmetic and separately keyed pseudorandom draws. The 24-bit draw uses 24 decision bits. The 2+2 draw and the 4x8 default resolve the probability on a sixteen-rank grid. Training convergence and hardware rounding effects therefore need their own tests.",
      ],
      sources: [
        { label: "Lean entry-product and backward dot theorems", href: snapshot + "/src/Transformer/MosaicNVFP4/Section4_Gradients.lean#L71" },
      ],
    },
    {
      title: "Can perfect backward coins recover the full gradient?",
      paragraphs: [
        "Take one column of 128 trainable weights beginning (6, 4.5, 0, …). Feed it the second coordinate vector (0, 1, 0, …). The output y is the second weight, 4.5. Give it the loss y²/2. What gradient should we get if we could average infinitely many backward passes?",
        "In full precision the loss derivative with respect to y is y. Moving the second weight by a small amount moves y by that same amount. Moving any other weight leaves y alone. So the full gradient begins (0, 4.5, 0, …).",
        "Now follow the forward cast. The tensor scale is 6/2,688 = 1/448. The first group also peaks at 6. The cap-four scale asks for 6 × 448/4 = 672, which saturates at 448. Cap six asks for 6 × 448/6 = 448. Either way the combined scale is 1. The neighbors of 4.5 are 4 and 6, so 4 wins. The input is represented exactly, since its peak 1 decodes as 6 × ⅙.",
        "The loss now sends back 4. The mean weight gradient is the raw input times 4, giving (0, 4, 0, …). Only one coordinate differs, so the Euclidean length of the bias is |4 − 4.5| = 0.5. Multiply every weight by a positive s. The tensor scale becomes s/448, both scale codes stay at 448 and the two outputs become 4s and 4.5s. The bias grows to s/2. With unrestricted real scales there is no finite universal bound.",
      ],
      sources: [
        { label: "Lean proof for all 128 coordinates and every shared sign pattern", href: gradientProofs + "/GradientCounterexample.lean" },
      ],
    },
    {
      title: "Where does the bias enter a deep network?",
      paragraphs: [
        "Suppose the incoming derivative G already contains noise from the next layer. Can we still average a product like GŴᵀ? Fix the batch, weights and forward pass. Ŵ is now fixed, so the mean of GŴᵀ is E[G]Ŵᵀ. The same argument works for XᵀG. Even the derivative of a nonlinear activation acts linearly on the incoming gradient once the activation’s forward input is fixed.",
        "Collect the live derivatives and the parameter gradients accumulated so far into one vector. Count steps backward from the loss. Write Bᵢ for the linear operation on that vector using the saved forward values. Suppose each random step has conditional mean Bᵢ applied to its incoming vector, given the preceding draws. Taking expectations again gives mᵢ₊₁ = Bᵢmᵢ, where mᵢ is the mean vector. This works for integrable states and allows the incoming vector to depend on every earlier draw.",
        "For full precision write rᵢ₊₁ = Aᵢrᵢ. Now subtract the two steps. Adding and subtracting Bᵢrᵢ gives mᵢ₊₁ − rᵢ₊₁ = Bᵢ(mᵢ − rᵢ) + (Bᵢ − Aᵢ)rᵢ. The first term carries forward the error we already had. The second measures what would change at this step even if the incoming derivative were exact.",
        "Start a bound at b₀ = ‖m₀ − r₀‖, the change in the loss derivative. Write ‖Bᵢ‖ for the largest factor by which Bᵢ can stretch a vector. The triangle inequality gives the next bound bᵢ₊₁ = ‖Bᵢ‖bᵢ + ‖(Bᵢ − Aᵢ)rᵢ‖. Repeat to the last step. Keeping only the parameter coordinates cannot increase Euclidean length, so the last bound covers ‖E[ĝ] − ∇L(W)‖ for this batch. In our one-column example the entire difference was already present at step zero.",
      ],
      sources: [
        { label: "Lean proof of the recursion for the mean and the bias bound", href: gradientProofs + "/GradientBias.lean" },
      ],
    },
    {
      title: "What can one extra bit fix?",
      paragraphs: [
        "If one outcome is 4, what other equally likely outcome would give a mean of 4.5? It has to be 5. Both outcomes are half a unit from the target, on opposite sides.",
        "Take the whole gradient q computed by v1. Draw a fresh fair bit independent of q. For zero, send q to AdamW. For one, run the same batch again at the same weights in full precision to get g. Send 2g − q. Averaging the two possibilities gives (q + 2g − q)/2 = g for every q. This works even if rounding the original dots introduced bias.",
        "The errors q − g and g − q have the same length. We changed their mean while keeping the squared distance to g on every draw. On the GPU, g is itself an FP32 reference. If rounding 2g − q adds an error δ, the midpoint becomes g + δ/2. Its distance to the real gradient is at most ‖g − ∇L(W)‖ + ‖δ‖/2. This argument concerns the gradient before AdamW on a fixed batch.",
        "We froze 19,488 weights at initialization and tried 256 rounding seeds on each of six settings. For mixed coverage and 512 examples, the distance from the original sample mean to the FP32 gradient was 12.58% of that gradient’s length. Averaging both bit outcomes for every draw reduced the relative distance to 1.88 × 10⁻⁹. A training update sees only one outcome. The root mean squared distance of a single draw was still 16.25%.",
        "With --recipe=capri-nvfp4 the trainer now uses this correction. On four paired runs of 200 epochs with decoded NVFP4, the extra FP32 pass ran on 4,058 of 8,000 steps. Total time rose from 9.93 to 12.70 seconds on an RTX 3050 Laptop GPU. Two corrected runs reached a perfect division table, compared with three for v1. Four pairs tell us little about the long-run solve rate. They do illustrate why we have to test training separately.",
      ],
      sources: [
        { label: "Lean proofs of the mean, squared error and finite-precision bound", href: gradientProofs + "/GradientBias.lean" },
        { label: "GPU replay before AdamW", href: gradientExperiment + "/src/engine/gradient_replay.rs" },
        { label: "Full-gradient checks, training results and reproduction inputs", href: gradientExperiment + "/README.md#how-biased-is-the-complete-capri-nvfp4-gradient" },
      ],
    },
    {
      title: "Can we skip the reference gradient?",
      paragraphs: [
        "Look back at the column where 4.5 became 4. What if we delay the first four-bit cast until the backward pass? The loss now sees 4.5. Its derivative is already right before the first coin is drawn.",
        "In a deeper network this requires keeping the original forward values at every layer. Then m₀ = r₀ and Bᵢ = Aᵢ at every step. The bound starts at zero, and the term ‖(Bᵢ − Aᵢ)rᵢ‖ is zero each time. That gives the original batch gradient in expectation under the same exact arithmetic and conditional rounding assumptions.",
        "Use --recipe=capri-nvfp4-backward for this tradeoff. Training takes one FP32 forward pass and one backward pass with NVFP4 operands for both products in each of nine projections. The sums, nonlinear derivatives and gradient storage still use FP32. We kept the mixed NVFP4 evaluation of v1 so that all three recipes had to answer the same 9,312 questions at the same precision.",
        "How close did the hardware get? We froze the initial weights and averaged 2,048 backward draws on 512 examples. With four random bits per coordinate, the distance to a separately computed FP32 reference was 4.252% of its length. With 24 random bits it fell to 0.403%, near the estimated sampling error of 0.400%. This is why this mode defaults to 24 random bits even though the numbers being multiplied have four bits.",
        "On seeds 65000–65003 the new mode solved all four tables by epoch 135. Running for all 200 epochs took 10.84 seconds total, versus 12.93 with replay and 10.56 for v1 in the same comparison. Stopping at the first perfect table gave 4.47 seconds versus 6.74 for v1. Would that advantage hold on another eight pairs? There the totals were 12.01 seconds versus 11.91 for v1. Each method solved 11 of the 12 tables overall.",
        "The remaining comparisons use the original --recipe=capri-nvfp4-v1 rule. To understand why a correct mean can still leave so much noise, zoom back in on one rounding decision.",
      ],
      sources: [
        { label: "Lean argument for the mean through a chain of backward operations", href: gradientProofs + "/GradientBias.lean" },
        { label: "Original forward values, 18 backward products and gradient sampling test", href: backwardExperiment + "/src/engine/quartet/backward_only.rs" },
        { label: "Paired runs and timing with and without early stopping", href: backwardExperiment + "/README.md#can-we-avoid-computing-a-second-gradient" },
      ],
    },
    {
      title: "How far can a single draw move?",
      paragraphs: [
        "Return to the interval from l to h and let Δ = h − l. Rounding up moves by (1 − p)Δ and rounding down moves by −pΔ. Weighting their squares by p and 1 − p gives the variance V = p(1 − p)Δ² = (v − l)(h − v). It ranges from zero on a grid point to Δ²/4 at the midpoint, because 4p(1 − p) = 1 − (2p − 1)². This is the price of preserving the mean across a gap.",
        "For rotated scalar operands a and b, let Vₐ and Vᵦ be their rounding variances. Their rounded second moments are a² + Vₐ and b² + Vᵦ. Independence makes the second moment of their product the product of those two moments. Subtracting its squared mean a²b² leaves a²Vᵦ + b²Vₐ + VₐVᵦ.",
        "Condition on the tensors and signs. With independent draws across coordinates as well as across operands, different summands in one dot have zero covariance. Its variance is the sum of the preceding expression over the contraction. That also gives its mean squared error because its bias is zero. Averaging this conditional variance over signs gives the overall variance since the conditional mean is fixed. Rotation changes the gaps each entry encounters. The witness below lets us measure the size of that effect on one dot.",
        "One hardware detail already matters before accounting for FP32 arithmetic. Suppose a magnitude chooses the upper neighbor when U < p, using a uniform draw from the lattice U = k/N for k = 0,…,N − 1, with N = 2²⁴ for the 24-bit draw and N = 16 for the four-bit draws, the 4x8 default among them. Exactly ⌈Np⌉ choices pass that test. The difference between the realized probability and p is less than 1/N. With exact endpoint arithmetic, the resulting absolute scalar mean error is therefore less than Δ/N for a positive gap, and zero for an exactly represented value. This calculation isolates probability resolution. The GPU also rounds arithmetic operations and generates its draws from a seed.",
      ],
    },
    {
      title: "How many random bits does a backward round need?",
      paragraphs: [
        "Suppose five of sixteen ranks should round a magnitude up. Number the ranks from 0 to 15. The rule is to round up when the rank is below 5. Reading the first two bits tells us which group of four contains the rank. The whole group 0–3 rounds up, and both groups 8–11 and 12–15 round down. Only the group 4–7 needs its last two bits. In that group, rank 4 alone rounds up.",
        "The same argument proves the rule for every cutoff. A cutoff divisible by four falls between groups. Every other cutoff splits exactly one of the four groups. With a uniform rank, the two-plus-two rule therefore requests 2 bits for an aligned cutoff and an average of 2 + 2 × ¼ = 2.5 bits otherwise. Three-plus-one first groups ranks into pairs. It requests 3 bits for an even cutoff and an average of 3 + ⅛ = 3.125 for an odd cutoff. Both rules return the same decision for every four-bit word. The GPU’s counter hash generates whole words, so these bit counts alone cannot predict elapsed time.",
        "What if we always stop after three bits? Then only the ranks 0, 2, 4, …, 14 are possible. At cutoff 5, the larger magnitude wins in three of eight cases instead of five of sixteen. At every odd cutoff its probability increases by exactly 1/16. At every even cutoff the two counts agree.",
        "Even the full four-bit decision has finite resolution. Inside a gap of width Δ, a target upper probability of 1/32 is exactly representable with a 24-bit draw. On the sixteen-rank grid, rank 0 rounds up and all other ranks round down, giving 1/16. The expected magnitude increases by Δ/32 in this example. Sharing the rotation and using independent operand coins cannot remove a scalar mean error of this kind.",
      ],
      sources: [
        { label: "Lean proof of three-plus-one equivalence and its bit count", href: "https://github.com/fxeqxmulfx/transformer/blob/80e14445770a9f601901d20215d60c61e558bb0c/src/Transformer/CapriFourBit/ThreePlusOne.lean" },
        { label: "Lean proofs for two-plus-two and the fixed three-bit excess probability", href: "https://github.com/fxeqxmulfx/transformer/blob/80e14445770a9f601901d20215d60c61e558bb0c/src/Transformer/CapriFourBit/TwoPlusTwo.lean" },
      ],
    },
    {
      title: "One dot product distinguishes Capri from Mosaic",
      paragraphs: [
        "Take a 128-entry gradient g beginning (1, 0.1, 0, …) and a weight w beginning (0, 1, 0, …). Their dot is exactly 0.1. Mosaic rotates both operands, applies MS-EDEN to g and Four Over Six to the other operand. We can do the entire calculation with two magnitudes.",
        "Start with positive signs and write r = 1/(10√128). The first two Hadamard columns are constant and alternating, so the rotated gradient alternates between 11r and 9r. The rotated weight alternates between +1/√128 and −1/√128. Four Over Six preserves w before rotation and preserves these values afterward. In each case the only nonzero magnitude is the tensor peak, so the cap-six branch encodes it exactly as a 6.",
        "Every 16-entry gradient group has the same peak 11r as the tensor. For this case MS-EDEN’s initial E4M3 group code is 256, and its tensor scale is 11r/(256c), where c = 6 × (16/17)/0.93 = 3200/527. Their product scales 11r to c ≈ 6.072 and 9r to 9c/11 ≈ 4.968. The nearest E2M1 codes are 6 and 4. The second magnitude falls just below the midpoint of 4 and 6.",
        "MS-EDEN then corrects the scale so that the dot of the original group with the rescaled codes equals the group’s squared length. With eight copies of each magnitude, the common factor of eight cancels. The physical scale d satisfies d × (11r × 6 + 9r × 4) = (11r)² + (9r)². Hence d = 202r²/(102r) = 101r/51. In units of the tensor scale, this asks E4M3 to store 256c × 202/(11 × 102), between 256 and 288. Those are adjacent codes. Stochastic rounding between them has exactly the requested mean by the scalar proof above.",
        "For positive signs the expected dot is therefore 64 × (6 − 4)d/√128 = 101/510. Does another sign choice rescue it? Let u and v be the signs on the two nonzero inputs and let ηᵢ alternate between +1 and −1. The rotated gradient is (10u + vηᵢ)r, its code is 5u + vηᵢ, and the rotated weight is vηᵢ/√128. Flipping signs or exchanging the two magnitudes leaves the corrected scale unchanged. Summing the products gives d × ∑ᵢ(5uvηᵢ + 1)/√128. The alternating part cancels, leaving 128d/√128 = 101/510 for every sign choice. The bias is 101/510 − 1/10 = 5/51.",
        "The expectation here averages over the initially uniform scale coins. Mosaic reuses a scale-coin pattern across steps in its main experiments. One biased dot is sufficient to disprove a guarantee for every input. Its effect on a trained model is a separate measurement.",
      ],
      table: {
        caption: "One dot in each backward layout over 2,048 GPU seeds using the 24-bit reference draws. The exact means use ideal coins. Each ± value is one Monte Carlo standard error.",
        headings: ["Backward recipe", "Exact mean", "Dgrad GPU mean ± SE", "Wgrad GPU mean ± SE"],
        rows: [
          ["Mosaic NVFP4", "101/510", "0.197862 ± 0.000079", "0.197919 ± 0.000076"],
          ["Capri NVFP4 v1", "1/10", "0.099954 ± 0.000251", "0.100044 ± 0.000248"],
          ["Identity ablation", "1/10", "0.100749 ± 0.000749", "0.100993 ± 0.000753"],
        ],
      },
      closingParagraphs: [
        "On this input the rotation reduces the spread of Capri’s estimate. To see what that buys during training, we need a test that lasts longer than one multiplication.",
      ],
      sources: [
        { label: "Mosaic NVFP4 recipe, Table 1 and §4.1", href: "https://arxiv.org/abs/2610.24343v1" },
        { label: "Lean calculation of the MS-EDEN mean for every sign pattern", href: snapshot + "/src/Transformer/Quartet/Section3_EdenVectorBias.lean" },
        { label: "Lean proof of the 5/51 bias with Mosaic’s second operand", href: snapshot + "/src/Transformer/MosaicNVFP4/Section4_Gradients.lean#L33" },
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
        "Four seeds distinguished Capri from its identity ablation, all favoring rotation (two-sided exact McNemar p = 0.125). On the earlier 32 seeds the ablation solved 31 and Capri solved 30. In the first new cohort, runs averaged 1.275 seconds with rotation and 1.118 seconds without it. The Blackwell GPU decoded FP4 operands before matrix multiplication and accumulated in FP32. The times include evaluation and early stopping.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "What changed when we tuned the learning rate?",
      paragraphs: [
        "On nine historical seeds we tried four schedules for each recipe, selecting first by solve count and then by mean capped epochs. Capri with rotation selected peak rate 0.025. The identity ablation, Mosaic and Quartet selected 0.035. With those choices frozen, the second new cohort gave Capri 29/32 solves, identity and Quartet 30/32 each, and Mosaic 32/32.",
        "We then filled in the two missing rate–rotation combinations on those same seeds. At 0.025, rotation solved 29/32 and identity 28/32. At 0.035, they solved 32/32 and 30/32. That last rotation run contributes the second 32/32 cell above. The 64/64 result therefore describes a fixed-rate comparison. The nine-seed tuning rule produced a different outcome.",
      ],
      sources: [
        { label: "Training protocol, per-cohort results and reproduction commands", href: snapshot + "/experiments/rotate90_analytic/README.md#capri-nvfp4-wip-and-mosaic-on-modular-division" },
      ],
    },
    {
      title: "Can every weight use NVFP4, including the input lookup?",
      paragraphs: [
        "Mosaic reports that its all-NVFP4 Nemotron-H 8B run diverged past 300 billion tokens. Its main recipe kept the final 15% of layers in BF16. Our four-block model lets us ask a narrower question. Can it still get all 9,312 quotients right when every trainable weight is used in four-bit form?",
        "We tested three ways of running the same model. The mixed recipe keeps the last down projection and classifier in BF16. The second quantizes all nine projections, while the two input lookups still read full-precision normalized embedding rows. The third casts that tied table once per forward pass and uses the same decoded rows for both input tokens and for the classifier. This covers every forward weight use. The master weights, AdamW moments, normalization and accumulation use FP32. The lookup backward scatters its gradient to the selected normalized rows using a straight-through rule.",
        "To see the lookup rule, let E be the normalized vocabulary table and Ê its decoded copy. A lookup of token a returns row Êₐ. If u is the derivative arriving at that row, its pairing with a small row change is ∑ⱼ uⱼ dÊₐⱼ. Only row a occurs, so the lookup contributes u to row a and zero to the others. Repeated tokens add their contributions. Passing that sum through the cast with the identity derivative sends it to E, where it adds to the classifier’s weight-gradient contribution before differentiation through row normalization.",
        "All arms shared seeds 64000–64031, data splits, initialization, batch order, peak learning rate 0.035 and weight decay 0.03. The 400-epoch runs restarted from the same initializations. Both schedules used 20 warmup updates and ended with 500 cosine-decay updates. The longer schedule moved the start of decay from epoch 150 to epoch 350. The times below include evaluation and runs that reached the cap.",
      ],
      table: {
        caption: "Perfect tables out of 32 fresh seeds and mean time per run on the Blackwell GPU. A dash marks an unmeasured setting.",
        headings: ["FP4 coverage", "200 epochs", "Mean seconds", "400 epochs", "Mean seconds"],
        rows: [
          ["Seven projections", "29/32", "1.123", "32/32", "1.196"],
          ["All nine projections", "23/32", "1.833", "—", "—"],
          ["All nine and input lookup", "14/32", "1.957", "29/32", "3.501"],
        ],
      },
      closingParagraphs: [
        "At 200 epochs, 16 seeds solved only with mixed precision and one solved only with every weight use quantized (two-sided exact McNemar p = 0.000275). Mean capped epochs were 125.34, 181.22 and 194.75 in table order. On the nine historical seeds the respective solve counts were 9, 8 and 3.",
        "With the longer schedule the mixed recipe averaged 138.38 epochs and the all-weights recipe averaged 366.69. Of the 29 all-weights successes, six reached a perfect table by epoch 350 and 23 during the final decay. On seed 64018 the first perfect checkpoint moved from epoch 178 on the short schedule to epoch 370 on the long one. Both runs used four bits for every forward weight, down to the two rows that supplied the input tokens.",
      ],
      sources: [
        { label: "Mosaic’s BF16 layer experiment, Figure 2", href: "https://arxiv.org/abs/2610.24343v1" },
        { label: "All-weights training results, precision policy and reproduction commands", href: coverageSnapshot + "/experiments/rotate90_analytic/README.md#can-capri-nvfp4-v1-use-four-bit-weights-in-every-layer" },
      ],
    },
    {
      title: "Does the proof survive a change to MXFP4 or INT4?",
      paragraphs: [
        "Suppose a block peaks at 7. MXFP4 has a largest element code of 6 and restricts the block scale to a power of two. Scale 1 would clip the peak, so the backward encoder takes scale 2. At this scale the neighboring values around 7 are 6 and 8. A fair coin preserves 7 in the mean. On the symmetric INT4 grid the largest code is 7. Scale 1 covers the same block, and 7 is exact. At a small value such as ¼, MXFP4’s first positive code at scale 1 is ½, while INT4’s is 1. Which grid has the smaller gap depends on the value and the block that contains it.",
        "Both ports use 32 adjacent entries per block and one E8M0 scale, whose finite values are powers of two from 2⁻¹²⁷ through 2¹²⁷. MXFP4 uses the standard E2M1 grid. Our custom INT4 port uses all integers from −7 through 7. Forward compares candidates aimed at 4 and 6 for MXFP4, or 4 and 7 for INT4. Backward picks the smallest legal covering scale after the shared rotation, then rounds independently on both operands. For each fixed block peak in the covering range the same two-neighbor calculation gives the correct scalar mean. Multiplying the two means and summing proves the dot result for both formats. Lean checks the entire 128-entry contraction with four 32-entry blocks.",
      ],
      sources: [
        { label: "OCP Microscaling Formats v1.0, §§5.2–5.4", href: "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf" },
        { label: "Lean proofs for the MXFP4 and INT4 ports", href: "https://github.com/fxeqxmulfx/transformer/blob/d347686f66176121b619a827f7e8e4f96258cb55/src/Transformer/CapriFourBit.lean" },
        { label: "Paired GPU results and reproduction commands for all three formats", href: "https://github.com/fxeqxmulfx/transformer/blob/e088eb6d20ba61aeece99b7356a9f6e033fe261b/experiments/rotate90_analytic/README.md#porting-capri-to-mxfp4-and-symmetric-block-int4" },
      ],
      table: {
        caption: "Full-table solves on 32 fresh paired seeds (65000–65031), with the same 200-epoch schedule and shared rotation.",
        headings: ["Format", "Mixed solves", "Mixed mean epochs", "All-weights solves", "All-weights mean epochs"],
        rows: [
          ["NVFP4", "30/32", "111.25", "17/32", "193.00"],
          ["MXFP4", "24/32", "150.31", "2/32", "199.97"],
          ["Symmetric INT4", "25/32", "164.31", "0/32", "200.00"],
        ],
      },
      closingParagraphs: [
        "We restarted the all-weights runs on the first nine seeds with a 400-epoch schedule. NVFP4 went from 5/9 solves on the short schedule to 9/9. MXFP4 went from 0/9 to 5/9, with all five perfect checkpoints between epochs 394 and 399. INT4 stayed at 0/9. Its median final checkpoint missed six of the 4,656 held-out quotients, and two missed just one. The ideal backward dot has the correct mean in all three formats. Getting the last quotient right still depended on the grid and the training schedule.",
      ],
    },
    {
      title: "What changes when the model has 1,000 epochs?",
      paragraphs: [
        "On seed 65000, all-weights INT4 with a shared rotation first solved the entire division table at epoch 986. Its identity counterpart reached the same point at epoch 992. Neither had solved this seed under the 400-epoch schedule. Was that slow finish typical?",
        "We restarted all sixteen methods on the same 32 seeds as the 200-epoch format comparison. Each used the four-block, 19,488-parameter SiLU model, AdamW at learning rate 0.035 and weight decay 0.03. There were ten updates per epoch. After a 20-update warmup, the rate stayed constant through epoch 950, then decayed over the final 500 updates. Each run stopped at the first checkpoint that got all 9,312 equations right, or at epoch 1,000.",
        "Start with mixed precision. Seven residual projections used the four-bit rule under test. The last down projection and tied output head used BF16, and the input lookup read the normalized embedding rows in FP32. Every method solved every seed before decay. The count by epoch 400 shows which ones needed the extra time.",
      ],
      table: {
        caption: "Mixed precision on seeds 65000–65031. Each count uses the same 1,000-epoch schedule. Mean seconds include training and evaluation on one Blackwell GPU.",
        headings: ["Method", "By 400", "By 950", "By 1,000", "Mean epochs", "Mean seconds"],
        rows: [
          ["Quartet II (matched precision)", "32/32", "32/32", "32/32", "122.19", "1.0913"],
          ["Mosaic", "32/32", "32/32", "32/32", "136.38", "1.2241"],
          ["NVIDIA v2", "32/32", "32/32", "32/32", "145.28", "1.3375"],
          ["Four Over Six / NVIDIA", "32/32", "32/32", "32/32", "143.84", "1.2225"],
          ["Capri NVFP4 · shared RHT", "32/32", "32/32", "32/32", "117.38", "1.0575"],
          ["Capri NVFP4 · identity", "32/32", "32/32", "32/32", "128.22", "1.1472"],
          ["Capri MXFP4 · shared RHT", "31/32", "32/32", "32/32", "188.25", "1.4444"],
          ["Capri MXFP4 · identity", "29/32", "32/32", "32/32", "195.88", "1.5047"],
          ["Capri INT4 · shared RHT", "30/32", "32/32", "32/32", "222.75", "1.7022"],
          ["Capri INT4 · identity", "31/32", "32/32", "32/32", "214.62", "1.6534"],
        ],
      },
      closingParagraphs: [
        "Shared-RHT Capri NVFP4 had the lowest mean time on this cohort. Its 117.38 mean epochs were close to Quartet II’s 122.19. On paired seeds, Capri finished in fewer epochs 17 times and Quartet 15 times. The timing gap was about 34 milliseconds per run in a trainer that decodes the four-bit operands before multiplication.",
      ],
    },
    {
      title: "Can all four-bit weights recover the last quotient?",
      paragraphs: [
        "Now quantize the last down projection, the tied output head and the input lookup too. Keep the optimizer’s master weights, moments, normalization and accumulation in FP32. At epoch 950, both NVFP4 variants had solved most seeds. Across the four all-weights MXFP4 and INT4 variants, the number of perfect tables was still zero.",
      ],
      table: {
        caption: "All forward weight uses quantized, on the same 32 seeds. An unsuccessful run contributes 1,000 epochs and its full elapsed time to the means.",
        headings: ["Method", "By 400", "By 950", "By 1,000", "Mean capped epochs", "Mean seconds"],
        rows: [
          ["Capri NVFP4 · shared RHT", "13/32", "29/32", "32/32", "520.19", "5.2606"],
          ["Capri NVFP4 · identity", "13/32", "31/32", "32/32", "465.22", "4.6409"],
          ["Capri MXFP4 · shared RHT", "0/32", "0/32", "29/32", "988.41", "8.3078"],
          ["Capri MXFP4 · identity", "0/32", "0/32", "30/32", "987.09", "8.2603"],
          ["Capri INT4 · shared RHT", "0/32", "0/32", "24/32", "994.66", "8.3344"],
          ["Capri INT4 · identity", "0/32", "0/32", "20/32", "994.28", "8.3331"],
        ],
      },
      closingParagraphs: [
        "The final 50 epochs brought shared-RHT MXFP4 to 29/32 and INT4 to 24/32. With identity these counts were 30/32 and 20/32. For INT4, ten seeds succeeded only with RHT and six only with identity. The eight shared-RHT runs that missed a perfect table ended just one to seven held-out quotients short.",
        "At all-weights coverage, NVFP4 with identity took the least mean time to achieve 32/32. Shared RHT reached the same count. Rotating the operands preserves the exact dot product, while the element grid and the rotation change the noise seen by the optimizer. The late solves leave a concrete question: how many epochs would those last quotients need if decay began sooner at the same total budget?",
      ],
      sources: [
        { label: "Results from 512 GPU runs, trajectory checks and reproduction commands", href: "https://github.com/fxeqxmulfx/transformer/blob/29635277398203109d53a6d8a859767321bae32c/experiments/rotate90_analytic/README.md#four-bit-training-with-a-1000-epoch-budget" },
      ],
    },
    {
      title: "Which compressed draw solved the division table fastest?",
      paragraphs: [
        "We kept the model, the shared rotation, the native packed multiply and the optimizer schedule fixed. On each of the same 32 seeds, every draw solved all 9,312 equations before the 1,000-epoch cap at both weight coverages. Two-plus-two and three-plus-one had identical held-out accuracy at every recorded epoch and solved at the same epoch for every seed.",
      ],
      table: {
        caption: "Mean epochs and seconds to solve modular division by 97 on seeds 65000–65031 with native E2M1 pair conversion. Mixed coverage keeps the final down projection and readout in BF16.",
        headings: ["Backward draw", "Mixed epochs", "Mixed seconds", "All-weights epochs", "All-weights seconds"],
        rows: [
          ["3+1", "138.06", "1.0369", "491.94", "4.1159"],
          ["2+2", "138.06", "1.0125", "491.94", "4.0925"],
          ["Fixed 3", "159.25", "1.1806", "509.78", "4.2347"],
        ],
      },
      closingParagraphs: [
        "Two-plus-two had the lowest mean time to solve in this replay. The isolated backward encoders for 2+2 and 3+1 both took about 1.55 µs. Fixed three-bit reduced that to about 1.34 µs, but needed more epochs on average. Timing a single conversion and timing a full solve answer different questions.",
        "With --recipe=capri-nvfp4-v1, the Capri Micro trainer uses the 4x8 backward draw for both shared RHT and identity at either weight coverage. One hash word serves eight coordinates, four bits each. For Blackwell and after, the trainer selects the multiplication path by device capability. The tested Blackwell GPU uses native packed NVFP4 multiplication and the eight-coordinate converter. Devices that take the decoded path use the same draws. Add --rounding-coins=24 for the 24-bit draw used in the comparisons above, --rounding-coins=2+2 for the compressed draw, or --decoded-nvfp4 --rounding-coins=24 to replay the original decoded 24-bit recipe.",
      ],
      sources: [
        { label: "Capri trainer defaults and reference flags", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/rotate90_analytic/README.md#how-many-rounding-bits-does-native-capri-nvfp4-need" },
        { label: "Matched native GPU results, encoder profiles and reproduction commands", href: "https://github.com/fxeqxmulfx/transformer/blob/9db99d9e88a8cfc997c3685deb2ea3312b8f802d/experiments/rotate90_analytic/README.md#how-many-rounding-bits-does-native-capri-nvfp4-need" },
      ],
    },
    {
      title: "Can we keep all 24 bits and still train faster?",
      paragraphs: [
        "Why spend 24 random bits to store a four-bit weight? The random number decides which of two neighboring FP4 values to keep. Once that decision is made, Capri can discard the draw and pack two chosen values into a byte.",
        "When targeting sm_120a, the CUDA 13.5.37 assembler accepts nearest-even conversion from FP32, FP16 or BF16 pairs to packed FP4. It also accepts the block-scaled NVFP4 matrix multiply with FP32 accumulation. It rejects the four-value stochastic conversion, cvt.rs.satfinite.e2m1x4.f32. The same instruction assembled for sm_100a, sm_103a and sm_107a in compile-only checks. On the Blackwell GPU, Capri makes the stochastic choice in software and packs it with the native pair instruction.",
        "Would taking fewer bits from the same hash make that choice cheaper? For a 512 × 128 operand, encoding took 1.611 µs per launch with 24 bits, 1.615 µs with 16 and 1.616 µs with eight. Against the 24-bit reference, the 16-bit draw changed 37 of 4,194,304 codes and the eight-bit draw changed 8,191. Neither shorter draw sped up the encoder at either tested size. The 8- and 16-bit runs measured the encoder alone.",
        "The training trace showed where the GPU was spending time. Each time Capri needed an operand’s largest magnitude, it launched a GPU kernel to write one zero into a fresh counter. Clearing 256 counters per launch costs 1,016 extra bytes of scratch. Over three epochs, the number of clear launches fell from 1,820 to eight with mixed weights and from 2,340 to ten with all weights quantized. Each operand still starts with a zero and receives the same draw.",
      ],
      table: {
        caption: "Mean training and evaluation time to solve all 9,312 equations on the Blackwell GPU. The four-block, 19,488-parameter SiLU model solved all 32 seeds at each of the six settings within 1,000 epochs. Mixed coverage keeps the final down projection and readout in BF16.",
        headings: ["Capri configuration", "Mixed weights", "All weights"],
        rows: [
          ["24 bits, individual clears", "0.9697 s", "4.2534 s"],
          ["24 bits, batched clears", "0.7928 s", "3.3937 s"],
          ["2+2, batched clears", "0.8534 s", "3.3116 s"],
        ],
      },
      closingParagraphs: [
        "With the 24-bit draw, batching made every seed faster at both coverages. Each run reached the same accuracy at every recorded epoch and solved the table at the same epoch as before.",
        "Why does the fastest draw change between columns? With mixed weights, the batched trainer needed 129.38 epochs on average at 24 bits and 138.06 at 2+2. With all weights quantized, the two draws cost almost the same per epoch (6.721 and 6.732 ms), but 2+2 solved in 491.94 epochs on average and 24-bit took 504.94. On these seeds, the difference came from how many epochs it took to learn the last quotient.",
      ],
      sources: [
        { label: "Paired GPU timings, encoder measurements and reproduction commands", href: "https://github.com/fxeqxmulfx/transformer/blob/3cb814afd80ec561e70476cb39d19136ec65348c/experiments/rotate90_analytic/README.md#can-the-24-bit-path-solve-the-table-faster" },
        { label: "NVIDIA PTX conversion instructions and supported targets", href: "https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt" },
      ],
    },
    {
      title: "How much GPU work does a one-bit draw actually save?",
      paragraphs: [
        "Take the 24-bit encoder and open the program the Blackwell GPU actually executes. Two machine instructions tell us what a shorter draw would change. A shift keeps the top 24 bits of a 32-bit hash, and a multiply scales that integer by 2⁻²⁴. To make a one-bit draw we changed the shift to 31 and the multiplier to ½. The GPU still executes the same instructions, and each packed weight still occupies four bits.",
        "On a 512 × 128 operand, all seven widths we tried, from one through 24 bits, took between 1.534 and 1.536 µs per launch. The one-bit edit changed 1,067,376 of 4,325,376 packed codes on the same inputs and keys. Suppose the target probability is 1/8. With one random bit the possible draws are zero and ½. Only zero falls below 1/8, so we pick the upper neighbor half the time.",
        "The grouped 3+1 and 2+2 schemes take a different route. Several coordinates use different bits of the same hash word, and a second hash can supply the last bit. They made the same choices as the grouped eager four-bit encoder, which always computes the second hash. On the same operand, eager four-bit took 1.694 µs, 3+1 took 1.784 µs and 2+2 took 1.804 µs. Avoiding a hash on some coordinates has to pay for the extra decision on each GPU warp.",
        "Two neighboring values in a packed byte already use the same hash word in the grouped three-bit scheme. Computing it once for the pair reduced encoder time from 1.571 to 1.507 µs while preserving every tested rounding decision. This is where a short draw saved GPU work. In a four-seed replay, all eight paired accuracy curves matched across mixed and all-weights coverage.",
      ],
      table: {
        caption: "Mean seconds to solve all 9,312 divisions with all weights quantized. We chose eight bits after the first eight seeds, then ran that comparison on the remaining 24. Both draws solved every seed.",
        headings: ["All-weights cohort", "24-bit draw", "8-bit draw"],
        rows: [
          ["First 8 seeds", "3.6212", "2.6463"],
          ["Next 24 seeds", "3.3796", "3.7650"],
          ["All 32 seeds", "3.4400", "3.4853"],
        ],
      },
      closingParagraphs: [
        "The first eight seeds made eight bits look faster. On the next 24, it took fewer epochs nine times and more epochs fifteen times. One-bit rounding also looked promising with mixed weights, solving all eight initial seeds, but solved only four of those seeds with all weights quantized. The trainer kept its 24-bit default.",
      ],
      sources: [
        { label: "Machine-code edits, cubin timings and modular-division replays", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/rotate90_analytic/README.md#what-changes-when-the-sass-draw-uses-fewer-bits" },
      ],
    },
    {
      title: "Can a shorter draw skip a hash instead?",
      paragraphs: [
        "Changing the width left every machine instruction in place, so it could never have been faster. Where is the work a shorter draw might remove? Each GPU thread encodes one packed byte, which holds two coordinates, and calls the keyed hash once for each. The hash returns 32 bits, and the 24-bit draw keeps 24 of them. Before reading on, try to answer: what is the widest draw for which one hash call can serve both coordinates?",
        "Sixteen bits. Give the high half of one word to the even coordinate and the low half to the odd one. On the 512 × 128 operand that encoder took 1.486 µs per launch, against 1.534 µs for 24 bits, or 3.1% less. To see how much any draw could save, we also removed the hash and let every coordinate reuse the launch key. That is no longer stochastic rounding, since every coordinate gets the same draw, but it marks a floor: 1.443 µs.",
        "Would one bit, or four, go lower still? Not in this layout. Two k-bit ranks need 2k random bits, and one hash supplies 32. Lean proves that every width from 1 to 16 bits needs exactly one 32-bit word per byte, and every width from 17 to 32 needs two. A warp issues each hash instruction for all 32 lanes at once. The same thresholds hold per warp even if lanes trade words by shuffles. Sixteen bits already sits at the minimum. Lean also proves that, for a uniform word, the two halves give independent decisions with exact 16-bit probabilities.",
        "So a short draw can be faster, but only because it removes a hash call. The saving is also small where it matters. Training launches the encoder about 280 times per epoch with mixed weights. At 0.048 µs per launch that is about 13 µs of a 6.1 ms epoch, near 0.2%, less than the 1.3% by which two runs with identical encoder costs already differed. For a narrower draw to pay, one thread would have to encode more than two coordinates, and that changes the rest of the kernel as well.",
        "We tried it: 32 threads per row, each loading four values at once and drawing four bits per coordinate from one hash. Before reading on, guess: should four bits beat eight here? They should not, because 4 × 8 = 32 bits still fits in one hash word. At 512 rows they took 1.6000 and 1.5983 µs. The bigger surprise was the layout itself. With the same 24-bit draws, four coordinates per thread took 10.5% longer than two at 512 rows. Cutting the hash calls from four to one won back only part of that, so the four-bit encoder ended 4.3% slower than the two-coordinate 24-bit encoder, and 10.2% slower at 2,048 rows. It pulled ahead only on operands of 8,192 rows and more, and was 14.9% faster at 65,536 rows. In training, this model never launches the encoder on more than 512 rows, so the trainer kept its 24-bit draw and two-coordinate layout.",
      ],
      sources: [
        { label: "Hash-removal timings, verification and commands", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/rotate90_analytic/README.md#can-a-shorter-draw-remove-a-hash" },
        { label: "Lean proof of the hash-word thresholds", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/CapriFourBit/HashWords.lean" },
        { label: "Four coordinates per thread: timings and verification", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/rotate90_analytic/README.md#does-a-four-bit-draw-pay-with-four-coordinates-per-thread" },
      ],
    },
    {
      title: "What if one hash serves eight coordinates?",
      paragraphs: [
        "Four coordinates still left half of each hash word unused, which is why four bits could not beat eight. Double the work per thread once more: 16 threads per row of 128, eight values per thread, and eight four-bit nibbles that use all 32 bits of a single word. Eight-bit draws now need two hashes per thread, and 24-bit draws at least six. Before reading on, guess: does four bits finally win?",
        "It does, by a little. One hash instead of two made the four-bit encoder 1.2% faster than eight bits at 512 rows, and going from eight hashes to one saved 11%. The layout, once again, mattered more. With the same 24-bit draws, eight coordinates per thread took 41% longer than two at 512 rows. The four-bit version ended 25% slower than the two-coordinate 24-bit encoder at 512 rows and 34% slower at 32 rows, then 18% faster at 2,048 rows and 39% faster at 65,536. The crossover moved down, to somewhere between 512 and 2,048 rows.",
        "Which side of it does training sit on? We traced three epochs and read the size of every encoder launch. All of them covered between 32 and 512 rows of 128 coordinates. So, for this model, the new encoder lands on the slow side.",
        "The trainer now uses it by default anyway, so the cost should be measured where it counts. In training, an encoder launch took 1.67 µs instead of 1.32 µs. Each epoch took 1.5% longer with mixed weights and 0.6% longer with all weights quantized. Over 32 paired seeds per coverage, both draws solved every table. The four-bit draw finished in fewer epochs on 15 mixed seeds and 17 all-weights seeds, so it neither helped nor hurt learning in any consistent way. Mean time to solve rose by 0.7% and 0.8%. On ordinary inputs, the same kernel was up to 42% faster than the trainer's 24-bit encoder, but only on larger operands than this model ever launches.",
        "What does the rounding give up? Each coordinate now compares its rank with its probability on a sixteen-step grid, exactly as the 2+2 draw did, so an ideal 1/32 still becomes 1/16. You might worry that eight coordinates sharing one word would make their decisions depend on one another. Lean proves they do not, as long as the word is uniform: for any eight cutoffs, the words on which all eight round up number exactly the product of the single-coordinate counts. Each coordinate alone has the fixed four-bit probability, so the earlier bound on its mean error carries over unchanged.",
        "The choice of draw has become a question about operand size. On small operands the hash is cheap and the layout is expensive; on large ones it is the other way around. This model has only small operands.",
      ],
      sources: [
        { label: "Eight coordinates per thread: timings, verification and launch sizes", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/rotate90_analytic/README.md#does-a-four-bit-draw-pay-with-eight-coordinates-per-thread" },
        { label: "The 4x8 default: trainer kernels and paired training", href: "https://github.com/fxeqxmulfx/transformer/blob/main/experiments/rotate90_analytic/README.md#what-changes-with-the-4x8-default" },
        { label: "Lean proof that one word serves eight independent four-bit draws", href: "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/CapriFourBit/OctNibbles.lean" },
      ],
    },
    {
      title: "Can four-bit draws make a backward dot fluctuate less?",
      paragraphs: [
        "Take the Down projection’s 32-term activation gradient. Capri pads its 32 inputs with zeros for a 128-point Hadamard transform. Each transformed value then appears four times. Suppose one of those values should round to its upper neighbor a quarter of the time. With independent draws, sometimes none of its four copies round up and sometimes several do. Can we arrange for exactly one to round up while each copy still has a one-in-four chance?",
        "Start with one random rank from 0 to 15. Give the four copies that rank plus 0, 4, 8 and 12, wrapping around at 16. If the starting rank is 6, the copies get 6, 10, 14 and 2. Only 2 is in the bottom quarter. Every starting rank puts exactly one copy there, and each copy takes its turn. The opposite operand gets a separately keyed draw.",
        "The fitted encoder also changes how each coordinate rounds. It tests up to eight covering scales for each group of 16 values and chooses the one with the smallest expected sum of squared rounding errors. It compares the target probability with the midpoint of each rank interval. For a probability of 0.26, the default rounds up on five of the sixteen ranks. The midpoint rule rounds up on four, giving 0.25. These choices fit individual values. To see what happens to their dot product, we measured it.",
        "We took the first block’s Up and Down projections from eight all-weights training runs at epochs 2 and 50, using batches of 48 and 512 examples. For each of the 128 backward products, we held the operands and rotation fixed and ran both encoders with the same 256 pairs of rounding keys. Each trial produced one packed NVFP4 matrix product on the Blackwell GPU.",
      ],
      table: {
        caption: "Sum of the output entries’ rounding variances divided by the sum of squared entries in the reference product, computed in 64-bit arithmetic. Each row averages 32 products with equal weight.",
        headings: ["Backward product", "Terms per dot", "4x8 variance", "4x8-fit variance", "Reduction"],
        rows: [
          ["Down activation gradient", "32", "0.011104", "0.002713", "75.6%"],
          ["Up activation gradient", "64", "0.014358", "0.006485", "54.8%"],
          ["Weight gradient, short batch", "48", "0.015151", "0.006837", "54.9%"],
          ["Weight gradient, full batch", "512", "0.020124", "0.016262", "19.2%"],
        ],
      },
      closingParagraphs: [
        "The 512-term dot fills four complete panels. It has no padded copies to coordinate, yet fitting the scales and centering the ranks still reduced its variance by 19.2%. A tighter spread could have left the dots clustered around a worse answer. We checked the squared distance from the reference as well. Both variance and mean squared error fell on every paired product.",
        "Use --recipe=capri-nvfp4-v1 --rounding-coins=4x8-fit to try it. In eight paired all-weights runs of 100 epochs each, the default took 6.30 ms per epoch and the fitted draw took 7.08 ms. Whether the more accurate gradients earn that time back on the way to a perfect division table is still open.",
      ],
      sources: [
        { label: "Paired variance, mean squared error, timings and reproduction commands", href: dispersionSnapshot + "/README.md#L3453" },
        { label: "Scale selection and four-bit rounding in the GPU encoder", href: dispersionSnapshot + "/src/engine/quartet_kernels.rs#L603" },
      ],
    },
    {
      title: "What if every coordinate could read more of the same word?",
      paragraphs: [
        "Imagine the two available values are 0 and 1.5. How often should a coin choose 1.5 to encode 0.5? One time in three. A uniform 32-bit word has 4,294,967,296 possible outcomes. Divide that number by three and there is one outcome left over. Even spending the whole word on this one coordinate cannot make its mean exactly 0.5. In this bracket the default four-bit draw gives 0.5625 on average.",
        "Now let each of the eight coordinates read 24 bits. Take the same word, rotate it four bits between coordinates and keep the top 24 each time. The windows overlap, yet every window sees all its possible values equally often. The mean in our example becomes 0.5000000596. On a 32-term dot the Hadamard panel produces four copies of each transformed coordinate. Space their ranks a quarter-turn apart. When the chance of rounding up is one quarter, exactly one copy rounds up on every draw.",
      ],
      table: {
        caption: "Fresh confirmation on eight model seeds. Each row averages 32 frozen backward products, with 256 paired draws per product on the Blackwell GPU.",
        headings: ["Terms per dot", "Stock variance", "Shared 24-bit windows with spaced copies", "MSE reduction"],
        rows: [
          ["32", "0.011336", "0.003148", "73.7%"],
          ["48", "0.015449", "0.008373", "47.9%"],
          ["64", "0.014360", "0.007890", "47.3%"],
          ["512", "0.021509", "0.021325", "3.5%"],
        ],
      },
      closingParagraphs: [
        "All 128 held-out products had lower variance and mean squared error. The 512-term dot has four full panels and no copies to coordinate. Its variance fell only 0.85%. The larger drop in MSE reflects the finer probability grid as well.",
        "On 32 captured operands and one odd-sized fixture, having each thread pack two values cut encoder time by 16–24%. At 65,536 chunks that same layout took 65% longer. Giving eight values to each thread brought the large-buffer runs within about 1.2% of stock. These timings cover the encoder alone. The candidate remains available in the experiment harness.",
      ],
      sources: [
        { label: "GPU measurements, finite-word counterexamples and reproduction commands", href: wordSnapshot + "/README.md#how-far-can-one-word-take-eight-backward-rounding-decisions" },
        { label: "GPU encoder and CPU comparison of individual rounding decisions", href: wordSnapshot + "/src/engine/quartet/word_trials" },
      ],
    },
  ],
};
