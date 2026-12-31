import type { Article } from "./articles.ts";
import update from "./capri-rl-v2/update.txt?raw";
import decoderRun from "./capri-rl-v2/decoder.txt?raw";
import definitions from "../../../../src/Transformer/CapriRL/Selective/Defs.lean?url&no-inline";
import advantages from "../../../../src/Transformer/CapriRL/Selective/Basic.lean?url&no-inline";
import objective from "../../../../src/Transformer/CapriRL/Selective/Objective.lean?url&no-inline";
import curvature from "../../../../src/Transformer/CapriRL/Selective/Curvature.lean?url&no-inline";
import replay from "../../../capri_group_replay/src/replay.rs?url&no-inline";
import decoder from "../../../capri_group_replay/examples/transformer/README.md?url&no-inline";
import multipleAnswers from "../../../capri_group_replay/examples/transformer/branches/README.md?url&no-inline";
import branchMeasurements from "../../../capri_group_replay/examples/transformer/branches/diagnostics.rs?url&no-inline";
import branchGradients from "../../../capri_group_replay/examples/transformer/branches/conflict/geometry.rs?url&no-inline";
import interferenceStudy from "../../../capri_group_replay/examples/transformer/branches/conflict/README.md?url&no-inline";
import continuation from "../../../capri_group_replay/examples/transformer/branches/conflict/continuation.rs?url&no-inline";
import exploration from "../../../capri_group_replay/examples/transformer/length/README.md?url&no-inline";

export const selectiveCentering: Article = {
  id: "capri-rl-v2",
  title: "Capri-RL v2. Which branches need score centering? (WIP)",
  lead: "A model tried 11, 10, 00 and 00. Only 11 worked. Suppose the first bit is already 0. Why can replaying these answers push the second bit harder and harder toward 1?",
  topic: "methods",
  createdAt: "2026-12-29T18:05:00Z",
  updatedAt: "2026-12-31T06:33:21Z",
  minutes: 21,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-RL v2 adds up the leave-one-out advantages at each prefix. It freezes the distribution in the score gradient only where that sum is negative. This preserves the first gradient and removes positive curvature in the logits during replay.",
        "On Fork in rounds 17–64, about 70% of branch pairs with opposite weights still pulled against each other. Compared with REINFORCE, v2 cut the average interference per pair by 69%. Full centering cut it further. Yet after 256 rounds, v2 gave the highest mean success probability on all four multiple-answer tasks.",
        "The whole update and the decoder experiment are written out in pseudocode at the end.",
      ],
      relatedArticle: "capri-rl",
    },
    {
      title: "Four answers, two branches",
      paragraphs: [
        "Suppose the only winning answer is 11. Start with a fair coin at each fork. Keep the four draws above, counting both copies of 00. How much better did each answer do than its three neighbours?",
        "The winner got 1 and its neighbours averaged 0. Each loser got 0 and its neighbours averaged 1/3. Double the differences to keep the scale of Capri-RL. In draw order the advantages are 2, −2/3, −2/3, −2/3. Their sum is zero.",
        "Now cover the second bit. The answers starting with 1 carry 2 − 2/3 = 4/3 between them. The two starting with 0 carry −4/3. Divide both sums by four because we average over the original draws. We will call this signed weight M. On the two branches M is +1/3 and −1/3.",
        "Uncover the second bit. At each prefix, separate the weight going to the next 0 from the weight going to the next 1. Call the two columns b(0) and b(1). For instance, after 1, only 10 contributes to b(0), giving (−2/3)/4 = −1/6.",
      ],
      table: {
        caption: "Read across a row to add up the next-token weights.",
        headings: ["Prefix", "Draws", "b(0)", "b(1)", "M"],
        rows: [
          ["Root", "11, 10, 00, 00", "−1/3", "+1/3", "0"],
          ["1", "11, 10", "−1/6", "+1/2", "+1/3"],
          ["0", "00, 00", "−1/3", "0", "−1/3"],
        ],
      },
      closingParagraphs: [
        "For K ≥ 2 independent answers to one prompt, let Rᵢ be reward i and R̄ the group mean. The other answers earned K R̄ − Rᵢ in total. So Aᵢ = 2(Rᵢ − (K R̄ − Rᵢ)/(K − 1)) = 2K(Rᵢ − R̄)/(K − 1). This is the REINFORCE leave-one-out (RLOO) advantage scaled by two. With rewards in [0, 1], both the reward and the other answers’ mean lie in that interval, hence |Aᵢ| ≤ 2.",
        "Use Aᵢ on every generated token, summing over positions. For a prefix h, including the prompt, let I be the indices that reach h and have a next token. Add Aᵢ/K to b(a) whenever that token is a. Summing the columns counts each visit once, so M = Σₐ b(a) = Σ(i∈I) Aᵢ/K = 2(Σ(i∈I) Rᵢ − |I| R̄)/(K − 1). A visited branch has negative weight exactly when its average reward falls below the group mean.",
        "At a prefix shared by all K draws, the sum of rewards is K R̄, so M vanishes. Look at the first row again. Can a zero total still favour one bit?",
      ],
      sources: [
        { label: "Lean · definitions of the three objectives", href: definitions },
        { label: "Lean · RLOO, shared_prefix_push and four_answers", href: advantages },
      ],
    },
    {
      title: "Move one logit",
      paragraphs: [
        "Hold the logit of 0 at zero. Move the logit z of 1 from 0 to ln 4. The odds of 1 change from 1 to 4, so its probability p = exp(z)/(1 + exp(z)) rises from 1/2 to 4/5. The probability q that generated the data stays at 1/2. We freeze the draws and rewards too.",
        "The ordinary score of a token is its current log probability. We maximize the weighted sum J = b(1) ln p + b(0) ln(1 − p). Both logs contain −ln(1 + exp(z)), and only the first has an extra z. Thus J = b(1) z − M ln(1 + exp(z)). Its slope is b(1) − M p, since the derivative of the logarithm here is exp(z)/(1 + exp(z)).",
        "At the root that leaves +1/3, even after many updates. After 0 we get 0 − (−1/3)p = p/3. The slope grows from 1/6 to 4/15 as 1 becomes more likely. Both sampled zeros lost. Lowering their log probability rewards a switch to 01 even though 01 also loses. This is a push on the second bit conditional on the first being 0.",
        "How could we keep that slope at 1/6? Subtract the old policy’s average current score, q ln p + (1 − q) ln(1 − p), from each token score. This average equals q z − ln(1 + exp(z)). The two log terms cancel in the weighted sum, leaving (b(1) − M q) z. This is full score centering.",
        "Try the same move after 1. The ordinary slope falls from 1/2 − (1/3)(1/2) = 1/3 to 1/2 − (1/3)(4/5) = 7/30. Full centering would keep pushing at 1/3. We would like to keep that natural slowdown. So v2 centers the entire row exactly when M < 0, even if individual advantages in the row have different signs.",
        "Set z to zero, then to ln 4. Switch branches without moving the slider. The green curve shows the change in the chosen objective since sampling. Its slope is the update direction and magnitude before multiplying by the step size.",
      ],
      selectiveReplay: true,
      closingParagraphs: [
        "For a finite vocabulary use unit-temperature softmax, pₐ = exp(zₐ)/Σⱼ exp(zⱼ). Write L = ln Σⱼ exp(zⱼ). Every log probability is zₐ − L, so J = Σₐ b(a) zₐ − M L. Differentiating L in coordinate a gives pₐ. Centering subtracts M(Σₐ qₐ zₐ − L), with q fixed at sampling.",
        "The whole rule fits in one gradient, b − M r. Take r = q if M < 0 and r = p otherwise. At sampling p = q, so all three rules take the same first gradient on the same group. They can part ways on the second pass.",
      ],
      sources: [
        { label: "Rust · accumulating the weights and choosing the reference", href: replay },
      ],
    },
    {
      title: "Where the KL penalty comes from",
      paragraphs: [
        "After 0 the green line touches the ordinary curve at z = 0. What is the gap at ln 4? We can measure it without taking a derivative.",
        "Let Δ mean the change from the sampling logits to the current ones. Call the fully centered objective C. Centering subtracts M Σₐ qₐ ln pₐ from J. At sampling it subtracted M Σₐ qₐ ln qₐ. Taking the difference gives ΔC = ΔJ + M Σₐ qₐ ln(qₐ/pₐ). The sum is the KL divergence D(q ‖ p), averaged under the policy that drew the answers.",
        "Here D = (ln(5/8) + ln(5/2))/2 = ln(5/4). Multiply by 1/3 to get the gap, about 0.0744. On the positive branch the same correction would raise the objective. That is the branch where v2 leaves J alone.",
        "Write Jᵥ₂ for the sum of the selected objectives over prefixes h. Each negative M contributes −|M|D and every other prefix contributes zero correction. Adding the rows gives the exact identity",
      ],
      equation: "ΔJᵥ₂ = Σₕ ΔJₕ − Σₕ max(−Mₕ, 0) D(qₕ ‖ pₕ)",
      closingParagraphs: [
        "This penalty is already in the centered score. Adding it again doubles the correction. It compares conditional next-token distributions at sampled prefixes. Its coefficient comes from the group and stays fixed on every replay pass.",
      ],
    },
    {
      title: "How much curvature remains?",
      paragraphs: [
        "At the fair coin, how fast is the slope changing? Differentiating p gives exp(z)/(1 + exp(z))² = p(1 − p). So the ordinary second derivative is −M p(1 − p). At p = 1/2 this is +1/12 after 0 and −1/12 after 1. Full centering turns both into zero. Selective centering keeps −1/12.",
        "Could some mixture of logits still bend upward? Pick a direction v and move every logit zₐ by t vₐ. Differentiating the softmax quotient at t = 0 gives pₐ vₐ − pₐ Σⱼ pⱼ vⱼ = pₐ(vₐ − μ), where μ is the average direction under p. The frozen distribution has derivative zero.",
        "Differentiate the gradient b − M r and take its dot product with v. The second derivative is −max(M, 0) Σₐ pₐ vₐ(vₐ − μ). Replacing the first vₐ in the sum by vₐ − μ changes nothing because Σₐ pₐ(vₐ − μ) = μ − μ = 0. What remains is a sum of squares with a nonpositive coefficient.",
      ],
      equation: "vᵀ H v = −max(M, 0) Σₐ pₐ (vₐ − μ)² ≤ 0",
      closingParagraphs: [
        "Here H is the matrix of second derivatives at one prefix. To read off column j, move only logit j by setting vⱼ = 1 and all other components to zero. Then μ = pⱼ. Entry (a, j) is pₐ(vₐ − pⱼ) multiplied by −M for the ordinary score, by zero for full centering and by −max(M, 0) for v2. Lean checks each entry directly.",
        "For v2 the slope along any straight line can only stay fixed or decrease. This gives concavity, and adding objectives over independent logit vectors preserves the inequality. Lean also proves concavity directly. For M ≥ 0 the gap below any tangent is M times a nonnegative KL divergence. For M < 0 the selected objective is linear.",
        "There is still room to go wrong. The root objective z/3 grows without bound. And moving a network weight can trace a curved path through logits. If a scalar weight w produced z = w², even that straight root objective would become w²/3 with second derivative +2/3. Any claim about stable training needs a separate test.",
      ],
      sources: [
        { label: "Lean · replay_change, ordinary_gap and selective_concave", href: objective },
        { label: "Lean · first_push, hessian_entry and hessian_variance", href: curvature },
      ],
    },
    {
      title: "Does it help a decoder?",
      paragraphs: [
        "Give one transformer four prompts. Pay one for exactly matching 1010, 0101, 1100 or 0011 respectively. The single-block decoder has 600 trainable parameters, including its positional embeddings. We used the same RLOO rule throughout, with no critic, return estimate or division by a sample standard deviation. Only the choice of score varied.",
        "Each of 64 rounds drew eight answers per prompt. We took eight gradient steps of size 1/8 on those groups, averaging over all four prompts. We paired starting weights and random number streams across methods on 2,048 fresh seeds, 11000–13047. Once policies diverge, the same random numbers can give different answers.",
        "For each prompt we multiplied the four conditional probabilities along its correct path. The middle column averages these exact probabilities over training prompts and runs. The last counts runs in which even the weakest prompt reached 1/2.",
      ],
      table: {
        caption: "Final probability of the correct answer with RLOO",
        headings: ["Center when", "Mean", "All four ≥ 1/2"],
        rows: [
          ["Never", "45.11%", "22 / 2048"],
          ["Always", "46.43%", "28 / 2048"],
          ["M < 0 · Capri-RL v2", "51.32%", "43 / 2048"],
          ["M > 0", "38.88%", "5 / 2048"],
        ],
      },
      closingParagraphs: [
        "Subtract full centering from v2 within each seed. The mean gain was 4.89 percentage points, with a paired standard error of 0.53 points (sample standard deviation of the differences divided by √2048). The opposite sign gave the lowest mean. This comparison isolates the score choice under RLOO. It says little about unseen prompts or a version trained with a critic.",
      ],
      sources: [
        { label: "Decoder, runs and replication commands · v2 is called Negative in the tables", href: decoder },
      ],
    },
    {
      title: "Can a winning branch have negative weight?",
      paragraphs: [
        "Take the first target, 1010, and also accept 0010. Suppose we draw one 0010, three copies of 1010 and four copies of 0000. Cover the answers beginning with 1. You can still see a winner. What sign would you give this branch?",
        "One of the five answers left on the page won. Across the whole group, four of eight won. The zero branch fell below the group average. Substituting those counts into our formula gives M = 2(1 − 5 × 4/8)/7 = −3/7.",
        "With just one correct answer this was impossible. If a prefix can lead to it, all m winning draws pass through that prefix. With n visits out of eight, M = 2(m − nm/8)/7 = m(8 − n)/28 ≥ 0. So our earlier experiment only ever turned centering on at dead ends.",
        "We gave a control called DeadOnly the full list of winning answers. It centers a negative prefix only if no winning continuation exists. At the same weights and on the same draws, the only place it can disagree with v2 is a negative prefix that can still win.",
        "We kept the decoder, four prompts, RLOO and step schedule fixed. In Suffix we accept either first bit. In Fork the second answer flips the first three bits of the original. Uneven has four winners, one on one side of the first fork and three on the other. In Copy, the last bit must copy or invert an earlier bit specified by the prompt. Every three-bit beginning has exactly one winning ending.",
        "For each prompt we summed the probabilities of all its winning answers. Each row averages over the four training prompts and 4,096 paired seeds (40000–44095). The last column gives the mean within-seed difference and one paired standard error in percentage points.",
      ],
      table: {
        caption: "Final success probability when several answers can win",
        headings: ["Task", "Winners", "DeadOnly", "Capri-RL v2", "Gain (points)"],
        rows: [
          ["Suffix", "2", "55.30%", "55.46%", "+0.16 ± 0.46"],
          ["Fork", "2", "57.63%", "60.24%", "+2.61 ± 0.47"],
          ["Uneven", "4", "88.80%", "91.10%", "+2.30 ± 0.29"],
          ["Copy", "8", "86.95%", "91.60%", "+4.65 ± 0.33"],
        ],
      },
      closingParagraphs: [
        "Start with the last row. Copy has no dead ends, so DeadOnly is exactly ordinary REINFORCE with RLOO. Here the entire gain comes from changing how we replay branches that can still win. In Suffix the estimated gain is smaller than one standard error.",
        "Would it help to use the ordinary score once we have seen a winner on a branch? A second control centered only negative prefixes with no sampled winner. It reached 90.99% on Copy, 0.61 ± 0.29 points below v2. On the other three tasks the gap from v2 was within one standard error of zero.",
        "There is a catch if you want several different solutions. On Fork, v2 assigned 60.24% probability to the two winning answers together. The less likely one got only 0.112% on average.",
      ],
      sources: [
        { label: "Multiple answers · reward rules, all five methods and replication commands", href: multipleAnswers },
      ],
    },
    {
      title: "What did eight passes do to the next attempt?",
      paragraphs: [
        "Pick a negative prefix where a win was possible but none of the eight draws won through it. If we start the decoder at that prefix after replay, which update gives it a better chance of finishing correctly?",
        "To try both updates, we saved the weights and four groups before each round of v2. One copy took the usual eight steps. In the other we switched to the ordinary score at every prefix of the chosen kind across the four prompts. Everything else stayed the same. Only the first copy continued training.",
        "We ran that comparison separately for two kinds of negative prefixes that could still win. In the first, the group missed every winning continuation there. In the second, the group found at least one. For each prefix h we computed V(h), the chance of winning given h, by averaging the two child values under the updated policy, starting with 0 or 1 at each leaf.",
      ],
      table: {
        caption: "Change in V(h) from choosing centering over the ordinary score after eight passes, in percentage points",
        headings: ["Task", "No winner sampled here", "Winner sampled here"],
        rows: [
          ["Suffix", "−0.031 ± 0.012", "+0.284 ± 0.027"],
          ["Fork", "−0.108 ± 0.012", "+0.132 ± 0.030"],
          ["Uneven", "−0.141 ± 0.010", "+0.040 ± 0.015"],
          ["Copy", "−0.558 ± 0.014", "−0.064 ± 0.007"],
        ],
      },
      closingParagraphs: [
        "Each distinct matching prefix counts once per prompt and round. The errors account for repeated observations within a seed. For example, the bottom left cell includes 1,334,859 observations. Mean V(h) rose from 36.684% to 37.715% with v2. The other copy reached 38.273%. Both improved, and the difference between them was −0.558 points.",
        "Now let the decoder generate the beginning too. To win through h it has to reach h and then win, with probability P(h) × V(h). On Fork, where no winner had been sampled on the branch, centering lowered mean V(h) from 20.022% to 19.913% relative to the other copy. Yet the mean of P(h) × V(h) went up from 4.356% to 4.374%. The two copies also changed how often they took each path.",
        "A single answer passes through several prefixes, so adding those joint probabilities would count some wins more than once. But even two prefixes that can never occur in the same answer have something in common. The same 600 weights decide what happens at both.",
      ],
      sources: [
        { label: "Rust · conditional and joint probabilities, with standard errors grouped by seed", href: branchMeasurements },
      ],
    },
    {
      title: "Can a step for one branch hurt another?",
      paragraphs: [
        "Go back to 11, 10, 00, 00. Suppose the probability that the second bit is 1 has risen to 4/5 after either first bit. Our ordinary slopes were 4/15 after 0 and 7/30 after 1. Both branches want a higher logit. Can their gradients still point in opposite directions?",
        "Imagine we can adjust only one shared weight. Increasing it by t adds t to the logit after 0 and subtracts t from the logit after 1. The slopes with respect to that weight are +4/15 and −7/30. Their product is −14/225. With v2 the first slope stays at 1/6, so the product becomes −7/180. The conflict shrinks even though the two directions remain exactly opposite.",
        "Now give the decoder all its weights θ back. Write Jₕ for the contribution of prefix h under the chosen rule and gₕ for its gradient in those weights. The chain rule multiplies the slope we saw on the slider by the vector of derivatives of the logit zₕ.",
      ],
      equation: "gₕ = ∇θ Jₕ = (bₕ(1) − Mₕ rₕ) ∇θ zₕ",
      closingParagraphs: [
        "Take a small step η gₕ to improve the score at h. At a second prefix k, the first-order change in score is the sum over weights of each derivative times its step. That is η times the dot product s = ⟨gₕ, gₖ⟩. A negative s means the step hurts k locally. This measures a change in replay score. The chance of winning may move differently.",
        "Each binary decision has one logit. Hold the weights fixed and the vectors ∇θ zₕ and ∇θ zₖ stay fixed too. The dot product s is their dot product times the two slopes. Changing rₕ can shrink, stretch, reverse or zero the gradient. For nonzero gradients, dividing s by both lengths cancels the magnitudes of the slopes. Only their signs can change the cosine. With several independent logits per token this shortcut can fail.",
      ],
    },
    {
      title: "How often, and how hard?",
      paragraphs: [
        "Suppose two pairs give dot products −2 and +2. The mean is zero. To measure how much the first pair interfered, keep 2 for that pair and 0 for the other. This gives a mean negative part of (2 + 0)/2 = 1. In general we average max(0, −s) over all pairs.",
        "We ran the four multiple-answer tasks for 256 rounds on 2,048 new paired seeds (50000–52047). In each round we paused v2 after seven of its eight updates. At that instant we computed all three rules’ gradients on the same weights, draws and frozen sampling probabilities. On the first pass all three would have agreed.",
        "For each prompt we paired every positive M with every negative M once. We took dot products over all 600 weights, keeping the factor 1/8 for the draws in each gradient. We measured before averaging the four prompts or applying the learning rate. For sign frequencies we used pairs with both gradients nonzero under all three rules.",
      ],
      table: {
        caption: "Fork, rounds 17–64. Only the score rule changes across rows.",
        headings: ["Score", "Mean s", "Mean negative part", "Share with s < 0"],
        rows: [
          ["REINFORCE", "−0.02638", "0.03738", "69.81%"],
          ["Full centering", "−0.00224", "0.00900", "70.00%"],
          ["Capri-RL v2", "−0.00416", "0.01154", "70.00%"],
        ],
      },
      closingParagraphs: [
        "Read the last two columns together. Moving from REINFORCE to v2 cut the mean negative part by 1 − 0.01154/0.03738 ≈ 69%. Only 1.08% of comparable pairs changed sign. Even if we exclude every pair where one prefix extends the other, the mean negative part falls from 0.03837 to 0.01080.",
        "Did v2 scale every gradient down by the same factor? If it had, both the negative part and the product of the two gradient lengths would scale by that factor squared. Their ratio would stay fixed. Dividing the mean negative part by the mean product of lengths gives 0.03738/0.09170 ≈ 41% for REINFORCE and 0.01154/0.04044 ≈ 29% for v2.",
        "Full centering gave the smallest mean negative part, followed by v2, then REINFORCE. We saw that order in all 48 comparisons across four tasks, four windows (1–16, 17–64, 65–128, 129–256) and three choices of which method trained the decoder we paused. These comparisons share seeds. Several late estimates are noisy.",
        "If reducing this quantity were enough to pick the best rule, which one would you keep for 256 rounds?",
      ],
      sources: [
        { label: "Rust · prefix gradients, dot products and disjoint pairs", href: branchGradients },
      ],
    },
    {
      title: "Which rule wins after 256 rounds?",
      paragraphs: [
        "This time let each rule take its own steps and draw its own answers. As before, we add the probabilities of all winning answers for each training prompt, then average over the four prompts and the paired seeds. The last column compares v2 with the rule that had the least interference.",
      ],
      table: {
        caption: "Success after 256 rounds. Differences use unrounded probabilities and show one paired standard error.",
        headings: ["Task", "REINFORCE", "Full", "Capri-RL v2", "v2 − full (points)"],
        rows: [
          ["Suffix", "49.91%", "50.30%", "55.66%", "+5.36 ± 0.66"],
          ["Fork", "53.30%", "55.06%", "61.79%", "+6.73 ± 0.67"],
          ["Uneven", "89.20%", "89.80%", "92.18%", "+2.38 ± 0.42"],
          ["Copy", "91.36%", "92.51%", "94.41%", "+1.90 ± 0.42"],
        ],
      },
      closingParagraphs: [
        "On Fork, v2 finished 6.73 points ahead of full centering. Could we at least predict which seeds would benefit most from v2 by looking at the first 16 rounds?",
        "For each seed we summed the negative parts over opposite-sign pairs in those 16 rounds of v2 and divided by 16. We repeated that calculation with the comparison rule on the same weights and draws, then subtracted the v2 value. We compared this early reduction with the final success gain of v2 over that rule.",
        "On Fork against REINFORCE the Pearson correlation was 0.003 ± 0.021, with the standard error estimated by leaving out one seed at a time. Across four tasks and two alternatives all eight estimates lay between −0.05 and +0.05. That leaves little evidence for a linear prediction from this early measurement.",
        "Late averages can also hide a very uneven split. In rounds 129–256 on Fork, the mean negative part on the same v2 weights and draws was 0.00600 for v2 and 0.04553 for REINFORCE. But only 887 of the 2,047 seeds with any such pairs had a lower mean under v2. The median difference was nearly zero. The 21 seeds with the largest totals accounted for 57.66% of the total negative part under v2.",
      ],
      sources: [
        { label: "Experiment · all four windows, paired errors, correlations and commands to reproduce both runs", href: interferenceStudy },
      ],
    },
    {
      title: "Can we switch v2 off after round 64?",
      paragraphs: [
        "On Fork, v2 was already at 60.15% after 64 rounds in the new runs. It reached 61.79% by round 256. With so little left to gain, would it matter which rule we used for the remaining 192 rounds?",
        "We copied the weights and random number stream at round 64. Each copy then drew fresh answers under its own policy. Start the graph with v2 and follow the three copies. Then start with REINFORCE to see what happens if we switch v2 on late.",
      ],
      replayContinuation: true,
      closingParagraphs: [
        "Starting with v2, a switch to REINFORCE took final success down to 55.79%. Keeping v2 was worth 5.99 ± 0.54 percentage points. Starting with REINFORCE, switching to v2 raised the final probability from 53.30% to 57.95%, a gain of 4.65 ± 0.45 points. Both differences use unrounded values.",
        "The late choice mattered in both directions. Even switching from v2 to full centering cost 3.31 ± 0.44 points. Switching changes the whole update and can change which answers the model sees next. These results leave open how much of the gain on these training prompts comes from reducing interference and how much comes from retaining the ordinary slowdown on positive branches.",
        "There is one limit that all three rules share. On Fork, the v2 run went from 62.37 opposite-sign pairs per round in rounds 1–16 to 0.51 in rounds 129–256. Think about what happens to the gradient when every answer in a group gets the same reward.",
      ],
      sources: [
        { label: "Rust · copying the decoder and continuing with each score rule", href: continuation },
      ],
    },
    {
      title: "What if all eight miss?",
      paragraphs: [
        "Imagine eight copies of 00. Each reward equals its neighbours’ mean. Now every Aᵢ is zero, so every column b(a) is zero on every branch. This also happens if all answers win. No amount of replay of this group can supply a reward gradient.",
        "We tried a separate exploration rule. After eight failures, on each pass pick one failed answer uniformly and add 0.3(1/2 − p) to the logit gradient on its path. This nudges each conditional bit toward a fair coin. It is an extra update outside v2. The KL term derived above has coefficient zero here.",
        "Keep the output at eight bits and repeat each four-bit target twice. Change only how many leading bits must match. Back on the original 64-round schedule, 1,024 seeds (35000–36023) gave these exact success probabilities averaged over prompts and runs.",
      ],
      table: {
        caption: "Eight bits generated in every condition",
        headings: ["Bits checked", "Capri-RL v2", "With exploration"],
        rows: [
          ["4", "45.77%", "64.44%"],
          ["6", "34.09%", "2.58%"],
          ["8", "6.76%", "0.41%"],
        ],
      },
      closingParagraphs: [
        "With six bits checked, getting five right pays exactly as much as getting all six wrong. The fair-coin update can undo a good beginning. Can we tell which fork needs another try when all we see is eight zeros?",
      ],
      sources: [
        { label: "Fixed-length control and the failed-path update", href: exploration },
      ],
    },
    {
      title: "Appendix. The whole update in pseudocode",
      paragraphs: [
        "This is Capri-RL v2 for any policy with a finite vocabulary. The letters are the ones used above. The distribution q is the one that drew the answers, b collects the weight of each next token, and M is the sum of a row of b. The whole method is the choice of reference in step 4.",
      ],
      pseudocode: update,
      closingParagraphs: [
        "Try it on 11, 10, 00, 00. The average is 1/4, so with K = 4 the winner gets 2 × 4 × (3/4)/3 = 2 and each loser gets 2 × 4 × (−1/4)/3 = −2/3. Step 3 then fills in the table from the start of this note. After 0 the row is b = (−1/3, 0) with M = −1/3, so v2 centers it. After 1 the row is (−1/6, +1/2) with M = +1/3, so the ordinary score stays.",
        "If every answer in a group earns the same reward, every advantage is zero and the group adds nothing to the direction. On the first pass p equals q, so the choice in step 4 changes nothing until the weights have moved once.",
      ],
      sources: [
        { label: "Rust · accumulating the weights and choosing the reference", href: replay },
        { label: "Lean · definitions of the three objectives", href: definitions },
      ],
    },
    {
      title: "Appendix. The decoder experiment in pseudocode",
      paragraphs: [
        "Here every token is one bit, so a single logit per prefix is enough. Hold the logit of 0 at zero and policy returns the logit of 1. The update from the previous appendix then needs only its entry for token 1. The step is plain gradient ascent, with no momentum and no weight decay. The whole experiment runs on the CPU in FP64. It uses no FP32, BF16 or FP16.",
      ],
      pseudocode: decoderRun,
      closingParagraphs: [
        "Count the weights. Six token vectors and four position vectors of width 8 give 80. Four 8 × 8 matrices give 256, the two feed-forward matrices give 2 × 128 = 256, and the readout gives 8. That makes 600. Because the readout starts at zero, every bit starts as a fair coin and every four-bit answer has probability 1/16.",
        "For REINFORCE set reference to p at every prefix. For full centering set it to q at every prefix. Everything else in the loop stays the same.",
      ],
      sources: [
        { label: "Decoder, runs and replication commands · v2 is called Negative in the tables", href: decoder },
        { label: "Multiple answers · reward rules, all five methods and replication commands", href: multipleAnswers },
      ],
    },
  ],
};
