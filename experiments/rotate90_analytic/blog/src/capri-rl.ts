import type { Article } from "./articles.ts";
import leanDefs from "../../../../src/Transformer/CapriRL/Defs.lean?url&no-inline";
import leanScore from "../../../../src/Transformer/CapriRL/Score.lean?url&no-inline";
import leanFading from "../../../../src/Transformer/CapriRL/Fading.lean?url&no-inline";
import leanExpected from "../../../../src/Transformer/CapriRL/Expected.lean?url&no-inline";
import leanMismatch from "../../../../src/Transformer/CapriRL/Mismatch.lean?url&no-inline";
import leanReturn from "../../../../src/Transformer/CapriRL/Return.lean?url&no-inline";

const scoreCentering = {
  label: "Marek and Ryabinin, Score Centering Stabilizes Off-policy Reinforcement Learning",
  href: "https://arxiv.org/abs/2609.20807",
};
const stableReinforce = {
  label: "Marek: Tinker’s StableReinforce is REINFORCE + score centering, and how he found it",
  href: "https://x.com/mrtnm/status/2114145574987702525",
};
const reinforce = {
  label: "Williams, Simple statistical gradient-following algorithms for connectionist reinforcement learning",
  href: "https://doi.org/10.1007/BF00992696",
};
const zeroMismatch = {
  label: "Thinking Machines, Zero Train-Inference Mismatch on Tinker",
  href: "https://thinkingmachines.ai/news/zero-train-inference-mismatch/",
};
const batchInvariance = {
  label: "He and Thinking Machines, Defeating Nondeterminism in LLM Inference",
  href: "https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/",
};

export const capriRL: Article = {
  id: "capri-rl",
  title: "Capri-RL: a push on the logits that does not fade (WIP)",
  lead: "REINFORCE pushes the logit of a good action less and less as its probability grows. Center the score on the distribution that drew the action and the push stays where it was. The mathematics of Capri-RL, our attempt to reconstruct StableReinforce, step by step, with the proofs in Lean.",
  topic: "methods",
  createdAt: "2026-12-21T16:48:10Z",
  updatedAt: "2026-12-21T16:48:10Z",
  minutes: 16,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "A policy is a softmax over logits, p = softmax(z). After an action a is drawn and scored with an advantage A, REINFORCE moves the logits along A·(e_a − p): it raises a by A·(1 − p(a)) and lowers every other action b by A·p(b). That push fades as it works. Raise z(a) by t and 1 − p(a) falls like e^(−t); Lean proves the bound.",
        "Capri-RL is our attempt to reconstruct StableReinforce, which Martin Marek reverse-engineered as REINFORCE plus score centering. It keeps a fixed copy q of the distribution that drew the action and trains the centered score log p(a) − Σ_b q(b)·log p(b). The log-partition cancels, so the term equals z(a) − Σ_b q(b)·z(b). It is linear in the logits, and its gradient is e_a − q at every z. At the logits that drew, q = p and the gradient is exactly REINFORCE’s. Afterwards the push stays where it was. Drawn from q, the push averages to zero, so a baseline costs nothing.",
        "All of this needs KL0: the q in the loss must be the sampler’s own distribution s, KL(s‖q) = 0. Lean proves that this means exactly s = q, that only then is the baseline free, and that any mismatch leaves a drift (g − V)·(s − q) even when every action returns the same g. The advantage is 2·(G − V), where G is a λ-return: an average of the later value estimates and the outcome, so A stays in [−2, 2]. There are 44 theorems, no sorry, and only Lean’s three standard axioms.",
      ],
      sources: [scoreCentering, stableReinforce, { label: "Lean: the definitions", href: leanDefs }],
    },
    {
      title: "A push on the logits",
      paragraphs: [
        "Take three actions with logits z = (1, 0, −1). The policy is the softmax p(b) = e^(z(b))/Z, with the partition function Z = e¹ + e⁰ + e⁻¹ = 2.7183 + 1 + 0.3679 = 4.0862. So p = (0.6652, 0.2447, 0.0900).",
        "Draw an action; say the first one, a = 1. When the episode is over it gets an advantage A, positive if things went better than expected and negative if worse. REINFORCE minimizes −A·log p(a). To see what that does to the logits, write log p(a) = z(a) − log Z. The derivative of log Z along z(c) is e^(z(c))/Z = p(c). So the derivative of log p(a) along z(c) is [a = c] − p(c), where [a = c] is 1 if a = c and 0 otherwise. A gradient step therefore moves the logits along A·(e_a − p), where e_a is the vector with 1 at a and 0 elsewhere.",
        "With a = 1: e_a − p = (1 − 0.6652, −0.2447, −0.0900) = (0.3348, −0.2447, −0.0900). Its entries sum to zero. The push raises the drawn action and lowers each other action in proportion to its probability.",
        "Before reading on: the action was good, A > 0, and the trainer keeps stepping on it. What happens to the push of 0.3348 as z(1) grows?",
      ],
      sources: [reinforce, { label: "Lean: hasDerivAt_logSoftmax, the gradient [a = c] − p(c)", href: leanScore }],
    },
    {
      title: "The log-partition cancels",
      paragraphs: [
        "Score centering subtracts from log p(a) its mean under a fixed distribution q: the centered score is log p(a) − Σ_b q(b)·log p(b). Here q is a constant with its gradient stopped, and its entries sum to 1.",
        "Write every log p(b) as z(b) − log Z. Then Σ_b q(b)·log p(b) = Σ_b q(b)·z(b) − (Σ_b q(b))·log Z = Σ_b q(b)·z(b) − log Z. Subtract it from log p(a) = z(a) − log Z, and log Z leaves with the subtraction: the centered score is z(a) − Σ_b q(b)·z(b).",
        "Check it on the example with q = p. The log-probabilities are (−0.4076, −1.4076, −2.4076), and their q-mean is 0.6652·(−0.4076) + 0.2447·(−1.4076) + 0.0900·(−2.4076) = −0.8324. The centered score of a = 1 is −0.4076 + 0.8324 = 0.4248. The short way: z(1) − Σ_b q(b)·z(b) = 1 − (0.6652 − 0.0900) = 1 − 0.5752 = 0.4248.",
        "z(a) − Σ_b q(b)·z(b) is linear in the logits. Its gradient is e_a − q, the same at every z. Where q = p, which is true at the logits that drew the action, this is e_a − p, REINFORCE’s gradient. So the two terms agree at the moment of drawing and part afterwards. REINFORCE’s gradient follows p as p moves. The centered one stays at q.",
        "One condition did all the work: Σ_b q(b) = 1, exactly. We come back to it in the KL0 section.",
      ],
      sources: [
        scoreCentering,
        { label: "Lean: centeredScore_eq, centeredScore_moveLogit, hasDerivAt_centeredScore, deriv_centeredScore_eq_deriv_logSoftmax", href: leanScore },
      ],
    },
    {
      title: "A push that does not fade",
      paragraphs: [
        "Raise z(a) by t and keep the other logits. Let R = Σ_{b≠a} e^(z(b)) be the partition function of the others; here R = e⁰ + e⁻¹ = 1.3679. Only the drawn action’s term of Z changes, so p(a) = e^(z(a)+t)/(e^(z(a)+t) + R), and REINFORCE’s push on z(a) is 1 − p(a) = R/(e^(z(a)+t) + R).",
        "Drop R from the denominator and the fraction can only grow: 1 − p(a) ≤ R/e^(z(a)+t) = (R/e^(z(a)))·e^(−t). Here R/e^(z(a)) = 1.3679/2.7183 = 0.5032, so the push is at most 0.5032·e^(−t). Each unit of t divides it by about e. Once p(a) is near 1 the bound is almost exact, because R is then small next to e^(z(a)+t).",
        "The centered push on z(a) is 1 − q(a) = 0.3348, for every t: q was fixed when the action was drawn.",
      ],
      table: {
        caption: "Logits (1, 0, −1), action 1 drawn, its logit raised by t; q = p at t = 0",
        headings: ["t", "p(a)", "REINFORCE’s push 1 − p(a)", "Bound 0.5032·e^(−t)", "Centered push 1 − q(a)"],
        rows: [
          ["0", "0.6652", "0.3348", "0.5032", "0.3348"],
          ["1", "0.8438", "0.1562", "0.1851", "0.3348"],
          ["2", "0.9362", "0.0638", "0.0681", "0.3348"],
          ["3", "0.9756", "0.0244", "0.0251", "0.3348"],
          ["5", "0.9966", "0.0034", "0.0034", "0.3348"],
          ["10", "0.99998", "2.3·10⁻⁵", "2.3·10⁻⁵", "0.3348"],
        ],
      },
      closingParagraphs: [
        "REINFORCE’s push fades because it is computed at the current p: the further the logit has already gone, the less it is pushed. The centered push is computed at q and says what the sample said when it was drawn, however far the logits have gone since.",
        "That is both the point of the method and its danger. Nothing in the term itself stops the logits. It is linear, so it never saturates. Only the step size and the number of passes over a sample decide how far the logits go; the last section measures that.",
        "One caveat: all of this is about the gradient with respect to the logits. A network maps its weights to logits, and the Jacobian of that map still changes as the weights move.",
      ],
      sources: [{ label: "Lean: one_sub_softmax_moveLogit_le and deriv_centeredScore_self", href: leanFading }],
    },
    {
      title: "Why the push climbs",
      paragraphs: [
        "Give every action b an expected return G(b). The expected return of the policy is J(z) = Σ_b p(b)·G(b). How does J change along z(c)? Each p(b) = e^(log p(b)) changes at the rate p(b) times the rate of log p(b), which is p(b)·([b = c] − p(c)). So the gradient of J is Σ_b p(b)·G(b)·(e_b − p). That is the mean of REINFORCE’s push G(a)·(e_a − p) when a is drawn from p.",
        "Take G = (1, 0, 0): only the first action pays. Then the gradient is p(1)·(e_1 − p) = 0.6652·(0.3348, −0.2447, −0.0900) = (0.2227, −0.1628, −0.0599). Check the first entry directly: the rate of p(1) along z(1) is p(1)·(1 − p(1)) = 0.6652·0.3348 = 0.2227.",
        "So on the logits that drew, REINFORCE’s expected push is the gradient of the expected return: it climbs. The centered term has the same expected push there, because q = p. After the logits have moved, the centered term still gives the gradient at q, not at p. It is a stale gradient, taken where the samples came from.",
      ],
      sources: [reinforce, { label: "Lean: hasDerivAt_softmax and hasDerivAt_expectedReturn", href: leanExpected }],
    },
    {
      title: "The baseline, and the distribution that drew the action",
      paragraphs: [
        "Subtract from the return a number V that is the same for every action. The push becomes (G(a) − V)·(e_a − q), and its mean under q changes by −V·Σ_a q(a)·(e_a − q). Coordinate by coordinate, Σ_a q(a)·([a = c] − q(c)) = q(c) − q(c)·Σ_a q(a) = q(c) − q(c) = 0.",
        "On the example, at c = 1: 0.6652·(1 − 0.6652) + 0.2447·(0 − 0.6652) + 0.0900·(0 − 0.6652) = 0.2227 − 0.1628 − 0.0599 = 0. The baseline changes no expected push. A good one, close to the mean return, makes each single push smaller and less noisy.",
        "Every step of that argument used one fact: the action was drawn from q, the very distribution the push is centered on. Draw it from another distribution s and the mean of e_a − q becomes Σ_a s(a)·(e_a − q) = s − q. The baseline then shifts the expected push by −V·(s − q).",
        "For a concrete s, let the sampler draw at temperature 2: s = softmax(z/2) = (0.5065, 0.3072, 0.1863), so s − q = (−0.1588, 0.0625, 0.0963). With V = 0.5 the baseline alone shifts the expected push by (0.0794, −0.0312, −0.0481). Compare it with the signal of the previous section, (0.2227, −0.1628, −0.0599): the same order of size, and it comes from the choice of V, not from any return.",
      ],
      sources: [
        { label: "Lean: sum_mul_centeredGradient, expected_push_baseline, sum_sampler_mul_centeredGradient, expected_push_sampler", href: leanExpected },
      ],
    },
    {
      title: "KL0: zero mismatch between the sampler and the trainer",
      paragraphs: [
        "In practice two programs compute the distribution. A sampler runs the network forward and draws the actions; a trainer runs it again to compute the loss and its gradient. Call the sampler’s distribution s and the distribution the trainer centers on q. Both come from the same weights and the same inputs, so mathematically they are equal. Numerically they need not be: another batch size, another kernel or another order of the terms of a sum rounds differently. KL0 is the requirement that they agree exactly: KL(s‖q) = 0.",
        "KL(s‖q) = Σ_a s(a)·log(s(a)/q(a)) measures, in nats, how far s is from q. Why is a divergence of zero the same as s = q? Take s and q positive, as every softmax is. For x > 0, log x ≤ x − 1, with equality only at x = 1. Put x = q(a)/s(a) and multiply by s(a): s(a)·log(q(a)/s(a)) ≤ q(a) − s(a), that is, s(a) − q(a) ≤ s(a)·log(s(a)/q(a)). Sum over a. The left side sums to 1 − 1 = 0, so KL(s‖q) ≥ 0: Gibbs’ inequality. If KL(s‖q) = 0, the gaps between the two sides are each at least 0 and sum to 0, so each is 0. Each inequality is then an equality, so q(a)/s(a) = 1 for every a.",
        "For the temperature-2 sampler above, KL(s‖q) = 0.0673 nats, and the ratios s(a)/q(a) are (0.761, 1.255, 2.070): the third action is drawn about twice as often as the trainer believes.",
        "Why insist on exactly zero? There are three reasons, and Lean proves each.",
        "First, the baseline is free only at KL0. With s = q the shift −V·(s − q) is zero for every V. Conversely, if some baseline V ≠ 0 shifts no expected push at any logit, then s = q. There is no third case. Either the trainer centers on the sampler’s distribution, or the choice of V changes the direction of learning.",
        "Second, drift. Suppose every action returns the same g. Then there is nothing to learn, and the push ought to be zero. Its mean is (g − V)·(s − q), which vanishes only if V happens to equal g or s = q. With the advantage 2·(g − V) = 0.2 and the temperature-2 sampler, every step moves the logits by the learning rate times 0.2·(s − q) = (−0.0318, 0.0125, 0.0193), without a single informative return. When the mismatch is systematic, this push points the same way at every step and adds up, while the noise of the returns averages out. This is the drift that Marek and Ryabinin analyze. Score centering cancels it because it centers on the sampler’s own distribution.",
        "Third, rounding. Store q rounded and Σ_b q(b) is no longer 1. With Σ_b q(b) = 1 − δ the log-partition no longer cancels: the score keeps −δ·log Z, and its gradient gains −δ·p, a part that follows p and fades again. Round the example’s q down to multiples of 1/65536 and δ = 1.5·10⁻⁵, so the extra term is tiny, but it is not zero. In our runs, q stored as a list rounded to 1/65536 differed from the trainer’s probabilities in 49,203 of 49,204 decisions and had lost 2.8·10⁻⁵ of the probability.",
        "How is KL0 met? By construction, not by tolerance. The sampler and the trainer run the same forward pass. Every reduction in it is done in an order that depends neither on the batch size nor on the row’s place in the batch (batch invariance). The sampler draws from its float32 logits exactly as they are, with an exponential computed in integers to 40 fraction bits. The trainer computes q from the same logits, with the same log-softmax kernel as p. So q and the trainer’s p at the weights that drew are equal bit for bit, and the distribution of the draw agrees with them up to the draw’s own rounding, at 2⁻⁴⁰ ≈ 9·10⁻¹³. Before training on a batch, the trainer recomputes 8,192 of its samples and stops at a single differing bit.",
        "Zero is the right target because it can be checked. A tolerance hides small bugs; any non-zero difference is a bug to find. Thinking Machines report a wrong attention window that a tolerance check had missed and a KL0 check caught.",
        "KL0 says nothing about the trainer’s p after its first update. By then p has left q. That gap is the staleness the centered term is built to tolerate, and the learning rate keeps it small.",
      ],
      sources: [
        zeroMismatch,
        batchInvariance,
        scoreCentering,
        { label: "Lean: klDivergence_eq_zero_iff, eq_of_forall_baseline_unbiased, expected_push_constant_return, hasDerivAt_centeredScore_of_mass", href: leanMismatch },
      ],
    },
    {
      title: "Where the advantage comes from",
      paragraphs: [
        "An episode ends with an outcome z in [0, 1], 1 for success and 0 for failure. At each decision t the trainer’s value V(t), also in [0, 1], estimates that outcome. The λ-return is defined backwards from the end: G(last) = z, and G(t) = (1 − λ)·V(t+1) + λ·G(t+1). With λ = 0.99 each decision trusts the next estimate with weight 0.01 and the return after it with 0.99. The later estimates V(t+1), V(t+2), … are the ones recorded when the actions were drawn.",
        "Unfold the recursion over the n decisions after t: G(t) = Σ_{k<n} (1 − λ)·λ^k·V(t+1+k) + λ^n·z. The weights sum to 1: (1 − λ)·(1 + λ + … + λ^(n−1)) = 1 − λ^n, and λ^n is left for the outcome. So G is a weighted average of the later estimates and the outcome, and it stays between the smallest and the largest of them; in particular in [0, 1]. At λ = 1 it is the outcome alone. At λ = 0 it is the next estimate.",
        "How much does the outcome count? Its weight is λ^n = 0.99^n: 0.904 ten decisions before the end, 0.605 at 50, 0.366 at 100 and 0.049 at 300. Far from the end, the return leans on the value.",
        "A worked example. Let V(t) = 0.5, V(t+1) = 0.6 and V(t+2) = 0.7, let t+2 be the last decision, and let the outcome be z = 1. Then G(t+2) = 1, G(t+1) = 0.01·0.7 + 0.99·1 = 0.997, and G(t) = 0.01·0.6 + 0.99·0.997 = 0.99303. With λ = 0.5 instead: G(t+1) = 0.5·0.7 + 0.5·1 = 0.85, and G(t) = 0.5·0.6 + 0.5·0.85 = 0.725.",
        "Subtract the current value and the return splits into the later changes of the value: G(t) − V(t) = Σ_{k<n} λ^k·(V(t+k+1) − V(t+k)) + λ^n·(z − V(t+n)). In the example: (0.6 − 0.5) + 0.99·(0.7 − 0.6) + 0.9801·(1 − 0.7) = 0.1 + 0.099 + 0.29403 = 0.49303 = 0.99303 − 0.5. So a decision is credited with what happened to the estimate after it, each later decision discounted by one more factor λ.",
        "The advantage is A = 2·(G − V). Why the 2? Map an outcome in [0, 1] to a reward in [−1, 1] by r = 2z − 1, and the value the same way. On that scale the advantage is (2G − 1) − (2V − 1) = 2·(G − V). So A lies in [−2, 2]; in the example A = 2·(0.99303 − 0.5) = 0.98606. The V inside A has its gradient stopped: the policy term does not train the value.",
        "The value learns from the target (z + G)/2, halfway between the outcome and the λ-return. It also lies in [0, 1], here (1 + 0.99303)/2 = 0.996515, and the value is fit to it by binary cross-entropy.",
      ],
      sources: [
        { label: "Sutton and Barto, Reinforcement Learning: An Introduction, chapter 12 (the λ-return)", href: "http://incompleteideas.net/book/the-book-2nd.html" },
        { label: "Lean: lambdaReturn_eq_sum, sum_lambda_weights, lambdaReturn_mem_Icc, lambdaReturn_sub_eq_sum, advantage_mem_Icc, valueTarget_mem_Icc", href: leanReturn },
      ],
    },
    {
      title: "The whole loss",
      paragraphs: [
        "Put together, the loss on one decision is L = −A·(log p(a) − Σ_b q(b)·log p(b)) + 0.25·BCE(V, (z + G)/2), with A = 2·(G − sg[V]), where sg stops the gradient, and q the sampler’s distribution, a constant. Our runs add one auxiliary regression head with weight 0.1, which is not part of the method and is left out here.",
        "The sampler draws a batch of decisions; the trainer makes one pass over it, starting from the weights that drew it; then the sampler draws again with the new weights. There is no importance ratio, no clipping and no KL penalty.",
        "So what holds p near q? Only the learning rate. The push does not fade, so nothing in the loss pulls p back toward q. The table shows one pass from the same weights at several learning rates. At 10⁻⁴ the policy ran four nats away from the distribution that drew; weighting the term by p(a)/q(a) cut that to 0.81. Our runs use 2·10⁻⁵.",
      ],
      table: {
        caption: "One pass from the weights that drew, KL(q‖p) after the pass, in nats",
        headings: ["Learning rate", "Term weighted by", "KL(q‖p)"],
        rows: [
          ["10⁻⁵", "1", "0.04"],
          ["3·10⁻⁵", "1", "0.31"],
          ["10⁻⁴", "1", "4.26"],
          ["10⁻⁴", "p(a)/q(a)", "0.81"],
        ],
      },
    },
    {
      title: "What is proved, and what is not",
      paragraphs: [
        "Lean proves, over the real numbers and for any finite set of actions, the 44 statements this note uses: the gradient of log p; the cancellation of the log-partition and the constant gradient e_a − q; REINFORCE’s fading bound and the centered push that stays; the expected push as the gradient of the expected return; the zero mean of e_a − q under q and the shift s − q under any other sampler; Gibbs’ inequality, KL0 as s = q, the baseline that is free exactly then, the drift and the rounding term; and the λ-return as an average, its range and its split into later changes, with A in [−2, 2] and the value target in [0, 1]. They depend only on Lean’s standard axioms propext, Classical.choice and Quot.sound.",
        "Lean does not prove that the method converges, that the baseline lowers the variance, or how far p may go from q before the stale gradient hurts. Nor does it say anything about the weights behind the logits, or about floating point. The bitwise equality of KL0 is checked by the program at every step, not proved.",
        "The centered term asks one thing: remember the distribution that drew the action, exactly. Remember it and the log-partition cancels, the push stays put and the baseline is free. Forget it by one rounding, and every one of those identities picks up an error term.",
      ],
      sources: [
        { label: "Lean: the definitions", href: leanDefs },
        { label: "Lean: the score", href: leanScore },
        { label: "Lean: the fading", href: leanFading },
        { label: "Lean: the expected push", href: leanExpected },
        { label: "Lean: KL0", href: leanMismatch },
        { label: "Lean: the λ-return", href: leanReturn },
      ],
    },
  ],
};
