module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.SharedReadout

/-!
# The empty network of a shared readout is a second-order limit, and runs end at it

Source: as in `SharedReadout`. The statements are not there.

* `empty_network_is_second_order`: at every width, for every set of seen questions and all
  `ε, decay > 0`, the zero weights satisfy the identity of a limit of AdamW, and the second-order
  form of the mean cross-entropy and the penalty is `ε decay |d|²` there.
* `exists_ball_run_to_empty_network`: a ball of starts around them runs into them, at every rate up to
  `1 / decay`; in the limit no question has a right answer.
* `exists_ball_division`: the task `(a / b + c) mod 97`, any seen set.

For a product of two factors the zero weights are no second-order limit once the decay is small: there
`residual_sq_le` holds, and the residual of a label at equal logits is `1 / 97 - 1`. So the third
factor makes the difference, and not the free logits.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

variable {pair summand candidate width : Type*} [Fintype pair] [Fintype summand] [Fintype candidate]
  [Fintype width] (seen : Finset (pair × summand)) (label : pair × summand → candidate)

omit [Fintype pair] [Fintype summand] [Fintype candidate] in
/-- The empty network gives every candidate the logit `0`. -/
lemma sharedLogit_zero (question : pair × summand) (option : candidate) :
    sharedLogit (0 : SharedPlace pair summand candidate width → ℝ) question option = 0 := by
  simp [sharedLogit]

/-- **The empty network is a second-order limit of AdamW at every width**: it satisfies the identity
of a limit, the second-order form is `ε decay |d|²` in every direction, and all logits are `0`. -/
theorem empty_network_is_second_order {eps decay : ℝ} (eps_pos : 0 < eps) :
    (∀ place, decay * (0 : SharedPlace pair summand candidate width → ℝ) place =
      -(lossField (sharedLoss seen label) 0 place /
        (|lossField (sharedLoss seen label) 0 place| + eps))) ∧
    (∀ direction : SharedPlace pair summand candidate width → ℝ,
      penalizedCurvature (lossField (sharedLoss seen label)) eps decay 0 direction =
        eps * decay * ∑ place, direction place ^ 2) :=
  second_order_of_flat analyticAt_sharedLoss sharedLoss_isLittleO eps_pos

/-- **A ball of starts runs into the empty network.** For every seen set, every width, all
`ε, decay > 0`, `0 ≤ β₁ < 1`, any `β₂` and every warmup there is a ball around the zero weights such
that at every rate up to `1 / decay` full-batch AdamW on the mean cross-entropy converges from every
start of the ball to the zero weights.

Not promised: the size of the ball, or how probable it is for a given law of the starts. -/
theorem exists_ball_run_to_empty_network {beta1 beta2 eps decay : ℝ} (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (warmup : ℕ) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 →
      ∀ start : SharedPlace pair summand candidate width → ℝ,
        (WithLp.toLp 2 start : EuclideanSpace ℝ _) ∈ Metric.ball 0 radius →
          Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
            (fun _ => lossField (sharedLoss seen label)) start step).params) atTop (𝓝 0) :=
  exists_ball_run_to_zero (contDiff_iff_contDiffAt.2 fun weights =>
    (analyticAt_sharedLoss weights).contDiffAt) sharedLoss_isLittleO beta1_nonneg beta1_lt eps_pos
      decay_pos warmup

/-- **On `a / b + c` modulo `97` the second-order points do not decide the answers**, for free logits
with a shared readout. At every width, for every set of seen questions, `ε = 10⁻⁸` and every
`decay > 0`, a ball of starts runs to weights that satisfy everything that
`adamW_converges_to_second_order` promises of a limit, with the form `ε decay |d|²`, and at which no
question has a candidate with the largest logit. -/
theorem exists_ball_division (seen : Finset Question) (width : Type*) [Fintype width] {decay : ℝ}
    (decay_pos : 0 < decay) (warmup : ℕ) :
    ∃ radius > 0, ∀ rate, 0 < rate → rate * decay ≤ 1 →
      ∀ start : SharedPlace Pair (ZMod 97) (ZMod 97) width → ℝ,
        (WithLp.toLp 2 start : EuclideanSpace ℝ _) ∈ Metric.ball 0 radius →
          ∃ limit : SharedPlace Pair (ZMod 97) (ZMod 97) width → ℝ,
            Tendsto (fun step => (adamRun ⟨rate, warmup, 9 / 10, 49 / 50, 1 / 10 ^ 8, decay⟩
              (fun _ => lossField (sharedLoss seen answer)) start step).params) atTop (𝓝 limit) ∧
            (∀ direction, penalizedCurvature (lossField (sharedLoss seen answer)) (1 / 10 ^ 8) decay
              limit direction = 1 / 10 ^ 8 * decay * ∑ place, direction place ^ 2) ∧
            ∀ question, ∃ option ≠ answer question,
              sharedLogit limit question (answer question) ≤ sharedLogit limit question option := by
  obtain ⟨radius, radius_pos, runs⟩ := exists_ball_run_to_empty_network (width := width) seen answer
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (by norm_num) (by norm_num)
      (by norm_num) decay_pos warmup
  refine ⟨radius, radius_pos, fun rate rate_pos small start member => ⟨0, runs rate rate_pos small
    start member, (empty_network_is_second_order seen answer (by norm_num)).2, fun question =>
      ⟨answer question + 1, by simp [show (1 : ZMod 97) ≠ 0 by decide], ?_⟩⟩⟩
  rw [sharedLogit_zero, sharedLogit_zero]

/-- All questions, the width `128`, the decay `0.01` and the warmup `10`. -/
example := exists_ball_division Finset.univ (Fin 128) (decay := 1 / 100) (by norm_num) 10

/-- Two pairs, two summands, two candidates and three units. -/
example := empty_network_is_second_order (width := Fin 3) (Finset.univ : Finset (Fin 2 × Fin 2))
  (fun question => question.1 + question.2) (eps := 1) (decay := 1) one_pos

example := exists_ball_run_to_empty_network (width := Fin 3) (Finset.univ : Finset (Fin 2 × Fin 2))
  (fun question => question.1 + question.2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (by norm_num) (by norm_num) one_pos one_pos 10

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
