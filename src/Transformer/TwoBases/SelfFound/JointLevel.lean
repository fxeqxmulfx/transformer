module

public import Transformer.Landscape.SaddleAvoidance.OpenStarts
public import Transformer.TwoBases.SelfFound.JointAnswers
public import Transformer.TwoBases.SelfFound.JointFew
public import Transformer.TwoBases.SelfFound.JointSmooth

/-!
# What the loss says about the end of a run

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

With a small constant rate the loss never rises, so the loss at any moment of a run bounds the loss
at its end.

* `joint_descent_keeps_many_units`: a run that is below `4656 * (97 - n)` at some step ends with
  weights in more than `n` units of each layer. For `n = 1`: a run that is below `446976`, against
  `451632` without weights, does not end with a single wave.
* `ncard_wrong_le`: at most `4 * loss` questions are answered wrong. So below the loss `1 / 4` all
  answers are right. With weight decay this last step says little: from the decay `1 / 5300` on no
  network has such a loss (`quarter_le_jointLoss` in `JointCostLevel`). For the decays up to `2 / 3`
  there is a higher level (`picksFirst_of_lt_rightLevel`), and at each of them some networks are
  below it (`exists_lt_rightLevel`).

Between these levels the loss does not tell how many answers are right: one wave can answer all of
them (`joint_descent_finds_right_answers` in `JointMain`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

open scoped Classical in
/-- **A low loss keeps many units alive to the end.** For a weight decay and every level there is a
bound on the rate below which every run that starts at most at the level converges to a critical
point of the loss, not above its start. If the loss at the start is below `4656 * (97 - count)`,
then at the end more than `count` units of the first layer and more than `count` units of the second
have weights.

Every step of a run is the start of the rest of it, so the same holds for the loss at any later
moment.

**What it does not say**: what the units hold, and how a run gets below such a level. At widths of
at least `96` and `48` and a small enough weight decay a level above `228144` does not ask for one
Dirichlet character in each unit (`joint_descent_ends_at_half_the_loss` in `EndsMain`). -/
theorem joint_descent_keeps_many_units {decay : ℝ} (decay_pos : 0 < decay) (level : ℝ) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
      ∀ start : AllWeights k l, jointLoss decay start ≤ level →
        ∃ limit, gradient (jointLoss decay) limit = 0 ∧
          jointLoss decay limit ≤ jointLoss decay start ∧
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop
            (𝓝 limit) ∧
          ∀ count : ℕ, jointLoss decay start < 4656 * (97 - count) →
            count < #{j : k | ∃ index, limit (.inl (j, index)) ≠ 0} ∧
            count < #{u : l | ∃ index, limit (.inr (u, index)) ≠ 0} := by
  obtain ⟨largest, largest_pos, converge⟩ := exists_tendsto_critical_le
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (isCompact_jointLoss_le decay_pos level)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt start low => ?_⟩
  obtain ⟨limit, critical, below, tends⟩ := converge rate rate_pos rate_lt start low
  refine ⟨limit, critical, below, tends, fun count less => ⟨?_, ?_⟩⟩
  · have floor := le_jointLoss_of_few_first (used := {j : k | ∃ index, limit (.inl (j, index)) ≠ 0})
      decay_pos.le (weights := limit) fun j outside index => by
        by_contra nonzero
        exact outside (mem_filter.mpr ⟨mem_univ j, index, nonzero⟩)
    exact Nat.cast_lt (α := ℝ).mp (by linarith)
  · have floor := le_jointLoss_of_few_second
      (used := {u : l | ∃ index, limit (.inr (u, index)) ≠ 0}) decay_pos.le (weights := limit)
      fun u outside index => by
        by_contra nonzero
        exact outside (mem_filter.mpr ⟨mem_univ u, index, nonzero⟩)
    exact Nat.cast_lt (α := ℝ).mp (by linarith)

/-- A question whose right answer does not have the strictly largest score has a squared error of at
least `1 / 2`. -/
lemma half_le_of_wrong {weights : AllWeights k l} {question : Question}
    (wrong : ¬ PicksFirst weights question (answer question)) :
    1 / 2 ≤ ∑ candidate, ‖jointScores weights question candidate -
      if candidate = answer question then 1 else 0‖ ^ 2 := by
  simp only [PicksFirst, not_forall, not_lt] at wrong
  obtain ⟨candidate, differs, above⟩ := wrong
  refine le_trans ?_ (sum_le_univ_sum_of_nonneg (s := {candidate, answer question})
    fun _ => sq_nonneg _)
  rw [sum_pair differs, ite_eq_right differs, ite_eq_left rfl, sub_zero]
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.one_re,
    Complex.one_im]
  set top := (jointScores weights question candidate).re
  set own := (jointScores weights question (answer question)).re
  nlinarith [sq_nonneg (top + own - 1), sq_nonneg (top - own),
    mul_self_nonneg (jointScores weights question candidate).im,
    mul_self_nonneg ((jointScores weights question (answer question)).im - 0)]

/-- **Few answers are wrong at a low loss**: at most `4 * loss` of the `903264` questions do not
give the right answer the strictly largest score. -/
theorem ncard_wrong_le {decay : ℝ} (decay_nonneg : 0 ≤ decay) (weights : AllWeights k l) :
    ({question | ¬ PicksFirst weights question (answer question)}.ncard : ℝ) ≤
      4 * jointLoss decay weights := by
  have finite := Set.toFinite {question | ¬ PicksFirst weights question (answer question)}
  have error : finite.toFinset.card • (1 / 2 : ℝ) ≤ 2 * jointError weights := by
    rw [jointError, ← mul_assoc, mul_one_div_cancel two_ne_zero, one_mul]
    exact (card_nsmul_le_sum _ _ _ fun question member =>
      half_le_of_wrong ((Set.Finite.mem_toFinset finite).mp member)).trans
        (sum_le_univ_sum_of_nonneg fun question => sum_nonneg fun _ _ => sq_nonneg _)
  rw [Set.ncard_eq_toFinset_card _ finite, jointLoss]
  rw [nsmul_eq_mul] at error
  linarith [mul_nonneg (div_nonneg decay_nonneg zero_le_two) (sq_nonneg ‖weights‖)]

/-- Below the loss `1 / 4` every question is answered right. From the weight decay `1 / 5300` on no
network has such a loss (`quarter_le_jointLoss`). A higher level is in
`picksFirst_of_lt_rightLevel`. -/
lemma picksFirst_of_jointLoss_lt {decay : ℝ} (decay_nonneg : 0 ≤ decay) {weights : AllWeights k l}
    (low : jointLoss decay weights < 1 / 4) (question : Question) :
    PicksFirst weights question (answer question) := by
  by_contra wrong
  have few := ncard_wrong_le decay_nonneg weights
  have some : 0 < {question | ¬ PicksFirst weights question (answer question)}.ncard :=
    (Set.ncard_pos (Set.toFinite _)).mpr ⟨question, wrong⟩
  have : (1 : ℝ) ≤ ({question | ¬ PicksFirst weights question (answer question)}.ncard : ℝ) :=
    Nat.one_le_cast.mpr some
  linarith

/-- Without weights the loss is `451632`, and the bound lets all `903264` answers be wrong. -/
example : ({question | ¬ PicksFirst (0 : AllWeights (Fin 97) (Fin 97)) question
    (answer question)}.ncard : ℝ) ≤ 4 * jointLoss 0 (0 : AllWeights (Fin 97) (Fin 97)) :=
  ncard_wrong_le le_rfl 0

end Transformer.TwoBases.SelfFound
