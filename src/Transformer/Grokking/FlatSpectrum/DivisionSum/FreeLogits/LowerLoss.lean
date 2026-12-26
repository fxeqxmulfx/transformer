module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Minimizer
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Padding

/-!
# One unit of a shared readout can lower the mean cross-entropy

Source: as in `SharedReadout`. The statements are not there.

With the numbers `1` for the pair, the summand and the answer of one seen question and `0` elsewhere,
one unit gives the right candidate of this question the logit `1` and leaves all other logits at `0`.
The cross-entropy of the question falls and the others do not change (`exists_lower_loss`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Geometry (probability)
open Transformer.Landscape.Neural (crossEntropy crossEntropy_nonneg)

variable {pair summand candidate : Type*} [Fintype pair] [Fintype summand] [Fintype candidate]
  {seen : Finset (pair × summand)} {label : pair × summand → candidate}

lemma sharedLoss_nonneg {width : Type*} [Fintype width]
    (weights : EuclideanSpace ℝ (SharedPlace pair summand candidate width)) :
    0 ≤ sharedLoss seen label weights :=
  div_nonneg (Finset.sum_nonneg fun _ _ => crossEntropy_nonneg _ _) (Nat.cast_nonneg _)

/-- With all logits `0` the loss is that of the zero weights. -/
lemma sharedLoss_eq_of_logit_zero {width : Type*} [Fintype width]
    {weights : SharedPlace pair summand candidate width → ℝ}
    (zero : ∀ question option, sharedLogit weights question option = 0) :
    sharedLoss seen label (WithLp.toLp 2 weights) =
      sharedLoss seen label (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate width)) := by
  have same : sharedLogit weights = sharedLogit (0 : SharedPlace pair summand candidate width → ℝ) := by
    funext question option
    rw [zero, sharedLogit_zero]
  simp only [sharedLoss, WithLp.ofLp_zero, same]

omit [Fintype pair] [Fintype summand] in
/-- Moving the logit of the label from `0` to `1` lowers the cross-entropy, for three candidates or
more. -/
lemma crossEntropy_indicator_lt [DecidableEq candidate] (many : 3 ≤ Fintype.card candidate)
    (target : candidate) : crossEntropy (fun option => if option = target then (1 : ℝ) else 0) target <
      crossEntropy (fun _ : candidate => (0 : ℝ)) target := by
  have upper := crossEntropy_le_add (fun _ : candidate => (0 : ℝ))
    (fun option => if option = target then (1 : ℝ) else 0) target (r := 1) fun option => by
      split_ifs <;> simp
  have share : probability (fun _ : candidate => (0 : ℝ)) target ≤ 1 / 3 := by
    have large : (3 : ℝ) ≤ Fintype.card candidate := by exact_mod_cast many
    simp only [probability, Real.exp_zero, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
    exact one_div_le_one_div_of_le (by norm_num) large
  simp only [sub_zero, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    at upper
  linarith

/-- **One unit lowers the loss**: some weights, all `0` or `1`, have a smaller loss than the zero
weights, if there is a seen question and are three candidates or more. -/
theorem exists_lower_loss (nonempty : seen.Nonempty) (many : 3 ≤ Fintype.card candidate) :
    ∃ weights : SharedPlace pair summand candidate Unit → ℝ,
      (∀ place, weights place = 0 ∨ weights place = 1) ∧
        sharedLoss seen label (WithLp.toLp 2 weights) <
          sharedLoss seen label (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate Unit)) := by
  classical
  obtain ⟨⟨row, column⟩, member⟩ := nonempty
  obtain ⟨weights, weights_eq⟩ : ∃ weights : SharedPlace pair summand candidate Unit → ℝ,
      weights = fun place => if place.1 = .inl row ∨ place.1 = .inr (.inl column) ∨
        place.1 = .inr (.inr (label (row, column))) then 1 else 0 := ⟨_, rfl⟩
  have logit (question : pair × summand) (option : candidate) : sharedLogit weights question option =
      if question = (row, column) ∧ option = label (row, column) then 1 else 0 := by
    rw [weights_eq]
    simp only [sharedLogit, Fintype.sum_unique, Sum.inl.injEq, Sum.inr.injEq, reduceCtorEq, or_false,
      false_or, Prod.ext_iff]
    split_ifs <;> simp_all
  refine ⟨weights, fun place => ?_, ?_⟩
  · rw [weights_eq]
    by_cases used : place.1 = .inl row ∨ place.1 = .inr (.inl column) ∨
      place.1 = .inr (.inr (label (row, column))) <;> simp [used]
  · have strict : crossEntropy (sharedLogit weights (row, column)) (label (row, column)) <
        crossEntropy (sharedLogit (WithLp.ofLp (0 : EuclideanSpace ℝ
          (SharedPlace pair summand candidate Unit))) (row, column)) (label (row, column)) := by
      have first : sharedLogit weights (row, column) =
          fun option => if option = label (row, column) then 1 else 0 := by
        funext option
        simp [logit]
      have second : sharedLogit (WithLp.ofLp (0 : EuclideanSpace ℝ
          (SharedPlace pair summand candidate Unit))) (row, column) = fun _ => 0 :=
        funext fun option => sharedLogit_zero _ option
      rw [first, second]
      exact crossEntropy_indicator_lt many _
    have card_pos : (0 : ℝ) < seen.card := Nat.cast_pos.2 (Finset.card_pos.2 ⟨_, member⟩)
    refine div_lt_div_of_pos_right (Finset.sum_lt_sum (fun question _ => ?_) ⟨_, member, ?_⟩) card_pos
    · by_cases same : question = (row, column)
      · rw [same]
        exact strict.le
      · refine le_of_eq (congrArg₂ _ (funext fun option => ?_) rfl)
        rw [WithLp.ofLp_zero, sharedLogit_zero, logit, ite_eq_right fun both => same both.1]
    · exact strict

/-- Two pairs, two summands and three candidates, all questions seen. -/
example := exists_lower_loss (label := fun question : Fin 2 × Fin 2 => (0 : Fin 3))
  Finset.univ_nonempty (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
