module

public import Transformer.CapriRL.Selective.Objective

/-!
# First and second derivatives of the selective score

Source: Field Notes, *Capri-RL v2*, § *Move one logit* and
*How much curvature remains?*. Both derivatives hold for arbitrary
finite vocabularies and fixed prefix weights.
-/

@[expose] public section

namespace Transformer.CapriRL.Selective

open Finset

variable {Action : Type*} [Fintype Action] [DecidableEq Action]

/-- Capri-RL v2, § Move one logit. Aggregating the one-hot contributions
gives the signed weight of the chosen coordinate. -/
theorem sum_indicator (weights distribution : Action → ℝ) (coordinate : Action) :
    (∑ action, weights action * (indicator action coordinate - distribution coordinate)) =
      weights coordinate - mass weights * distribution coordinate := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, mass, indicator, mul_ite, mul_one, mul_zero,
    sum_ite_eq', mem_univ, ite_true]

/-- Capri-RL v2, § Move one logit. The ordinary gradient tracks the
current policy on both branches. -/
theorem hasDerivAt_ordinary (weights logits : Action → ℝ) (coordinate : Action) :
    HasDerivAt (fun step => ordinary weights (moveLogit logits coordinate step))
      (weights coordinate - mass weights * softmax logits coordinate) 0 := by
  have : Nonempty Action := ⟨coordinate⟩
  unfold ordinary
  rw [← sum_indicator]
  refine HasDerivAt.fun_sum fun action _ => ?_
  simpa only [moveLogit_zero] using
    (hasDerivAt_logSoftmax logits action coordinate 0).const_mul (weights action)

/-- Capri-RL v2, § Move one logit. Under full centering the same
gradient is evaluated at the sampling distribution on every pass. -/
theorem hasDerivAt_centered (weights sampling logits : Action → ℝ) (coordinate : Action) :
    HasDerivAt (fun step => centered weights sampling (moveLogit logits coordinate step))
      (weights coordinate - mass weights * softmax sampling coordinate) 0 := by
  have : Nonempty Action := ⟨coordinate⟩
  unfold centered
  rw [← sum_indicator]
  exact HasDerivAt.fun_sum fun action _ =>
    (hasDerivAt_centeredScore logits (softmax sampling) action coordinate 0
      (sum_softmax sampling)).const_mul (weights action)

/-- Capri-RL v2, § Move one logit. This is the derivative of the selected
objective itself, with no changes to the sampler or weights during replay. -/
theorem hasDerivAt_selective (weights sampling logits : Action → ℝ) (coordinate : Action) :
    HasDerivAt (fun step => selective weights sampling (moveLogit logits coordinate step))
      (push weights sampling logits coordinate) 0 := by
  unfold push reference selective
  by_cases negative : mass weights < 0
  · simp only [negative, ↓reduceIte]
    exact hasDerivAt_centered weights sampling logits coordinate
  · simp only [negative, ↓reduceIte]
    exact hasDerivAt_ordinary weights logits coordinate

/-- Capri-RL v2, § Move one logit. The first derivative at the sampling
logits agrees with the ordinary weighted log-probability gradient. -/
theorem first_push (weights sampling : Action → ℝ) (coordinate : Action) :
    deriv (fun step => selective weights sampling (moveLogit sampling coordinate step)) 0 =
      weights coordinate - mass weights * softmax sampling coordinate := by
  rw [(hasDerivAt_selective weights sampling sampling coordinate).deriv, push, reference]
  split <;> rfl

/-- Capri-RL v2, § How much curvature remains? For ordinary replay
the signed mass multiplies the softmax covariance with a minus sign. -/
theorem ordinary_hessian_entry (weights logits : Action → ℝ) (row column : Action) :
    deriv (fun outer => deriv (fun inner => ordinary weights
      (moveLogit (moveLogit logits column outer) row inner)) 0) 0 =
        -(mass weights) * (softmax logits row * (indicator row column - softmax logits column)) := by
  simp_rw [(hasDerivAt_ordinary weights _ row).deriv]
  simpa only [moveLogit_zero, neg_mul] using
    (((hasDerivAt_softmax logits row column 0).const_mul (mass weights)).const_sub (weights row)).deriv

/-- Capri-RL v2, § How much curvature remains? Full score centering
eliminates every mixed and diagonal second derivative for either sign. -/
theorem centered_hessian_entry (weights sampling logits : Action → ℝ) (row column : Action) :
    deriv (fun outer => deriv (fun inner => centered weights sampling
      (moveLogit (moveLogit logits column outer) row inner)) 0) 0 = 0 := by
  simp_rw [(hasDerivAt_centered weights sampling _ row).deriv]
  exact (hasDerivAt_const _ _).deriv

/-- Capri-RL v2, § How much curvature remains? Differentiate one component of
the selected gradient along another coordinate, allowing the two to coincide. -/
theorem hasDerivAt_push (weights sampling logits : Action → ℝ) (row column : Action) :
    HasDerivAt (fun step => push weights sampling (moveLogit logits column step) row)
      (-(max (mass weights) 0) *
        (softmax logits row * (indicator row column - softmax logits column))) 0 := by
  unfold push reference
  by_cases negative : mass weights < 0
  · simp only [negative, ↓reduceIte, max_eq_right negative.le, neg_zero, zero_mul]
    exact hasDerivAt_const _ _
  · rw [max_eq_left (not_lt.mp negative)]
    simp only [negative, ↓reduceIte, neg_mul]
    simpa only [moveLogit_zero] using
      ((hasDerivAt_softmax logits row column 0).const_mul (mass weights)).const_sub (weights row)

/-- The mixed second derivative formed by moving the two coordinates
successively in the original objective. -/
noncomputable def hessian (weights sampling logits : Action → ℝ) (row column : Action) : ℝ :=
  deriv (fun outer => deriv (fun inner => selective weights sampling
    (moveLogit (moveLogit logits column outer) row inner)) 0) 0

/-- Capri-RL v2, § How much curvature remains? The matrix entries are those
of the softmax covariance multiplied by the negative positive part of M. -/
theorem hessian_entry (weights sampling logits : Action → ℝ) (row column : Action) :
    hessian weights sampling logits row column = -(max (mass weights) 0) *
      (softmax logits row * (indicator row column - softmax logits column)) := by
  unfold hessian
  simp_rw [(hasDerivAt_selective weights sampling _ row).deriv]
  exact (hasDerivAt_push weights sampling logits row column).deriv

/-- Capri-RL v2, § How much curvature remains? The quadratic form of the
actual second derivatives is a signed variance in every direction. -/
theorem hessian_variance [Nonempty Action] (weights sampling logits direction : Action → ℝ) :
    (∑ row, direction row * ∑ column, hessian weights sampling logits row column * direction column) =
      -(max (mass weights) 0) * ∑ row, softmax logits row *
        (direction row - ∑ column, softmax logits column * direction column) ^ 2 := by
  let average := ∑ column, softmax logits column * direction column
  have product (row : Action) :
      (∑ column, hessian weights sampling logits row column * direction column) =
        -(max (mass weights) 0) * (softmax logits row * (direction row - average)) := by
    simp only [hessian_entry, mul_assoc, ← mul_sum, sub_mul, sum_sub_distrib, indicator,
      ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true, average]
  simp_rw [product]
  have zero : (∑ row, softmax logits row * (direction row - average)) = 0 := by
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, sum_softmax, one_mul, average, sub_self]
  calc
    _ = -(max (mass weights) 0) * ∑ row, softmax logits row * (direction row - average) ^ 2 +
        (-(max (mass weights) 0) * average) *
          (∑ row, softmax logits row * (direction row - average)) := by
          rw [mul_sum, mul_sum, ← sum_add_distrib]
          exact sum_congr rfl fun row _ => by ring
    _ = _ := by rw [zero, mul_zero, add_zero]

/-- Capri-RL v2, § How much curvature remains? No direction in logit space
has positive curvature, including off the sampling policy. -/
theorem hessian_nonpositive [Nonempty Action] (weights sampling logits direction : Action → ℝ) :
    (∑ row, direction row * ∑ column, hessian weights sampling logits row column * direction column) ≤ 0 := by
  rw [hessian_variance, neg_mul]
  exact neg_nonpos.mpr (mul_nonneg (le_max_right _ _) (sum_nonneg fun row _ =>
    mul_nonneg (softmax_pos logits row).le (sq_nonneg _)))

end Transformer.CapriRL.Selective
