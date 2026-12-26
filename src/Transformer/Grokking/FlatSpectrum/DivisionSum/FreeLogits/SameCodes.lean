module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Rows
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Rank

/-!
# With free logits too, pairs that are asked the same have the same code at a limit

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`, for the identity of a limit;
`RealFactors.Rank` for the squared loss. The statements are not there.

The argument of `RealFactors.Rank` needs of the loss only that it is convex in the outputs. Given the
readout, the code of a pair minimizes the cross-entropies of its questions and the penalty of AdamW, a
strictly convex function. So two pairs with the same answers and the same seen summands have one
code at a limit (`code_eq_of_same_questions`). If there are fewer kinds of pairs than units, a unit
vector is sent to zero by all codes (`exists_unit_kernel`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Matrix
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
open Transformer.Grokking.Geometry (probability)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (crossEntropy)

variable {pair summand candidate width : Type*} [Fintype candidate] [Fintype width]
  [DecidableEq candidate] {seen : Finset (pair × summand)} {label : pair × summand → candidate}
  {weights : RowPlace pair summand candidate width → ℝ} {eps decay : ℝ}

/-- **The residuals are monotone in the logits**, for two questions with one label. -/
lemma sum_residual_sub_mul_nonneg {first second : pair × summand}
    (sameLabel : label first = label second) :
    0 ≤ ∑ option, (residual label weights first option - residual label weights second option) *
      (bilinearLogit weights first option - bilinearLogit weights second option) := by
  have forward := crossEntropy_first_order (bilinearLogit weights first)
    (bilinearLogit weights second) (label first)
  have backward := crossEntropy_first_order (bilinearLogit weights second)
    (bilinearLogit weights first) (label first)
  have value : ∑ option, (residual label weights first option - residual label weights second option) *
      (bilinearLogit weights first option - bilinearLogit weights second option) =
        -(∑ option, probability (bilinearLogit weights first) option *
          (bilinearLogit weights second option - bilinearLogit weights first option)) -
        ∑ option, probability (bilinearLogit weights second) option *
          (bilinearLogit weights first option - bilinearLogit weights second option) := by
    rw [← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun option _ => ?_
    rw [residual, residual, sameLabel]
    ring
  rw [value]
  linarith

variable [Fintype pair] [Fintype summand] [DecidableEq pair] [DecidableEq summand]

/-- **At a limit two pairs with the same answers and the same seen summands have the same code.** -/
theorem code_eq_of_same_questions (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ place, decay * weights place = -(lossField (bilinearLoss seen label) weights place /
      (|lossField (bilinearLoss seen label) weights place| + eps))) {first second : pair}
    (sameSeen : ∀ column, (first, column) ∈ seen ↔ (second, column) ∈ seen)
    (sameLabel : ∀ column, label (first, column) = label (second, column)) (unit : width) :
    weights (.inl first, unit) = weights (.inl second, unit) := by
  have places (unit : width) := sub_mul_sub_nonpos eps_pos decay_pos (limit (.inl first, unit))
    (limit (.inl second, unit))
  have total : 0 ≤ ∑ unit, (lossField (bilinearLoss seen label) weights (.inl first, unit) -
      lossField (bilinearLoss seen label) weights (.inl second, unit)) *
        (weights (.inl first, unit) - weights (.inl second, unit)) := by
    simp only [sub_mul, Finset.sum_sub_distrib]
    rw [sum_pairSlope_mul first fun unit => weights (.inl first, unit) - weights (.inl second, unit),
      sum_pairSlope_mul second fun unit => weights (.inl first, unit) - weights (.inl second, unit),
      ← Finset.sum_sub_distrib]
    refine Finset.sum_nonneg fun column _ => ?_
    by_cases member : (second, column) ∈ seen
    · rw [ite_eq_left ((sameSeen column).2 member), ite_eq_left member, ← Finset.sum_sub_distrib]
      refine (sum_residual_sub_mul_nonneg (weights := weights) (sameLabel column)).trans_eq
        (Finset.sum_congr rfl fun option _ => ?_)
      simp only [bilinearLogit, sub_mul, Finset.sum_sub_distrib]
    · rw [ite_eq_right fun other => member ((sameSeen column).1 other), ite_eq_right member, sub_zero]
  have zero := (Finset.sum_eq_zero_iff_of_nonpos fun unit _ => (places unit).1).1
    (le_antisymm (Finset.sum_nonpos fun unit _ => (places unit).1) total)
  exact (places unit).2 (zero unit (Finset.mem_univ unit))

/-- **A unit vector that all codes send to zero**, if there are fewer kinds of pairs than units. The
kind of a pair says its answers and the summands it is seen with. -/
theorem exists_unit_kernel {kind : Type*} [Fintype kind] (kindOf : pair → kind) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (limit : ∀ place, decay * weights place =
      -(lossField (bilinearLoss seen label) weights place /
        (|lossField (bilinearLoss seen label) weights place| + eps)))
    (sameSeen : ∀ first second, kindOf first = kindOf second → ∀ column,
      (first, column) ∈ seen ↔ (second, column) ∈ seen)
    (sameLabel : ∀ first second, kindOf first = kindOf second → ∀ column,
      label (first, column) = label (second, column))
    (wide : Fintype.card kind < Fintype.card width) :
    ∃ vector : width → ℝ, ∑ unit, vector unit ^ 2 = 1 ∧
      ∀ row, ∑ unit, weights (.inl row, unit) * vector unit = 0 := by
  have small := rank_le_of_same_rows (code := Matrix.of fun row unit => weights (.inl row, unit))
    kindOf fun first second same => funext fun unit => code_eq_of_same_questions eps_pos decay_pos
      limit (sameSeen first second same) (sameLabel first second same) unit
  obtain ⟨vectors, isFrame⟩ := exists_real_frame_of_rank (count := 1) _
    ((Nat.add_le_add_right small 1).trans wide)
  obtain ⟨kernel, length⟩ := real_frame_facts isFrame 0
  exact ⟨vectors 0, length, fun row => congrFun kernel row⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
