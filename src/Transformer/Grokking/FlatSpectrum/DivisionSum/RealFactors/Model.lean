module

public import Transformer.Grokking.Protocol.AdamConvergence.Factors
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Errors
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Restrict

/-!
# A product of two real matrices whose outputs have two parts

Source: `review/flat_spectrum.md`, item WD20, for the coordinates of a pair of complex factors. The
model is not there.

The model has real numbers only. A pair has a row of `width` of them, its code, and a summand has two
rows, one for the real part of the output and one for the imaginary part. The output is the pair of
the two dot products (`readoutOf`, `codeOf`).

This is the model of two complex factors in which the imaginary parts of the codes are held at `0`
(`widen_realPlace`). So the gradient and the second-order form of the squared loss come from that
model, and at a limit of AdamW on the real numbers the two properties `RealLimit` and `RealCurved`
hold (`realLimit_of_balance`, `realCurved_of_curvature`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {summand pair width : Type*}

/-- The weights: two numbers for each summand and each unit, one for each pair and each unit. -/
abbrev RealPlace (summand pair width : Type*) := (summand × width) × Bool ⊕ pair × width

/-- Where a weight is among the coordinates of two complex factors. -/
def realPlace : RealPlace summand pair width ↪ (summand × width ⊕ pair × width) × Bool where
  toFun := Sum.elim (fun place => (.inl place.1, place.2)) fun place => (.inr place, false)
  inj' := by
    rintro (⟨first, part⟩ | first) (⟨second, other⟩ | second) same <;> simp_all

/-- The two real rows of each summand, as one row of complex numbers. -/
def readoutOf (weights : RealPlace summand pair width → ℝ) : Matrix summand width ℂ :=
  of fun summand unit =>
    ⟨weights (.inl ((summand, unit), false)), weights (.inl ((summand, unit), true))⟩

/-- The codes of the pairs. -/
def codeOf (weights : RealPlace summand pair width → ℝ) : Matrix pair width ℝ :=
  of fun pair unit => weights (.inr (pair, unit))

/-- The widened weights are the coordinates of the readout and the codes. -/
lemma widen_realPlace (weights : RealPlace summand pair width → ℝ) :
    widen realPlace weights = pairCoords (readoutOf weights) (asComplex (codeOf weights)) := by
  funext ⟨place, part⟩
  rcases place with place | place
  · refine (widen_keep realPlace weights (.inl (place, part))).trans ?_
    cases part <;> rfl
  · cases part
    · exact widen_keep realPlace weights (.inr place)
    · refine (widen_of_notMem realPlace weights ?_).trans ?_
      · rintro (_ | _) <;> simp [realPlace]
      · simp [pairCoords, reIm]

variable [Fintype summand] [Fintype pair] [Fintype width]

/-- **The squared loss of the real model**, by the loss of two complex factors. -/
noncomputable def realPairLoss (seen : Set (summand × pair)) (table : Matrix summand pair ℂ) :
    EuclideanSpace ℝ (RealPlace summand pair width) → ℝ :=
  restrictedLoss (coordsLoss (fitLoss seen table)) realPlace

/-- The loss in terms of the readout and the codes. -/
lemma realPairLoss_apply (seen : Set (summand × pair)) (table : Matrix summand pair ℂ)
    (weights : EuclideanSpace ℝ (RealPlace summand pair width)) :
    realPairLoss seen table weights =
      fitLoss seen table
        (readoutOf (WithLp.ofLp weights) * (asComplex (codeOf (WithLp.ofLp weights)))ᴴ) := by
  rw [realPairLoss, restrictedLoss, coordsLoss, widen_realPlace, coordsU_pairCoords,
    coordsV_pairCoords]

/-- The gradient field of a squared loss on the coordinates of two complex factors. -/
lemma lossField_coordsLoss_table (seen : Set (summand × pair)) (table : Matrix summand pair ℂ) :
    lossField (coordsLoss (k := width) (fitLoss seen table)) =
      pairField fun product => mask seen (product - table) := by
  funext point coordinate
  rw [lossField, gradient_coordsLoss (fitLoss_first_order seen table)
    (continuous_mask_sub seen table) (analyticAt_fitLoss seen table)]

theorem analyticAt_realPairLoss (seen : Set (summand × pair)) (table : Matrix summand pair ℂ)
    (weights : EuclideanSpace ℝ (RealPlace summand pair width)) :
    AnalyticAt ℝ (realPairLoss seen table) weights :=
  analyticAt_restrictedLoss (analyticAt_coordsLoss (analyticAt_fitLoss seen table)) realPlace weights

variable {seen : Set (summand × pair)} {table : Matrix summand pair ℂ} {eps decay margin : ℝ}
  {weights : RealPlace summand pair width → ℝ}

/-- **The identity of a limit of AdamW on the real weights** is that of `RealLimit`. -/
theorem realLimit_of_balance (balance : ∀ place, decay * weights place =
      -(lossField (realPairLoss seen table) weights place /
        (|lossField (realPairLoss seen table) weights place| + eps))) :
    RealLimit seen table eps decay (readoutOf weights) (codeOf weights) := by
  have field (place : RealPlace summand pair width) := lossField_restrictedLoss (fun point =>
    (analyticAt_coordsLoss (k := width) (analyticAt_fitLoss seen table) point).differentiableAt)
      realPlace weights place
  rw [lossField_coordsLoss_table, widen_realPlace, pairField_pairCoords] at field
  constructor
  · intro column place
    have entry := balance (.inl ((column, place.1), place.2))
    rw [realPairLoss, field] at entry
    rcases place with ⟨unit, _ | _⟩ <;> exact entry
  · intro row unit
    have entry := balance (.inr (row, unit))
    rw [realPairLoss, field] at entry
    exact entry

/-- **The second-order form of the real weights** is that of `RealCurved`. -/
theorem realCurved_of_curvature (curved : ∀ direction : RealPlace summand pair width → ℝ,
      -margin * ∑ place, direction place ^ 2 ≤
        penalizedCurvature (lossField (realPairLoss seen table)) eps decay weights direction) :
    RealCurved seen table eps decay margin (readoutOf weights) (codeOf weights) := by
  intro first second
  obtain ⟨direction, first_eq, second_eq⟩ : ∃ direction : RealPlace summand pair width → ℝ,
      readoutOf direction = first ∧ codeOf direction = second :=
    ⟨Sum.elim (fun place => reIm (first place.1.1 place.1.2) place.2) fun place =>
      second place.1 place.2, rfl, rfl⟩
  have form := curved direction
  rw [realPairLoss, penalizedCurvature_restrictedLoss
    (analyticAt_coordsLoss (analyticAt_fitLoss seen table)), lossField_coordsLoss_table,
    widen_realPlace, widen_realPlace, first_eq, second_eq] at form
  refine le_trans (le_of_eq ?_) form
  congr 1
  rw [← first_eq, ← second_eq, ← widen_realPlace]
  simp only [sq]
  rw [sum_mul_widen]
  simp only [widen_keep]

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
