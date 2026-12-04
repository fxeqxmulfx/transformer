module

public import Transformer.Rotate90.CapriMicro.DivisionPhasePolygon
public import Transformer.Rotate90.CapriMicro.DivisionZeroLogitSums
public import Transformer.Rotate90.CapriMicro.DivisionAffineLogitSums

/-!
# Edge tests in zero-relative logits

Source: `review/flat_spectrum.md`, *Edge tests for zero answers*.
The exterior of each translated comparison polygon is a finite
disjunction of strict upper bounds on nonnegative weighted odds.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open Grokking.FiniteRecovery (comparisonHull)
open scoped ComplexConjugate

/-- A class's deficit from the supporting line of a phase edge. -/
noncomputable def divisionPhaseEdgeDeficit (χ : MulChar (ZMod 97) ℂ) (edge : Token)
    (forward : Bool) (q : Token) : ℝ :=
  1 + divisionPhaseCap -
    (conj (divisionPhaseEdgeNormal χ edge forward) * (divisionProbeCode χ q).1).re

theorem divisionPhaseEdgeDeficit_nonneg (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {edge q : Token} (he : edge ≠ 0) (hq : q ≠ 0) (f : Bool) :
    0 ≤ divisionPhaseEdgeDeficit χ edge f q :=
  sub_nonneg.mpr (divisionPhaseEdge_supports χ hfive he hq f)

/-- The edge deficit averaged with odds relative to zero, without
normalization by the softmax partition function. -/
noncomputable def divisionZeroEdgeOddsSum (χ : MulChar (ZMod 97) ℂ) (edge : Token)
    (forward : Bool) (z : Token → ℝ) : ℝ :=
  ∑ q ∈ univ.erase 0, divisionPhaseEdgeDeficit χ edge forward q * Real.exp (z q - z 0)

private theorem divisionZeroEdgeOddsSum_eq_phase (χ : MulChar (ZMod 97) ℂ) (edge : Token)
    (forward : Bool) (z : Token → ℝ) :
    divisionZeroEdgeOddsSum χ edge forward z =
      (1 + divisionPhaseCap) * divisionZeroRelativeMass z -
        (conj (divisionPhaseEdgeNormal χ edge forward) * divisionZeroRelativePhase χ z).re := by
  let n := divisionPhaseEdgeNormal χ edge forward
  let r (q : Token) := Real.exp (z q - z 0)
  have h : (conj n * divisionZeroRelativePhase χ z).re =
      ∑ q ∈ univ.erase 0, (conj n * (divisionProbeCode χ q).1).re * r q := by
    unfold divisionZeroRelativePhase
    rw [mul_sum, Complex.re_sum]
    refine sum_congr rfl fun q _ => ?_
    rw [mul_smul_comm, Complex.real_smul, Complex.re_ofReal_mul, mul_comm]
  unfold divisionZeroEdgeOddsSum divisionPhaseEdgeDeficit divisionZeroRelativeMass
  simp_rw [sub_mul, sum_sub_distrib, ← mul_sum]
  exact congrArg (_ - ·) h.symm

/-- A zero comparison fails exactly when the mass and every edge
inequality of the translated polygon hold. -/
theorem division_zero_comparisonHull_iff_edgeOdds (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (cell : Token × Fin 96) {wrong : Token} (hw : wrong ≠ 0) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    divisionProbePair χ w cell ∈ comparisonHull (divisionProbeCode χ) 0 wrong ↔
      1 ≤ divisionZeroRelativeMass z ∧ ∀ edge : Token, edge ≠ 0 → ∀ f : Bool,
        divisionPhaseEdgeDeficit χ edge f wrong ≤ divisionZeroEdgeOddsSum χ edge f z := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let M := divisionZeroRelativeMass z
  let Z := divisionZeroRelativePhase χ z
  let u := (divisionProbeCode χ wrong).1
  dsimp only
  refine (division_zero_comparisonHull_iff_relativeLogits χ w cell hw).trans ?_
  change (1 ≤ M ∧ ∃ t ∈ divisionNonzeroPhaseHull χ, Z = u + (M - 1) • t) ↔ 1 ≤ M ∧ _
  apply and_congr_right
  intro hM
  have hs (t : ℂ) : Z = u + (M - 1) • t ↔ Z - u = (M - 1) • t := by
    rw [sub_eq_iff_eq_add, add_comm u]
  simp_rw [hs]
  rw [division_scaledPhaseHull_iff_edge χ hχ hfive (Z - u) (sub_nonneg.mpr hM)]
  apply forall_congr'
  intro edge
  apply imp_congr_right
  intro _
  apply forall_congr'
  intro f
  rw [divisionZeroEdgeOddsSum_eq_phase, mul_sub, Complex.sub_re]
  unfold divisionPhaseEdgeDeficit
  change (conj (divisionPhaseEdgeNormal χ edge f) * Z).re -
      (conj (divisionPhaseEdgeNormal χ edge f) * u).re ≤ (1 + divisionPhaseCap) * (M - 1) ↔
    1 + divisionPhaseCap - (conj (divisionPhaseEdgeNormal χ edge f) * u).re ≤
      (1 + divisionPhaseCap) * M - (conj (divisionPhaseEdgeNormal χ edge f) * Z).re
  constructor <;> intro h <;> linarith only [h]

/-- An edge with weighted odds strictly below its deficit for the
wrong class certifies the comparison, even when the wrong mass is
at least one. Conversely, mass below one or an edge certifies every
strictly passing comparison. -/
theorem division_zero_avoids_hull_iff_edgeOdds (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (cell : Token × Fin 96) {wrong : Token} (hw : wrong ≠ 0) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    divisionProbePair χ w cell ∉ comparisonHull (divisionProbeCode χ) 0 wrong ↔
      divisionZeroRelativeMass z < 1 ∨ ∃ edge : Token, edge ≠ 0 ∧ ∃ f : Bool,
        divisionZeroEdgeOddsSum χ edge f z < divisionPhaseEdgeDeficit χ edge f wrong := by
  classical
  dsimp only
  refine (not_congr (division_zero_comparisonHull_iff_edgeOdds χ hχ hfive w cell hw)).trans ?_
  push Not
  rw [imp_iff_not_or, not_le]

/-- The linear part of an affine support for a zero answer. Its
offset is one. The rival's deficit normalizes its score to minus one. -/
noncomputable def divisionZeroEdgeSupport (χ : MulChar (ZMod 97) ℂ) (edge : Token)
    (f : Bool) (wrong : Token) : (ℂ × ℝ) →L[ℝ] ℝ :=
  let d := divisionPhaseEdgeDeficit χ edge f wrong
  d⁻¹ • divisionProbeLinear (divisionPhaseEdgeNormal χ edge f) (-(1 + divisionPhaseCap + d))

/-- A passing edge yields an explicit affine support that is legal
on every code and has positive score on the native probes. -/
theorem division_zero_edgeSupport_pos (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (cell : Token × Fin 96) {edge wrong : Token}
    (he : edge ≠ 0) (f : Bool)
    (hpass : divisionZeroEdgeOddsSum χ edge f (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) <
      divisionPhaseEdgeDeficit χ edge f wrong) :
    let l := divisionZeroEdgeSupport χ edge f wrong
    (∀ q, l (divisionProbeCode χ q) + 1 ≤ if q = 0 then 1 else if q = wrong then -1 else 0) ∧
      0 < l (divisionProbePair χ w cell) + 1 := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let d := divisionPhaseEdgeDeficit χ edge f wrong
  let l := divisionZeroEdgeSupport χ edge f wrong
  have hd₀ : 0 ≤ divisionZeroEdgeOddsSum χ edge f z :=
    sum_nonneg fun q hq => mul_nonneg (divisionPhaseEdgeDeficit_nonneg χ hfive he (mem_erase.mp hq).1 f)
      (Real.exp_pos _).le
  have hd : 0 < d := hd₀.trans_lt hpass
  have h0 : l (divisionProbeCode χ 0) + 1 = 1 := by
    rw [divisionProbeCode_zero]
    change l 0 + 1 = 1
    rw [map_zero, zero_add]
  have hq (q : Token) (hn : q ≠ 0) :
      l (divisionProbeCode χ q) + 1 = -(divisionPhaseEdgeDeficit χ edge f q / d) := by
    dsimp only [l, divisionZeroEdgeSupport]
    rw [smul_apply, divisionProbeLinear_apply, divisionProbeCode_nonzero_snd χ hn]
    simp only [Complex.star_def, mul_one, smul_eq_mul]
    let A := (conj (divisionPhaseEdgeNormal χ edge f) * (divisionProbeCode χ q).1).re
    change d⁻¹ * (A + -(1 + divisionPhaseCap + d)) + 1 =
      -((1 + divisionPhaseCap - A) / d)
    field_simp [hd.ne']
    ring
  refine ⟨?_, ?_⟩
  · intro q
    by_cases hn : q = 0
    · rw [hn, h0, ite_eq_left rfl]
    · rw [ite_eq_right hn, hq q hn]
      by_cases heq : q = wrong
      · subst q
        rw [ite_eq_left rfl, show divisionPhaseEdgeDeficit χ edge f wrong / d = 1 from div_self hd.ne']
      · rw [ite_eq_right heq]
        exact neg_nonpos.mpr (div_nonneg (divisionPhaseEdgeDeficit_nonneg χ hfive he hn f) hd.le)
  · apply (divisionProbeAffine_pos_iff_relativeExponentialSum χ w cell l 1 0).mpr
    rw [h0]
    have hsum : divisionWrongClassExponentialSum χ l 1 z 0 = divisionZeroEdgeOddsSum χ edge f z / d := by
      unfold divisionWrongClassExponentialSum divisionZeroEdgeOddsSum
      rw [Finset.sum_div]
      refine sum_congr rfl fun q hmem => ?_
      rw [hq q (mem_erase.mp hmem).1, neg_neg, div_mul_eq_mul_div]
    change divisionWrongClassExponentialSum χ l 1 z 0 < 1
    rw [hsum]
    exact (div_lt_one₀ hd).mpr hpass

example (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (cell : Token × Fin 96) :=
  division_zero_avoids_hull_iff_edgeOdds χ hχ hfive w cell (wrong := 1) (by decide)

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  divisionPhaseEdgeDeficit_nonneg χ hfive (edge := 1) (q := 5) (by decide) (by decide) true

end Transformer.Rotate90.CapriMicro
