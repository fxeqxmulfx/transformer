module

public import Transformer.Rotate90.CapriMicro.RowTangentError
public import Transformer.Rotate90.CapriMicro.ReweightedExpectation
public import Transformer.Rotate90.CapriMicro.DivisionAdamWPrefixMargin

/-!
# Direction errors in division gaps and phase slopes

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The held-out gap compares two output slopes. The phase slope instead
pairs all logit slopes with their probability-weighted centered character,
so its error uses the individual probabilities and distances to the
current phase. Both estimates allow ties in the forward activations.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set CapriNorm
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

private theorem hasDerivWithinAt_softmaxValue {I : Type*} [Fintype I]
    {z : ℝ → I → ℝ} {dz : I → ℝ} {s : Set ℝ} {t : ℝ}
    (h : ∀ q, HasDerivWithinAt (fun x => z x q) (dz q) s t) (q : I) :
    HasDerivWithinAt (fun x => softmaxValue (z x) q)
      (softmaxValue (z t) q * (dz q - ∑ j, softmaxValue (z t) j * dz j)) s t := by
  let D := ∑ j, Real.exp (z t j)
  have hD : D ≠ 0 := (sum_exp_pos (z t) q).ne'
  have hs : HasDerivWithinAt (fun x => ∑ j, Real.exp (z x j))
      (∑ j, Real.exp (z t j) * dz j) s t :=
    HasDerivWithinAt.fun_sum fun j _ => (h j).exp
  refine (((h q).exp).div hs hD).congr_deriv ?_
  simp only [softmaxValue, div_mul_eq_mul_div, ← sum_div]
  change (Real.exp (z t q) * dz q * D - Real.exp (z t q) * (∑ j, Real.exp (z t j) * dz j)) /
    D ^ 2 = Real.exp (z t q) * (dz q - (∑ j, Real.exp (z t j) * dz j) / D) / D
  field_simp [hD]

private theorem hasDerivWithinAt_phaseExpectation {I : Type*} [Fintype I]
    {z : ℝ → I → ℝ} {dz : I → ℝ} {s : Set ℝ} {t : ℝ}
    (h : ∀ q, HasDerivWithinAt (fun x => z x q) (dz q) s t) (code : I → ℂ) :
    HasDerivWithinAt (fun x => ∑ q, softmaxValue (z x) q • code q)
      (reweightedExpectationSlope (softmaxValue (z t)) dz code) s t := by
  let p := softmaxValue (z t)
  let m := ∑ q, p q * dz q
  let X := ∑ q, p q • code q
  refine (HasDerivWithinAt.fun_sum fun q _ => (hasDerivWithinAt_softmaxValue h q).smul_const (code q)).congr_deriv ?_
  change (∑ q, (p q * (dz q - m)) • code q) = ∑ q, (p q * dz q) • (code q - X)
  have he : (∑ q, (p q * m) • code q) = m • X := by
    simp only [X, smul_sum, smul_smul, mul_comm]
  simp only [mul_sub, sub_smul, smul_sub, sum_sub_distrib, he, ← sum_smul, m]

/-- The division feature's right derivative along a weight direction. -/
noncomputable def divisionPhaseRightTangent (χ : MulChar (ZMod 97) ℂ)
    (w u : Weights 8 16 4) (a : Token) (b : Fin 96) : ℂ :=
  let d := divisionDenominator b
  reweightedExpectationSlope (softmaxValue (logits w a d))
    (logitRightTangent w u a d) (fun q : Token => χ (q.val : ZMod 97))

theorem hasDerivWithinAt_divisionFeature_right (χ : MulChar (ZMod 97) ℂ)
    {w : ℝ → Weights 8 16 4} {u : Weights 8 16 4} {t : ℝ}
    (h : ∀ i, HasDerivWithinAt (fun x => w x i) (u i) (Ioi t) t) (a : Token) (b : Fin 96) :
    HasDerivWithinAt (fun x => divisionFeature χ (w x) a b)
      (divisionPhaseRightTangent χ (w t) u a b) (Ioi t) t :=
  hasDerivWithinAt_phaseExpectation
    (fun q => hasDerivWithinAt_logits_right h a (divisionDenominator b) q) _

/-- Weighted phase radius from the coordinate radii of the direction. -/
noncomputable def divisionPhaseTangentError (χ : MulChar (ZMod 97) ℂ)
    (w e : Weights 8 16 4) (a : Token) (b : Fin 96) : ℝ :=
  let d := divisionDenominator b
  let p := softmaxValue (logits w a d)
  ∑ q : Token, p q * logitRightTangentError w e a d q *
    ‖χ (q.val : ZMod 97) - divisionFeature χ w a b‖

theorem norm_divisionPhaseRightTangent_sub_le (χ : MulChar (ZMod 97) ℂ)
    (w u v e : Weights 8 16 4) (h : ∀ i, |u i - v i| ≤ e i) (a : Token) (b : Fin 96) :
    ‖divisionPhaseRightTangent χ w u a b - divisionPhaseRightTangent χ w v a b‖ ≤
      divisionPhaseTangentError χ w e a b := by
  let d := divisionDenominator b
  let p := softmaxValue (logits w a d)
  let X := divisionFeature χ w a b
  let C (q : Token) := χ (q.val : ZMod 97) - X
  let U := logitRightTangent w u a d
  let V := logitRightTangent w v a d
  change ‖(∑ q, (p q * U q) • C q) - ∑ q, (p q * V q) • C q‖ ≤
    ∑ q, p q * logitRightTangentError w e a d q * ‖C q‖
  rw [← sum_sub_distrib]
  refine (norm_sum_le _ _).trans (sum_le_sum fun q _ => ?_)
  have hp : 0 ≤ p q := div_nonneg (Real.exp_nonneg _) (sum_exp_pos (logits w a d) q).le
  rw [← sub_smul, ← mul_sub, norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg hp]
  exact mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (abs_logitRightTangent_sub_le w u v e h a d q) hp) (norm_nonneg _)

/-- Radius for the right slope of the correct-minus-competitor contrast. -/
noncomputable def divisionGapTangentError (w e : Weights 8 16 4)
    (cell : Token × Fin 96) (q : Token) : ℝ :=
  let d := divisionDenominator cell.2
  let y := division97Label cell.1 d
  logitGapRightTangentError w e cell.1 d y q

theorem abs_divisionCorrectLogitGapTangent_sub_le (w u v e : Weights 8 16 4)
    (h : ∀ i, |u i - v i| ≤ e i) (cell : Token × Fin 96) (q : Token) :
    |divisionCorrectLogitGapTangent w u cell q - divisionCorrectLogitGapTangent w v cell q| ≤
      divisionGapTangentError w e cell q :=
  abs_logitGapRightTangent_sub_le w u v e h cell.1 (divisionDenominator cell.2)
    (division97Label cell.1 (divisionDenominator cell.2)) q

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  hasDerivWithinAt_divisionFeature_right χ (w := fun _ => w) (u := fun _ => 0) (t := 0)
    (fun i => hasDerivWithinAt_const _ _ (w i)) 0 1

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  norm_divisionPhaseRightTangent_sub_le χ w w w (fun _ => 0)
    (fun _ => by simp only [sub_self, abs_zero, le_rfl]) 0 1

example (w : Weights 8 16 4) :=
  abs_divisionCorrectLogitGapTangent_sub_le w w w (fun _ => 0)
    (fun _ => by simp only [sub_self, abs_zero, le_rfl]) (0, 1) 0

end Transformer.Rotate90.CapriMicro
