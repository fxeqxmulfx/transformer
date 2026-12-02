module

public import Transformer.Rotate90.CapriMicro.RateLogitExpansion
public import Transformer.Rotate90.CapriMicro.DivisionLossRightTangent
public import Transformer.Rotate90.CapriMicro.DivisionLossDrift
public import Transformer.Homogenized.Section6_CenteredExponentialBounds

/-!
# A finite upper bound on one row's loss along the AdamW rate ray

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The loss moves only with the logit differences against the correct class.
Their errors are weighted by probabilities at the base state, so the
correct class contributes no remainder even when its probability is high.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)
open CapriNorm CapriNorm.RateExpansion

theorem divisionAdamWFrozenJump_eq_affine (wait : ℕ) (rate : ℝ) :
    divisionAdamWFrozenJump wait rate =
      affineWeights (divisionAdamWFrozenState 0).weights (divisionAdamWFrozenVelocity wait) rate := by
  funext i
  simp only [affineWeights, divisionAdamWFrozenJump, divisionAdamWFrozenVelocity, mul_neg, sub_eq_add_neg]

/-- Expand a score relative to the correct class. Its own relative score
is identically zero, so it carries no quadratic error. -/
noncomputable def divisionFrozenGapExpansion (wait : ℕ) (stop : ℝ) (a : Token) (b : Fin 96)
    (q : Token) : RateExpansion :=
  let d := divisionDenominator b
  let y := division97Label a d
  let Z := rateLogit stop (divisionAdamWFrozenState 0).weights (divisionAdamWFrozenVelocity wait) a d
  if q = y then affine 0 0 else RateExpansion.add (Z q) (scale (-1) (Z y))

theorem divisionFrozenGapExpansion_contains (wait : ℕ) {stop t : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop)
    (a : Token) (b : Fin 96) (q : Token) :
    let d := divisionDenominator b
    let z := logits (divisionAdamWFrozenJump wait t) a d
    (divisionFrozenGapExpansion wait stop a b q).Contains t (z q - z (division97Label a d)) := by
  simp only [divisionFrozenGapExpansion]
  rw [divisionAdamWFrozenJump_eq_affine]
  split_ifs with hq
  · rw [hq, sub_self]
    simpa only [mul_zero, add_zero] using contains_affine 0 0 t
  · simpa only [neg_one_mul, sub_eq_add_neg] using contains_add
      (rateLogit_contains ht hle _ _ a (divisionDenominator b) q)
      (contains_scale (-1) (rateLogit_contains ht hle _ _ a (divisionDenominator b)
        (division97Label a (divisionDenominator b))))

theorem divisionAdamWFrozenJump_zero (wait : ℕ) :
    divisionAdamWFrozenJump wait 0 = (divisionAdamWFrozenState 0).weights := by
  funext i
  simp only [divisionAdamWFrozenJump, zero_mul, sub_zero]

theorem divisionFrozenGapExpansion_slope (wait : ℕ) {stop : ℝ} (hstop : 0 < stop)
    (a : Token) (b : Fin 96) (q : Token) :
    let d := divisionDenominator b
    let dz := logitRightTangent (divisionAdamWFrozenState 0).weights (divisionAdamWFrozenVelocity wait) a d
    (divisionFrozenGapExpansion wait stop a b q).slope = dz q - dz (division97Label a d) := by
  simp only [divisionFrozenGapExpansion]
  split_ifs with hq
  · simp only [affine, hq, sub_self]
  · simp only [RateExpansion.add, scale, rateLogit_slope hstop, neg_one_mul, sub_eq_add_neg]

/-- The remainder in the relative exponential once its linear term is kept. -/
noncomputable def exponentialChangeError (stop : ℝ) (g : RateExpansion) : ℝ :=
  g.error + drift stop g ^ 2 * Real.exp (stop * drift stop g)

theorem abs_exponentialChange_error_of_contains {stop t u : ℝ} {g : RateExpansion}
    (ht : 0 ≤ t) (hle : t ≤ stop) (hg : g.Contains t u) :
    |Real.exp (u - g.value) - (1 + t * g.slope)| ≤ t ^ 2 * exponentialChangeError stop g := by
  let d := u - g.value
  have hD : 0 ≤ drift stop g := add_nonneg (abs_nonneg _) (mul_nonneg (ht.trans hle) hg.1)
  have hchange : |d| ≤ t * drift stop g := abs_change_le ht hle hg
  have hexp : Real.exp |d| ≤ Real.exp (stop * drift stop g) :=
    Real.exp_le_exp.mpr (hchange.trans (mul_le_mul_of_nonneg_right hle hD))
  have hsq := pow_le_pow_left₀ (abs_nonneg _) hchange 2
  rw [sq_abs] at hsq
  have hrem := mul_le_mul hsq hexp (Real.exp_nonneg _) (sq_nonneg _)
  have hupper := (Homogenized.abs_exp_sub_one_sub_le d).trans hrem
  have hlin : |1 + d - (1 + t * g.slope)| ≤ t ^ 2 * g.error := by
    rw [show 1 + d - (1 + t * g.slope) = u - (g.value + t * g.slope) by dsimp [d]; ring]
    exact hg.2
  rw [← sub_add_eq_sub_sub] at hupper
  change |Real.exp d - (1 + t * g.slope)| ≤ _
  refine (abs_sub_le _ (1 + d) _).trans ((add_le_add hupper hlin).trans_eq ?_)
  unfold exponentialChangeError
  ring

theorem exponentialChange_le_of_contains {stop t u : ℝ} {g : RateExpansion}
    (ht : 0 ≤ t) (hle : t ≤ stop) (hg : g.Contains t u) :
    Real.exp (u - g.value) ≤ 1 + t * g.slope + t ^ 2 * exponentialChangeError stop g := by
  have hh := (le_abs_self _).trans (abs_exponentialChange_error_of_contains ht hle hg)
  linarith only [hh]

/-- Initial probabilities weight the quadratic remainders of the relative scores. -/
noncomputable def divisionFrozenRowRateError (wait : ℕ) (stop : ℝ) (a : Token) (b : Fin 96) : ℝ :=
  ∑ q, softmaxValue (logits (divisionAdamWFrozenState 0).weights a (divisionDenominator b)) q *
    exponentialChangeError stop (divisionFrozenGapExpansion wait stop a b q)

theorem divisionFrozenRowRateError_nonneg (wait : ℕ) {stop : ℝ} (hstop : 0 ≤ stop)
    (a : Token) (b : Fin 96) : 0 ≤ divisionFrozenRowRateError wait stop a b := by
  apply Finset.sum_nonneg
  intro q _
  have h := divisionFrozenGapExpansion_contains wait le_rfl hstop a b q
  exact mul_nonneg (by unfold softmaxValue; positivity)
    (add_nonneg h.1 (mul_nonneg (sq_nonneg _) (Real.exp_nonneg _)))

/-- A row loss at rate `t` is bounded by its value and true right slope
at zero plus the explicit quadratic term. -/
theorem divisionFrozenRowLoss_le_rateExpansion (wait : ℕ) {stop t : ℝ}
    (hstop : 0 < stop) (ht : 0 ≤ t) (hle : t ≤ stop) (a : Token) (b : Fin 96) :
    divisionRowLoss (divisionAdamWFrozenJump wait t) a b ≤
      divisionRowLoss (divisionAdamWFrozenState 0).weights a b +
        t * divisionFrozenRowRightSlope wait 0 a b + t ^ 2 * divisionFrozenRowRateError wait stop a b := by
  let before := (divisionAdamWFrozenState 0).weights
  let after := divisionAdamWFrozenJump wait t
  let d := divisionDenominator b
  let y := division97Label a d
  let p := softmaxValue (logits before a d)
  let g := divisionFrozenGapExpansion wait stop a b
  let dz := logitRightTangent before (divisionAdamWFrozenVelocity wait) a d
  have hp (q : Token) : 0 ≤ p q := by unfold p softmaxValue; positivity
  have hp₁ : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← Finset.sum_div, div_self (sum_exp_pos (logits before a d) y).ne']
  have hslope : ∑ q, p q * (g q).slope = divisionFrozenRowRightSlope wait 0 a b := by
    simp_rw [g, divisionFrozenGapExpansion_slope wait hstop a b, mul_sub, Finset.sum_sub_distrib,
      ← Finset.sum_mul, hp₁, one_mul]
    simp only [divisionFrozenRowRightSlope, divisionAdamWFrozenJump_zero]
    rfl
  have hq (q : Token) :
      Real.exp ((logits after a d q - logits after a d y) -
        (logits before a d q - logits before a d y)) ≤
        1 + t * (g q).slope + t ^ 2 * exponentialChangeError stop (g q) := by
    have hv := value_eq_of_contains_zero (divisionFrozenGapExpansion_contains wait le_rfl hstop.le a b q)
    rw [divisionAdamWFrozenJump_zero] at hv
    simpa only [← hv] using exponentialChange_le_of_contains ht hle
      (divisionFrozenGapExpansion_contains wait ht hle a b q)
  have hs := Finset.sum_le_sum (s := (Finset.univ : Finset Token)) fun q _ =>
    mul_le_mul_of_nonneg_left (hq q) (hp q)
  change divisionLossChangeFactor before after a b ≤ _ at hs
  simp only [mul_add, mul_one, Finset.sum_add_distrib, mul_left_comm (p _) t,
    mul_left_comm (p _) (t ^ 2), ← Finset.mul_sum, hp₁, hslope] at hs
  have hl := divisionRowLoss_sub_le_changeFactor_sub_one before after a b
  change divisionRowLoss after a b ≤
    divisionRowLoss before a b + t * divisionFrozenRowRightSlope wait 0 a b +
      t ^ 2 * divisionFrozenRowRateError wait stop a b
  exact le_of_sub_nonneg (by
    change 0 ≤ _ + _ + t ^ 2 * (∑ q, p q * exponentialChangeError stop (g q)) - _
    linarith only [hl, hs])

example (a : Token) (b : Fin 96) := divisionFrozenRowLoss_le_rateExpansion 0
  (stop := 1 / 10) (t := 1 / 20) (by norm_num) (by norm_num) (by norm_num) a b

end Transformer.Rotate90.CapriMicro
