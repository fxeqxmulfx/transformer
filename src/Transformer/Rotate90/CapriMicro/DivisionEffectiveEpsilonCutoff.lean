module

public import Transformer.Rotate90.CapriMicro.EffectiveEpsilonBounds
public import Transformer.Rotate90.CapriMicro.DivisionLargeRateRecovery
public import Transformer.Rotate90.CapriMicro.DivisionTrainingLogitGap
public import Transformer.Rotate90.CapriMicro.DivisionRecoveryLogitGap

/-!
# Effective RMS epsilon cutoffs for the division certificates

Source: `review/flat_spectrum.md`, *An upper cutoff on the effective RMS
epsilon*. The training budget and each nonzero-label signed comparison
require quantitative logit contrasts. Combining those requirements
with the forward norm bound constrains the positive epsilon on the ray.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Landscape.Neural

private theorem divisionTrainingLogitGap_upper (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (w : Weights 8 16 4) (cell : Token × Fin 96) {L : ℝ}
    (hL : ∀ q, |CapriNorm.logits w cell.1 (divisionDenominator cell.2) q| ≤ L) :
    divisionTrainingLogitGap χ w cell ≤ Real.log 97 + 2 * L := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let d := divisionPhaseLossWeight χ (division97Label cell.1 (divisionDenominator cell.2))
  have hsum : ∑ q, d q = 97 := divisionPhaseLossWeight_sum χ hχ _
  have hZ : ∑ q, Real.exp (z q) ≤ 97 * Real.exp L := by
    calc
      _ ≤ ∑ _ : Token, Real.exp L :=
        sum_le_sum fun q _ => Real.exp_le_exp.mpr (le_trans (le_abs_self _) (hL q))
      _ = _ := by simp [nsmul_eq_mul]
  have hlog := Real.log_le_log (sum_exp_pos z 0) hZ
  rw [Real.log_mul (by norm_num) (Real.exp_ne_zero _), Real.log_exp] at hlog
  have hweighted : -L ≤ (∑ q, d q * z q) / 97 := by
    apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 97)).mpr
    calc
      -L * 97 = ∑ q, d q * -L := by rw [← sum_mul, hsum, mul_comm]
      _ ≤ _ := sum_le_sum fun q _ => mul_le_mul_of_nonneg_left
        ((neg_le_neg (hL q)).trans (neg_abs_le _)) (divisionPhaseLossWeight_nonneg χ _ q)
  change Real.log (∑ q, Real.exp (z q)) - (∑ q, d q * z q) / 97 ≤ _
  linarith only [hlog, hweighted]

/-- The unit squared error on the observed phase code bounds effective
RMS epsilon using any nonempty subset of observed nonzero answers. -/
theorem division_effective_epsilon_le_of_training_budget (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (w : Weights 8 16 4) {eps : ℝ} (heps : 0 < eps)
    (observed rows : Finset (Token × Fin 96)) (hsub : rows ⊆ observed)
    (hne : rows.Nonempty)
    (hlabel : ∀ cell ∈ rows, division97Label cell.1 (divisionDenominator cell.2) ≠ 0)
    (hbudget : let X := divisionFeatureOfLogits χ (divisionLogitTable eps w)
      ∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2 ≤ 1) :
    eps * Real.log (rows.card : ℝ) ≤ 4 * capriLogitBoundCoefficient w := by
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  let L := capriLogitBoundCoefficient w / eps
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  have ht : divisionLogitTable eps w = fun a b => CapriNorm.logits v a (divisionDenominator b) := by
    funext a b
    exact congrFun (congrFun hz a) (divisionDenominator b)
  rw [ht, divisionFeatureOfLogits_native] at hbudget
  have hL (cell : Token × Fin 96) (q : Token) :
      |CapriNorm.logits v cell.1 (divisionDenominator cell.2) q| ≤ L := by
    rw [← hz]
    exact abs_capriLogits_le_div_epsilon heps w _ _ _
  have hcard : 0 < (rows.card : ℝ) := by exact_mod_cast hne.card_pos
  have hmean := division_training_mean_logit_gap χ hχ v observed rows hsub hne hlabel hbudget
  have hu : (∑ cell ∈ rows, divisionTrainingLogitGap χ v cell) / rows.card ≤ Real.log 97 + 2 * L := by
    apply (div_le_iff₀ hcard).mpr
    calc
      _ ≤ ∑ _ ∈ rows, (Real.log 97 + 2 * L) :=
        sum_le_sum (s := rows) fun cell _ => divisionTrainingLogitGap_upper χ hχ v cell (hL cell)
      _ = _ := by simp only [sum_const, nsmul_eq_mul, mul_comm]
  rw [Real.log_mul (by norm_num) hcard.ne', Real.log_pow, Nat.cast_ofNat] at hmean
  have hlog : Real.log (rows.card : ℝ) ≤ 4 * L := by linarith only [hmean, hu]
  rw [show 4 * L = 4 * capriLogitBoundCoefficient w / eps by simp [L, mul_div_assoc]] at hlog
  simpa only [mul_comm eps] using (le_div_iff₀ heps).mp hlog

/-- One held-out nonzero signed comparison region already requires a
strict upper cutoff on effective RMS epsilon. -/
theorem division_effective_epsilon_lt_of_affineRecovery (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) {eps : ℝ} (heps : 0 < eps)
    (observed : Finset (Token × Fin 96))
    (hrec : HasDivisionAffineLogitRecovery χ observed (divisionLogitTable eps w))
    (cell : Token × Fin 96) (hcell : cell ∉ observed)
    (hc : division97Label cell.1 (divisionDenominator cell.2) ≠ 0) :
    5 * eps < capriLogitBoundCoefficient w := by
  let v : Weights 8 16 4 := fun i => Real.sqrt (CapriMini.epsilon / eps) * w i
  let L := capriLogitBoundCoefficient w / eps
  let z := CapriNorm.logits v cell.1 (divisionDenominator cell.2)
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  let d := divisionPhaseCompetitionWeight χ correct
  have hz : capriLogits eps w = CapriNorm.logits v := capriLogits_eq_native_scale heps w
  have ht : divisionLogitTable eps w = fun a b => CapriNorm.logits v a (divisionDenominator b) := by
    funext a b
    exact congrFun (congrFun hz a) (divisionDenominator b)
  rw [ht] at hrec
  have hL (q : Token) : |z q| ≤ L := by
    change |CapriNorm.logits v cell.1 (divisionDenominator cell.2) q| ≤ L
    rw [← hz]
    exact abs_capriLogits_le_div_epsilon heps w _ _ _
  have hlower := division_recovery_phase_weighted_logit_gap χ hχ hfive observed v hrec cell hcell hc
  have hupper : (∑ q, d q * (z correct - z q)) / 96 ≤ 2 * L := by
    apply (div_le_iff₀ (by norm_num : (0 : ℝ) < 96)).mpr
    calc
      _ ≤ ∑ q, d q * (2 * L) := by
        apply sum_le_sum
        intro q _
        apply mul_le_mul_of_nonneg_left _ (divisionPhaseCompetitionWeight_nonneg χ correct q)
        linarith only [(le_abs_self _).trans (hL correct), (neg_le_neg (hL q)).trans (neg_abs_le _)]
      _ = _ := by rw [← sum_mul, divisionPhaseCompetitionWeight_sum χ hχ correct, mul_comm]
  have hfive' : 5 < L := by
    change 10 < (∑ q, d q * (z correct - z q)) / 96 at hlower
    linarith only [hlower, hupper]
  exact (lt_div_iff₀ heps).mp hfive'

end Transformer.Rotate90.CapriMicro
