module

public import Transformer.Rotate90.CapriMicro.ReweightedExpectation

/-!
# The phase expectation along the Capri Micro AdamW ray

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
Reweight the original softmax using exponential changes in the
correct-class contrasts. Its normalizing factor is bounded below by
the original correct probability. The character expectation then
has a controlled quadratic error on the native rate interval.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue softmaxValue_shift)
open Landscape.Neural (sum_exp_pos)
open CapriNorm CapriNorm.RateExpansion

/-- Changing the logits reweights the old probabilities by exponentials
of score changes relative to any fixed reference class. -/
theorem softmaxValue_eq_reweight {I : Type*} [Fintype I] (z z' : I → ℝ) (y q : I) :
    let u j := Real.exp ((z' j - z' y) - (z j - z y))
    softmaxValue z' q = softmaxValue z q * u q / ∑ j, softmaxValue z j * u j := by
  let B := ∑ j, Real.exp (z j - z y)
  let u j := Real.exp ((z' j - z' y) - (z j - z y))
  have hB : 0 < B := sum_exp_pos (fun j => z j - z y) y
  have hp (j : I) : softmaxValue z j * u j = Real.exp (z' j - z' y) / B := by
    rw [← congrFun (softmaxValue_shift z (z y)) j]
    rw [softmaxValue, div_mul_eq_mul_div]
    unfold u
    rw [← Real.exp_add, show z j - z y + ((z' j - z' y) - (z j - z y)) = z' j - z' y by ring]
  change softmaxValue z' q = softmaxValue z q * u q / ∑ j, softmaxValue z j * u j
  simp_rw [hp, ← sum_div, div_div_div_cancel_right₀ hB.ne']
  exact (congrFun (softmaxValue_shift z' (z' y)) q).symm

/-- The character expectation's linear term is the weighted covariance
with the correct-class logit contrast slopes. -/
noncomputable def divisionFrozenPhaseSlope (χ : MulChar (ZMod 97) ℂ) (wait : ℕ)
    (a : Token) (b : Fin 96) : ℂ :=
  let w := (divisionAdamWFrozenState 0).weights
  let den := divisionDenominator b
  let dz := logitRightTangent w (divisionAdamWFrozenVelocity wait) a den
  let y := division97Label a den
  reweightedExpectationSlope (softmaxValue (logits w a den)) (fun q => dz q - dz y)
    (fun q : Token => χ (q.val : ZMod 97))

/-- The explicit error coefficient uses the weighted contrast remainders
and a positive lower bound on the renormalization factor. -/
noncomputable def divisionFrozenPhaseError (χ : MulChar (ZMod 97) ℂ) (wait : ℕ)
    (stop : ℝ) (a : Token) (b : Fin 96) : ℝ :=
  let w := (divisionAdamWFrozenState 0).weights
  let den := divisionDenominator b
  let p := softmaxValue (logits w a den)
  let dz := logitRightTangent w (divisionAdamWFrozenVelocity wait) a den
  let y := division97Label a den
  let e q := exponentialChangeError stop (divisionFrozenGapExpansion wait stop a b q)
  reweightedExpectationError stop (p y) p (fun q => dz q - dz y) e
    (fun q : Token => χ (q.val : ZMod 97))

/-- The phase prediction uses only the state at the continuation
boundary, the retained step direction and its interval of rates. -/
theorem norm_divisionFrozenPhase_error_le (χ : MulChar (ZMod 97) ℂ) (wait : ℕ)
    {stop t : ℝ} (hstop : 0 < stop) (ht : 0 ≤ t) (hle : t ≤ stop) (a : Token) (b : Fin 96) :
    ‖divisionFeature χ (divisionAdamWFrozenJump wait t) a b -
      (divisionFeature χ (divisionAdamWFrozenState 0).weights a b + t • divisionFrozenPhaseSlope χ wait a b)‖ ≤
        t ^ 2 * divisionFrozenPhaseError χ wait stop a b := by
  let w := (divisionAdamWFrozenState 0).weights
  let den := divisionDenominator b
  let y := division97Label a den
  let z := logits w a den
  let z' := logits (divisionAdamWFrozenJump wait t) a den
  let p := softmaxValue z
  let dz := logitRightTangent w (divisionAdamWFrozenVelocity wait) a den
  let d q := dz q - dz y
  let g := divisionFrozenGapExpansion wait stop a b
  let e q := exponentialChangeError stop (g q)
  let u q := Real.exp ((z' q - z' y) - (z q - z y))
  let code (q : Token) := χ (q.val : ZMod 97)
  have hpositive (q : Token) : 0 < p q := div_pos (Real.exp_pos _) (sum_exp_pos z q)
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← sum_div, div_self (sum_exp_pos z y).ne']
  have he (q : Token) : 0 ≤ e q := by
    have hc := divisionFrozenGapExpansion_contains wait ht hle a b q
    exact add_nonneg hc.1 (mul_nonneg (sq_nonneg _) (Real.exp_nonneg _))
  have hu (q : Token) : |u q - (1 + t * d q)| ≤ t ^ 2 * e q := by
    have hv := value_eq_of_contains_zero (divisionFrozenGapExpansion_contains wait le_rfl hstop.le a b q)
    rw [divisionAdamWFrozenJump_zero] at hv
    have hs := divisionFrozenGapExpansion_slope wait hstop a b q
    have heq := abs_exponentialChange_error_of_contains ht hle
      (divisionFrozenGapExpansion_contains wait ht hle a b q)
    simpa only [u, d, e, g, den, y, dz, z, z', w, hv, hs] using heq
  have hfloor : p y ≤ ∑ q, p q * u q := by
    have hm := single_le_sum (s := univ) (f := fun q => p q * u q)
      (fun q _ => mul_nonneg (hpositive q).le (Real.exp_nonneg _)) (mem_univ y)
    simpa only [u, sub_self, Real.exp_zero, mul_one] using hm
  have h := norm_reweightedExpectation_error_le code ht hle (hpositive y)
    (fun q => (hpositive q).le) hsum he hu hfloor
  have hnew : divisionFeature χ (divisionAdamWFrozenJump wait t) a b =
      ∑ q, (p q * u q / ∑ j, p j * u j) • code q := by
    refine sum_congr rfl fun q _ => ?_
    exact congrArg (fun k : ℝ => k • code q) (softmaxValue_eq_reweight z z' y q)
  rw [hnew]
  exact h

theorem divisionFrozenPhaseError_nonneg (χ : MulChar (ZMod 97) ℂ) (wait : ℕ) {stop : ℝ}
    (hstop : 0 < stop) (a : Token) (b : Fin 96) :
    0 ≤ divisionFrozenPhaseError χ wait stop a b := by
  have h := norm_divisionFrozenPhase_error_le χ wait hstop hstop.le le_rfl a b
  exact nonneg_of_mul_nonneg_right ((norm_nonneg _).trans h) (sq_pos_of_pos hstop)

example (χ : MulChar (ZMod 97) ℂ) := norm_divisionFrozenPhase_error_le χ 0
  (stop := 1 / 10) (t := 1 / 20) (by norm_num) (by norm_num) (by norm_num) 0 1

end Transformer.Rotate90.CapriMicro
