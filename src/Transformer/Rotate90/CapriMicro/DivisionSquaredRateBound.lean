module

public import Transformer.Rotate90.CapriMicro.DivisionRowRateBound

/-!
# An explicit finite-step AdamW loss estimate

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The squared-loss estimate uses the value and right derivative at zero
and the propagated quadratic remainder. Substituting the chosen trial
rate gives a sufficient scalar criterion for the strict continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open Landscape.Neural (crossEntropy_nonneg)
open scoped Topology

/-- The quadratic coefficient for the whole table up to rate `stop`.
Low-loss rows weight both the exact linear term and the row-loss remainder
where these are multiplied by the initial loss. -/
noncomputable def divisionFrozenSquaredRateError (wait : ℕ) (stop : ℝ) : ℝ :=
  ∑ cell : Token × Fin 96,
    let L := divisionRowLoss (divisionAdamWFrozenState 0).weights cell.1 cell.2
    let d := divisionFrozenRowRightSlope wait 0 cell.1 cell.2
    let E := divisionFrozenRowRateError wait stop cell.1 cell.2
    2 * L * E + (|d| + stop * E) ^ 2

private theorem sq_le_of_quadratic_bound {loss base slope error stop t : ℝ}
    (ht : 0 ≤ t) (hle : t ≤ stop) (hloss : 0 ≤ loss) (herr : 0 ≤ error)
    (h : loss ≤ base + t * slope + t ^ 2 * error) :
    loss ^ 2 ≤ base ^ 2 + t * (2 * base * slope) +
      t ^ 2 * (2 * base * error + (|slope| + stop * error) ^ 2) := by
  have habs : |t * slope + t ^ 2 * error| ≤ t * (|slope| + stop * error) := by
    have hh := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hle herr) ht
    refine (abs_add_le ..).trans ?_
    rw [abs_mul t, abs_of_nonneg ht, abs_of_nonneg (mul_nonneg (sq_nonneg t) herr)]
    nlinarith only [hh]
  have hs := pow_le_pow_left₀ (abs_nonneg _) habs 2
  rw [sq_abs] at hs
  exact (pow_le_pow_left₀ hloss h 2).trans (by nlinarith only [hs])

/-- Bound the native squared loss using data at the ray's base and the
explicit remainder on its chosen rate interval. The linear coefficient
is exactly the right derivative, including at activation ties. -/
theorem divisionFrozenSquaredLoss_le_rateExpansion (wait : ℕ) {stop t : ℝ}
    (hstop : 0 < stop) (ht : 0 ≤ t) (hle : t ≤ stop) :
    divisionTotalSquaredRowLoss (divisionAdamWFrozenJump wait t) ≤
      divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights +
        t * divisionFrozenSquaredRightSlope wait 0 + t ^ 2 * divisionFrozenSquaredRateError wait stop := by
  have hrow (cell : Token × Fin 96) :=
    sq_le_of_quadratic_bound ht hle (crossEntropy_nonneg _ _)
      (divisionFrozenRowRateError_nonneg wait hstop.le cell.1 cell.2)
      (divisionFrozenRowLoss_le_rateExpansion wait hstop ht hle cell.1 cell.2)
  have hz : divisionAdamWFrozenJump wait 0 = (divisionAdamWFrozenState 0).weights := by
    funext i
    simp only [divisionAdamWFrozenJump, zero_mul, sub_zero]
  unfold divisionTotalSquaredRowLoss divisionFrozenSquaredRightSlope divisionFrozenSquaredRateError
  rw [hz]
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun cell _ => hrow cell

/-- The scalar inequality implies a positive continuation from the
unchanged seed-17 state, with the first rate fixed to the trial rate. -/
theorem division_adamW_limit_of_immediate_rateExpansion {stop : ℝ} (hstop : 0 < stop)
    (hcross : divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights +
      stop * divisionFrozenSquaredRightSlope 0 0 + stop ^ 2 * divisionFrozenSquaredRateError 0 stop <
        1 / 1536) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      rate 0 = stop ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ :=
  division_adamW_limit_of_immediate_total_rowLoss hstop
    ((divisionFrozenSquaredLoss_le_rateExpansion 0 hstop hstop.le le_rfl).trans_lt hcross)

example := divisionFrozenSquaredLoss_le_rateExpansion 0 (stop := 1 / 10) (t := 1 / 20)
  (by norm_num) (by norm_num) (by norm_num)

example (h : divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights +
    (1 / 10) * divisionFrozenSquaredRightSlope 0 0 +
      (1 / 10) ^ 2 * divisionFrozenSquaredRateError 0 (1 / 10) < 1 / 1536) :=
  division_adamW_limit_of_immediate_rateExpansion (by norm_num) h

end Transformer.Rotate90.CapriMicro
