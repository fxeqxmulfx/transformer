module

public import Transformer.Rotate90.CapriMicro.RowRightTangent
public import Transformer.Rotate90.CapriMicro.DivisionSeed17Loss
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# A signed loss estimate along the native AdamW ray

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The retained state and one scheduled minibatch give an affine ray as
the continuation rate varies. The native forward right tangent gives
the rate of change of squared row losses on this ray. A uniform upper
bound on that right derivative controls the loss over a whole interval,
including crossing ReLU boundaries.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open CapriMini (softmaxValue)
open Landscape.Neural (crossEntropy sum_exp_pos)
open scoped Topology

/-- The actual velocity with respect to learning rate of the first
positive update after a specified frozen wait. -/
noncomputable def divisionAdamWFrozenVelocity (wait : ℕ) : Weights 8 16 4 := fun i =>
  -((divisionAdamWFrozenState 0).weights i / 100 +
    divisionAdamWDirection (divisionAdamWFrozenState wait) (divisionAdamWFrozenSample wait).2 i)

private theorem hasDerivAt_frozenJump (wait : ℕ) (p : ℝ) (i : Coordinate 8 16 4) :
    HasDerivAt (fun t => divisionAdamWFrozenJump wait t i) (divisionAdamWFrozenVelocity wait i) p := by
  have h := (hasDerivAt_const p ((divisionAdamWFrozenState 0).weights i)).fun_sub
    ((hasDerivAt_id p).mul_const ((divisionAdamWFrozenState 0).weights i / 100 +
      divisionAdamWDirection (divisionAdamWFrozenState wait) (divisionAdamWFrozenSample wait).2 i))
  simpa only [divisionAdamWFrozenJump, divisionAdamWFrozenVelocity, id_eq, one_mul, zero_sub] using h

private theorem hasDerivWithinAt_crossEntropy_logits {V : Type*} [Fintype V]
    {z : ℝ → V → ℝ} {dz : V → ℝ} {s : Set ℝ} {p : ℝ}
    (hz : ∀ q, HasDerivWithinAt (fun t => z t q) (dz q) s p) (y : V) :
    HasDerivWithinAt (fun t => crossEntropy (z t) y)
      ((∑ q, softmaxValue (z p) q * dz q) - dz y) s p := by
  have hsum : HasDerivWithinAt (fun t => ∑ q, Real.exp (z t q))
      (∑ q, Real.exp (z p q) * dz q) s p :=
    HasDerivWithinAt.fun_sum fun q _ => (hz q).exp
  refine ((hsum.log (sum_exp_pos (z p) y).ne').sub (hz y)).congr_deriv ?_
  simp only [softmaxValue, Finset.sum_div, div_mul_eq_mul_div]

/-- Right derivative of the native row loss along the ray of learning rates. -/
noncomputable def divisionFrozenRowRightSlope (wait : ℕ) (rate : ℝ) (a : Token) (b : Fin 96) : ℝ :=
  let w := divisionAdamWFrozenJump wait rate
  let d := divisionDenominator b
  let dz := CapriNorm.logitRightTangent w (divisionAdamWFrozenVelocity wait) a d
  (∑ q, softmaxValue (CapriNorm.logits w a d) q * dz q) - dz (division97Label a d)

/-- Exact rate of change of one row loss, including activation ties. -/
theorem hasDerivWithinAt_divisionFrozenRowLoss (wait : ℕ) (rate : ℝ) (a : Token) (b : Fin 96) :
    HasDerivWithinAt (fun t => divisionRowLoss (divisionAdamWFrozenJump wait t) a b)
      (divisionFrozenRowRightSlope wait rate a b) (Ioi rate) rate :=
  hasDerivWithinAt_crossEntropy_logits (fun q => CapriNorm.hasDerivWithinAt_logits_right
    (fun i => (hasDerivAt_frozenJump wait rate i).hasDerivWithinAt) a (divisionDenominator b) q) _

/-- Right derivative of the full squared row-loss sum at the indicated rate. -/
noncomputable def divisionFrozenSquaredRightSlope (wait : ℕ) (rate : ℝ) : ℝ :=
  ∑ cell : Token × Fin 96,
    2 * divisionRowLoss (divisionAdamWFrozenJump wait rate) cell.1 cell.2 *
      divisionFrozenRowRightSlope wait rate cell.1 cell.2

private theorem hasDerivWithinAt_sum_sq {I : Type*} [Fintype I] {f : ℝ → I → ℝ} {d : I → ℝ}
    {s : Set ℝ} {p : ℝ} (h : ∀ i, HasDerivWithinAt (fun t => f t i) (d i) s p) :
    HasDerivWithinAt (fun t => ∑ i, f t i ^ 2) (∑ i, 2 * f p i * d i) s p := by
  refine (HasDerivWithinAt.fun_sum fun i _ => (h i).pow 2).congr_deriv ?_
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem hasDerivWithinAt_divisionFrozenSquaredLoss (wait : ℕ) (rate : ℝ) :
    HasDerivWithinAt (fun t => divisionTotalSquaredRowLoss (divisionAdamWFrozenJump wait t))
      (divisionFrozenSquaredRightSlope wait rate) (Ioi rate) rate :=
  hasDerivWithinAt_sum_sq fun cell : Token × Fin 96 =>
    hasDerivWithinAt_divisionFrozenRowLoss wait rate cell.1 cell.2

private theorem continuous_frozenSquaredLoss (wait : ℕ) :
    Continuous fun t => divisionTotalSquaredRowLoss (divisionAdamWFrozenJump wait t) := by
  have hw : Continuous (divisionAdamWFrozenJump wait) :=
    continuous_pi fun i => continuous_iff_continuousAt.mpr fun t =>
      (hasDerivAt_frozenJump wait t i).continuousAt
  have hrow (a : Token) (b : Fin 96) :
      Continuous fun t => divisionRowLoss (divisionAdamWFrozenJump wait t) a b := by
    let z := fun t => CapriNorm.logits (divisionAdamWFrozenJump wait t) a (divisionDenominator b)
    let y := division97Label a (divisionDenominator b)
    have hz (q : Token) : Continuous fun t => z t q :=
      (CapriNorm.continuous_logits a (divisionDenominator b) q).comp hw
    have hsum : Continuous fun t => ∑ q, Real.exp (z t q) :=
      continuous_finsetSum _ fun q _ => Real.continuous_exp.comp (hz q)
    exact (hsum.log (fun t => (sum_exp_pos (z t) y).ne')).sub (hz y)
  exact continuous_finsetSum _ fun cell _ => (hrow cell.1 cell.2).pow 2

/-- A signed upper bound on the right derivative controls the finite
loss change across the entire rate interval, with ReLU crossings allowed. -/
theorem divisionFrozenSquaredLoss_le_of_rightSlope (wait : ℕ) {stop decrease : ℝ}
    (hstop : 0 ≤ stop)
    (hslope : ∀ t ∈ Ico 0 stop, divisionFrozenSquaredRightSlope wait t ≤ -decrease) :
    divisionTotalSquaredRowLoss (divisionAdamWFrozenJump wait stop) ≤
      divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights - decrease * stop := by
  let F := fun t => divisionTotalSquaredRowLoss (divisionAdamWFrozenJump wait t)
  let B := fun t => F 0 - decrease * t
  have hwzero : divisionAdamWFrozenJump wait 0 = (divisionAdamWFrozenState 0).weights := by
    funext i
    simp only [divisionAdamWFrozenJump, zero_mul, sub_zero]
  have hstart : F 0 = divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights :=
    congrArg divisionTotalSquaredRowLoss hwzero
  have hB (t : ℝ) : HasDerivAt B (-decrease) t := by
    simpa only [B, mul_one, zero_sub, id_eq] using
      (hasDerivAt_const t (F 0)).fun_sub ((hasDerivAt_id t).const_mul decrease)
  have ha : F 0 ≤ B 0 := by
    change F 0 ≤ F 0 - decrease * 0
    simpa only [mul_zero, sub_zero] using (le_rfl : F 0 ≤ F 0)
  have hcmp : F stop ≤ B stop := image_le_of_deriv_right_le_deriv_boundary (B := B)
    (a := 0) (b := stop)
    (continuous_frozenSquaredLoss wait).continuousOn
    (fun t _ => hasDerivWithinAt_Ioi_iff_Ici.mp (hasDerivWithinAt_divisionFrozenSquaredLoss wait t))
    ha
    (continuous_iff_continuousAt.mpr fun t => (hB t).continuousAt).continuousOn
    (fun t _ => (hB t).hasDerivWithinAt) hslope ⟨hstop, le_rfl⟩
  simpa only [B, hstart] using hcmp

/-- A signed progress estimate on the actual first-step ray is sufficient
when its guaranteed decrease crosses the seed-17 squared-loss threshold. -/
theorem division_adamW_limit_of_immediate_rightSlope {stop decrease : ℝ} (hstop : 0 < stop)
    (hslope : ∀ t ∈ Ico 0 stop, divisionFrozenSquaredRightSlope 0 t ≤ -decrease)
    (hcross : divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights - decrease * stop <
      1 / 1536) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      rate 0 = stop ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ :=
  division_adamW_limit_of_immediate_total_rowLoss hstop
    ((divisionFrozenSquaredLoss_le_of_rightSlope 0 hstop.le hslope).trans_lt hcross)

example := divisionFrozenSquaredLoss_le_of_rightSlope 0 (stop := 0) (decrease := 1) le_rfl
  (fun _ ht => (not_lt_of_ge ht.1 ht.2).elim)

example (h : ∀ t ∈ Ico 0 1, divisionFrozenSquaredRightSlope 0 t ≤ -1)
    (hc : divisionTotalSquaredRowLoss (divisionAdamWFrozenState 0).weights - 1 * 1 < 1 / 1536) :=
  division_adamW_limit_of_immediate_rightSlope (stop := 1) (decrease := 1) (by norm_num) h hc

end Transformer.Rotate90.CapriMicro
