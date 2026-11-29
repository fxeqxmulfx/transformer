module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchConcentration
public import Mathlib.Probability.Moments.Variance

/-!
# One-step mean-square multiplier for prime batches

The readout multiplier in each quotient coordinate is one minus the scaled
empirical frequency. The frequency is a mean of independent indicators.
-/

public section

open Finset MeasureTheory ProbabilityTheory Set

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
attribute [local instance] unitQuotientMeasurableSpace97
local instance : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

/-- The exact mean square of the unit-step error multiplier for a class with probability p. -/
@[expose] noncomputable def primeDivisionBatchSecondMoment97 (m : ℕ) (p : ℝ) : ℝ :=
  (1 - 96 * p) ^ 2 + 96 ^ 2 * p * (1 - p) / m

/-- Independent indicators give the exact bias-squared plus variance formula for
the squared error multiplier of one readout step. -/
theorem integral_sq_primeDivisionBatchMultiplier97_eq {Ω : Type*} [MeasurableSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ] {m : ℕ} (hm : 0 < m)
    (draw : Fin m → Ω → Units97) (hindep : iIndepFun draw μ) (hdraw : ∀ i, Measurable (draw i))
    (q : Units97) (p : ℝ) (hLaw : ∀ i, μ.real {ω | draw i ω = q} = p) :
    (∫ ω, (1 - 96 * primeDivisionBatchFrequency97 (fun i => draw i ω) q) ^ 2 ∂μ) =
      primeDivisionBatchSecondMoment97 m p := by
  let I (i : Fin m) : Ω → ℝ := {ω | draw i ω = q}.indicator 1
  have hI (i : Fin m) : MeasurableSet {ω | draw i ω = q} :=
    (measurableSet_singleton q).preimage (hdraw i)
  have hmeas (i : Fin m) : Measurable (I i) := measurable_const.indicator (hI i)
  have hIeq (i : Fin m) (ω : Ω) : I i ω = if draw i ω = q then 1 else 0 := by
    by_cases h : draw i ω = q <;> simp [I, h]
  have hmLp (i : Fin m) : MemLp (I i) 2 μ := by
    refine MemLp.of_bound (hmeas i).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun ω => ?_)
    rw [hIeq]
    split <;> simp
  have hmean (i : Fin m) : ∫ ω, I i ω ∂μ = p := by
    dsimp only [I]
    rw [integral_indicator_one (hI i), hLaw]
  have hvar (i : Fin m) : variance (I i) μ = p * (1 - p) := by
    rw [variance_eq_sub (hmLp i), show I i ^ 2 = I i by
      funext ω
      rw [Pi.pow_apply, hIeq]
      split <;> simp, hmean]
    ring
  have hInd : iIndepFun I μ := by
    convert hindep.comp (fun _ u => if u = q then (1 : ℝ) else 0)
      (fun _ => measurable_of_countable _) using 1
    funext i ω
    exact hIeq i ω
  let S : Ω → ℝ := ∑ i, I i
  have hS : MemLp S 2 μ := memLp_finsetSum' _ fun i _ => hmLp i
  have hmeanS : ∫ ω, S ω ∂μ = (m : ℝ) * p := by
    dsimp only [S]
    simp only [Finset.sum_apply]
    rw [integral_finsetSum _ (fun i _ => (hmLp i).integrable (by norm_num))]
    simp only [hmean, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hvarS : variance S μ = (m : ℝ) * (p * (1 - p)) := by
    dsimp only [S]
    rw [IndepFun.variance_sum (s := Finset.univ) (fun i _ => hmLp i)
      (fun i _ j _ hij => hInd.indepFun hij)]
    simp only [hvar, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hm₀ : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  let k : ℝ := 96 / m
  have hmult (ω : Ω) : 1 - 96 * primeDivisionBatchFrequency97 (fun i => draw i ω) q = 1 - k * S ω := by
    rw [primeDivisionBatchFrequency97_eq_sum]
    simp only [S, Finset.sum_apply, hIeq, k]
    ring
  have hkLp : MemLp (fun ω => k * S ω) 2 μ := hS.const_mul k
  have hW : MemLp (fun ω => 1 - k * S ω) 2 μ := memLp_const (1 : ℝ) |>.sub hkLp
  have hmeanW : (∫ ω, 1 - k * S ω ∂μ) = 1 - k * ((m : ℝ) * p) := by
    rw [integral_sub (integrable_const _) (hkLp.integrable (by norm_num)),
      integral_const_mul, hmeanS]
    simp
  simp_rw [hmult]
  have h := variance_eq_sub hW
  rw [variance_const_sub hkLp.aestronglyMeasurable, variance_const_mul, hvarS, hmeanW] at h
  simp only [Pi.pow_apply] at h
  rw [primeDivisionBatchSecondMoment97]
  have hcalc : k ^ 2 * ((m : ℝ) * (p * (1 - p))) + (1 - k * ((m : ℝ) * p)) ^ 2 =
      (1 - 96 * p) ^ 2 + 96 ^ 2 * p * (1 - p) / m := by
    dsimp [k]
    field_simp [hm₀]
    ring
  linarith only [h, hcalc]

end Transformer.Grokking.FiniteRecovery
