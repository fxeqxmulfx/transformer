module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDRecoveryTail

/-!
# The exact exponential rate of the recovery tail

One slowest class gives a lower bound that matches the finite union
bound at the scale of the t-th root. The rate applies to every
nonempty prime sample, including cutoffs that miss a class entirely.
-/

@[expose] public section

open Filter Finset MeasureTheory
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local instance : Fact (Nat.Prime 97) := ⟨by decide⟩
attribute [local instance] primeNumeratorMeasurableSpace97

/-- The largest one-step miss probability across all quotient classes. -/
noncomputable def primeDivisionRecoveryExponent97 (p : Units97 → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun q => 1 - primeDivisionSingleHit97 (p q)

/-- The exact lower rate and the union upper bound differ by at most a factor of 96. -/
theorem measureReal_primeDivisionSGD97RecoveryFailure_bounds {x : ℝ} (hx : 2 ≤ x)
    (b : Units97) (t : ℕ) :
    let r := primeDivisionRecoveryExponent97 (fun q => primeDivisionFrequency97 b q x)
    let probability := (primeDivisionSGDMeasure97 96 x).real (primeDivisionSGD97RecoveryFailure b t)
    r ^ t ≤ probability ∧ probability ≤ 96 * r ^ t := by
  dsimp only
  let p (q : Units97) := primeDivisionFrequency97 b q x
  let r := primeDivisionRecoveryExponent97 p
  let μ := primeDivisionSGDMeasure97 96 x
  have hν : IsProbabilityMeasure (primeDivisionBatchMeasure97 96 x) :=
    isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  have hμ : IsProbabilityMeasure μ := by
    change IsProbabilityMeasure (Measure.infinitePi fun _ : ℕ => primeDivisionBatchMeasure97 96 x)
    infer_instance
  have hMiss₀ (q : Units97) : 0 ≤ 1 - primeDivisionSingleHit97 (p q) := by
    have h := (primeDivisionSingleHit97_deficit_bounds (primeDivisionFrequency97_mem_Icc b q hx)).1
    have hr : (95 / 96 : ℝ) ^ 95 ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    dsimp only [p]
    linarith
  obtain ⟨q₀, _, hq₀⟩ := Finset.exists_mem_eq_sup' (s := (Finset.univ : Finset Units97))
    Finset.univ_nonempty (fun q => 1 - primeDivisionSingleHit97 (p q))
  have hrMax (q : Units97) : 1 - primeDivisionSingleHit97 (p q) ≤ r :=
    Finset.le_sup' (f := fun q => 1 - primeDivisionSingleHit97 (p q)) (Finset.mem_univ q)
  change r ^ t ≤ μ.real _ ∧ μ.real _ ≤ 96 * r ^ t
  constructor
  · change r = 1 - primeDivisionSingleHit97 (p q₀) at hq₀
    rw [hq₀, ← measureReal_primeDivisionSGD97MissedClass hx b q₀ t,
      primeDivisionSGD97RecoveryFailure_eq_iUnion]
    refine measureReal_mono ?_ (measure_ne_top _ _)
    intro a ha
    exact Set.mem_iUnion.mpr ⟨q₀, ha⟩
  · calc
      _ ≤ ∑ q : Units97, (1 - primeDivisionSingleHit97 (p q)) ^ t :=
        measureReal_primeDivisionSGD97RecoveryFailure_le hx b t
      _ ≤ ∑ _q : Units97, r ^ t :=
        Finset.sum_le_sum fun q _ => pow_le_pow_left₀ (hMiss₀ q) (hrMax q) t
      _ = _ := by
        simp only [sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
        rw [show (↑(97 - 1 : ℕ) : ℝ) = 96 by norm_num]

/-- Taking t-th roots of the two-sided probability bounds gives the exact exponent. -/
theorem tendsto_rpow_primeDivisionSGD97RecoveryFailure {x : ℝ} (hx : 2 ≤ x) (b : Units97) :
    Tendsto (fun t : ℕ => ((primeDivisionSGDMeasure97 96 x).real
      (primeDivisionSGD97RecoveryFailure b t)) ^ (1 / (t : ℝ))) atTop
      (𝓝 (primeDivisionRecoveryExponent97 (fun q => primeDivisionFrequency97 b q x))) := by
  let r := primeDivisionRecoveryExponent97 (fun q => primeDivisionFrequency97 b q x)
  have hr : 0 ≤ r := by
    have h := (primeDivisionSingleHit97_deficit_bounds
      (primeDivisionFrequency97_mem_Icc b 1 hx)).1
    have hc : (95 / 96 : ℝ) ^ 95 ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    exact (show 0 ≤ 1 - primeDivisionSingleHit97 (primeDivisionFrequency97 b 1 x) by linarith).trans
      (Finset.le_sup' (f := fun q => 1 - primeDivisionSingleHit97 (primeDivisionFrequency97 b q x))
        (Finset.mem_univ (1 : Units97)))
  have hlim : Tendsto (fun t : ℕ => (96 : ℝ) ^ (1 / (t : ℝ)) * r) atTop (𝓝 r) := by
    have h := ((Real.continuousAt_const_rpow (a := (96 : ℝ)) (b := 0) (by norm_num)).tendsto.comp
      (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ))).mul_const r
    simpa only [Real.rpow_zero, one_mul, Function.comp_def] using h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim ?_ ?_
  · filter_upwards [eventually_gt_atTop (0 : ℕ)] with t ht
    have hroot : (r ^ t) ^ (1 / (t : ℝ)) = r := by
      rw [← Real.rpow_natCast r t, ← Real.rpow_mul hr,
        show (t : ℝ) * (1 / (t : ℝ)) = 1 by field_simp [Nat.cast_ne_zero.mpr ht.ne'],
        Real.rpow_one]
    change r ≤ _
    rw [← hroot]
    exact Real.rpow_le_rpow (pow_nonneg hr _) (measureReal_primeDivisionSGD97RecoveryFailure_bounds hx b t).1
      (by positivity)
  · filter_upwards [eventually_gt_atTop (0 : ℕ)] with t ht
    have hroot : (r ^ t) ^ (1 / (t : ℝ)) = r := by
      rw [← Real.rpow_natCast r t, ← Real.rpow_mul hr,
        show (t : ℝ) * (1 / (t : ℝ)) = 1 by field_simp [Nat.cast_ne_zero.mpr ht.ne'],
        Real.rpow_one]
    rw [← hroot, ← Real.mul_rpow (by norm_num : (0 : ℝ) ≤ 96) (pow_nonneg hr _)]
    exact Real.rpow_le_rpow measureReal_nonneg (measureReal_primeDivisionSGD97RecoveryFailure_bounds hx b t).2
      (by positivity)

example := measureReal_primeDivisionSGD97RecoveryFailure_bounds (x := 100) (by norm_num) 1 10
example := tendsto_rpow_primeDivisionSGD97RecoveryFailure (x := 100) (by norm_num) 1

end Transformer.Grokking.FiniteRecovery
