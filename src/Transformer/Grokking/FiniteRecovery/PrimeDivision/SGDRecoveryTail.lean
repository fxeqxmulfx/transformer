module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDFiniteRecovery
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SingleHitRate
import Transformer.GRH

/-!
# Exponential tails for exact prime-division SGD recovery

A coordinate that still has an error has missed every single-hit
opportunity so far. The fresh batches make these misses independent
in time. A union bound joins the 96 coordinate estimates.
-/

@[expose] public section

open Filter Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)
local instance : Fact (Nat.Prime 97) := ⟨by decide⟩
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97

/-- The paths on which some exact-label readout has not reached its target at step t. -/
def primeDivisionSGD97RecoveryFailure {x : ℝ} (b : Units97) (t : ℕ) :
    Set (ℕ → Fin 96 → primeUnitNumerators97 x) :=
  {a | ∃ wStar w₀ : Weights97,
    primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀ t ≠ wStar}

/-- The paths on which the class has had no single-hit batch before step t. -/
def primeDivisionSGD97MissedClass {x : ℝ} (b q : Units97) (t : ℕ) :
    Set (ℕ → Fin 96 → primeUnitNumerators97 x) :=
  {a | ∀ n ∈ Finset.range t,
    primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q ≠ 1}

/-- Independence gives the exact probability of missing a particular class. -/
theorem measureReal_primeDivisionSGD97MissedClass {x : ℝ} (hx : 2 ≤ x)
    (b q : Units97) (t : ℕ) :
    (primeDivisionSGDMeasure97 96 x).real (primeDivisionSGD97MissedClass b q t) =
      (1 - primeDivisionSingleHit97 (primeDivisionFrequency97 b q x)) ^ t := by
  classical
  let μ := primeDivisionSGDMeasure97 96 x
  have hν : IsProbabilityMeasure (primeDivisionBatchMeasure97 96 x) :=
    isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  have hμ : IsProbabilityMeasure μ := by
    change IsProbabilityMeasure (Measure.infinitePi fun _ : ℕ => primeDivisionBatchMeasure97 96 x)
    infer_instance
  let K (q : Units97) (n : ℕ) (a : ℕ → Fin 96 → primeUnitNumerators97 x) :=
    primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q
  let miss (q : Units97) (n : ℕ) := K q n ⁻¹' ({1} : Set ℕ)ᶜ
  let S (q : Units97) := ⋂ n ∈ range t, miss q n
  have hK (q : Units97) (n : ℕ) : Measurable (K q n) :=
    (measurable_of_countable
      (fun a : Fin 96 → primeUnitNumerators97 x => primeBatchHits97 (fun i => primeUnitQuotient97 b (a i)) q)).comp
      (measurable_pi_apply n)
  have hMiss (q : Units97) (n : ℕ) : μ.real (miss q n) =
      1 - primeDivisionSingleHit97 (primeDivisionFrequency97 b q x) := by
    let p : Set.Icc (0 : ℝ) 1 :=
      ⟨primeDivisionFrequency97 b q x, primeDivisionFrequency97_mem_Icc b q hx⟩
    have hLaw : HasLaw (K q n) (ProbabilityTheory.binomial 96 p) μ :=
      hasLaw_uniformPrimeSGD97_hits hx b q n
    have hMass : μ (K q n ⁻¹' ({1} : Set ℕ)) = (ProbabilityTheory.binomial 96 p) {1} := by
      rw [← hLaw.map_eq, Measure.map_apply_of_aemeasurable hLaw.aemeasurable (measurableSet_singleton _)]
    have hHit : μ.real (K q n ⁻¹' ({1} : Set ℕ)) =
        primeDivisionSingleHit97 (primeDivisionFrequency97 b q x) := by
      rw [measureReal_def, hMass]
      change (ProbabilityTheory.binomial 96 p).real {1} = _
      rw [ProbabilityTheory.binomial_real_singleton, primeDivisionSingleHit97]
      norm_num [p, Nat.choose_one_right]
    change μ.real (K q n ⁻¹' ({1} : Set ℕ))ᶜ = _
    rw [measureReal_compl ((measurableSet_singleton _).preimage (hK q n)), hHit]
    simp [measureReal_def]
  have hSet : primeDivisionSGD97MissedClass (x := x) b q t = S q := by
    ext a
    simp only [primeDivisionSGD97MissedClass, S, miss, K, Set.mem_ofPred_eq,
      Set.mem_iInter, Set.mem_preimage, Set.mem_compl_iff, Set.mem_singleton_iff]
  rw [hSet]
  change μ.real (S q) = _
  have hInd : iIndepFun (K q) μ := iIndepFun_uniformPrimeSGD97_hits hx b q
  have hp := hInd.measure_inter_preimage_eq_mul (range t)
    (fun _ _ => (measurableSet_singleton (1 : ℕ)).compl)
  change μ (S q) = ∏ n ∈ range t, μ (miss q n) at hp
  rw [measureReal_def, hp, ENNReal.toReal_prod]
  change (∏ n ∈ range t, μ.real (miss q n)) = _
  simp only [hMiss, prod_const, card_range]

/-- Exact recovery for every initialization is equivalent to hitting every class once in a batch. -/
theorem primeDivisionSGD97RecoveryFailure_eq_iUnion {x : ℝ} (b : Units97) (t : ℕ) :
    primeDivisionSGD97RecoveryFailure (x := x) b t =
      ⋃ q, primeDivisionSGD97MissedClass (x := x) b q t := by
  classical
  ext a
  constructor
  · intro ha
    by_contra h
    have hh (q : Units97) :
        ∃ n ∈ range t, primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q = 1 := by
      by_contra! hn
      exact h (Set.mem_iUnion.mpr ⟨q, hn⟩)
    obtain ⟨wStar, w₀, hne⟩ := ha
    exact hne (primeDivisionSGD97_eq_of_hits_one hh wStar w₀)
  · intro ha
    obtain ⟨q, hq⟩ := Set.mem_iUnion.mp ha
    let batches (n : ℕ) (i : Fin 96) := primeUnitQuotient97 b (a n i)
    let w₀ := primeDivisionValueEquiv97.symm (WithLp.toLp 2 (fun _ : Units97 => (1 : ℂ)))
    refine ⟨0, w₀, ?_⟩
    intro h
    have h' : primeDivisionSGD97 batches 0 w₀ t = 0 := h
    have hprod : (∏ i ∈ range t, (1 - 96 * primeDivisionBatchFrequency97 (batches i) q) ^ 2) ≠ 0 := by
      refine Finset.prod_ne_zero_iff.mpr fun i hi => pow_ne_zero _ ?_
      intro hzero
      rw [primeDivisionBatchFrequency97_eq_hits] at hzero
      have hz : (primeBatchHits97 (batches i) q : ℝ) = 1 := by linarith
      exact hq i hi (by exact_mod_cast hz)
    have hInit : ‖primeDivisionValueEquiv97 (w₀ - 0) q‖ ^ 2 = 1 := by
      simp [w₀]
    have he := sq_norm_primeDivisionSGD97_value_sub batches 0 w₀ q t
    rw [h', sub_self, map_zero, PiLp.zero_apply, norm_zero, zero_pow (by decide : (2 : ℕ) ≠ 0),
      hInit, mul_one] at he
    exact hprod he.symm

/-- A union bound on the independent-in-time misses controls recovery failure. -/
theorem measureReal_primeDivisionSGD97RecoveryFailure_le {x : ℝ} (hx : 2 ≤ x)
    (b : Units97) (t : ℕ) :
    (primeDivisionSGDMeasure97 96 x).real (primeDivisionSGD97RecoveryFailure b t) ≤
      ∑ q : Units97, (1 - primeDivisionSingleHit97 (primeDivisionFrequency97 b q x)) ^ t := by
  rw [primeDivisionSGD97RecoveryFailure_eq_iUnion]
  exact (measureReal_iUnion_fintype_le _).trans_eq
    (sum_congr rfl fun q _ => measureReal_primeDivisionSGD97MissedClass hx b q t)

/-- Under GRH the failure probability has a geometric tail with a
fourth-logarithmic-power correction to the uniform rate. -/
theorem eventually_measureReal_primeDivisionSGD97RecoveryFailure_le_of_grh
    (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ᶠ x : ℝ in atTop,
      let r := 1 - (95 / 96 : ℝ) ^ 95 + C * (Real.log x ^ 4 / x)
      r ∈ Set.Ico (0 : ℝ) 1 ∧ ∀ (b : Units97) (t : ℕ),
        (primeDivisionSGDMeasure97 96 x).real (primeDivisionSGD97RecoveryFailure b t) ≤ 96 * r ^ t := by
  obtain ⟨C, hC, h⟩ := eventually_primeDivisionSingleHit97_deficit_bounds_of_grh grh
  let R : ℝ := (95 / 96 : ℝ) ^ 95
  have hR : 0 < R := by dsimp [R]; positivity
  have hR' : R ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hZero : Tendsto (fun x : ℝ => Real.log x ^ 4 / x) atTop (𝓝 0) := by
    simpa only [Real.rpow_natCast, Real.rpow_one] using
      (isLittleO_log_rpow_rpow_atTop (s := 1) (↑(4 : ℕ) : ℝ) one_pos).tendsto_div_nhds_zero
  have hSmall : ∀ᶠ x : ℝ in atTop, C * (Real.log x ^ 4 / x) < R := by
    have hT := hZero.const_mul C
    rw [mul_zero] at hT
    exact hT.eventually (Iio_mem_nhds hR)
  refine ⟨C, hC, ?_⟩
  filter_upwards [h, hSmall, eventually_ge_atTop (2 : ℝ)] with x hx hs h₂
  dsimp only
  let r := 1 - R + C * (Real.log x ^ 4 / x)
  have hterm : 0 ≤ C * (Real.log x ^ 4 / x) := by positivity
  change r ∈ Set.Ico (0 : ℝ) 1 ∧ _
  refine ⟨⟨by dsimp [r]; linarith, by dsimp [r]; linarith⟩, ?_⟩
  intro b t
  calc
    _ ≤ ∑ q : Units97, (1 - primeDivisionSingleHit97 (primeDivisionFrequency97 b q x)) ^ t :=
      measureReal_primeDivisionSGD97RecoveryFailure_le h₂ b t
    _ ≤ ∑ _q : Units97, r ^ t := by
      refine sum_le_sum fun q _ => pow_le_pow_left₀ ?_ ?_ _
      · have hb := (hx b q).1
        change 0 ≤ R - _ at hb
        linarith
      · have hb := (hx b q).2
        change R - _ ≤ _ at hb
        dsimp [r]
        linarith
    _ = _ := by
      change (∑ _q : Units97, r ^ t) = 96 * r ^ t
      simp only [sum_const, card_univ, ZMod.card_units, nsmul_eq_mul]
      rw [show (↑(97 - 1 : ℕ) : ℝ) = 96 by norm_num]

example := measureReal_primeDivisionSGD97RecoveryFailure_le (x := 100) (by norm_num) 1 10

example := eventually_measureReal_primeDivisionSGD97RecoveryFailure_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
