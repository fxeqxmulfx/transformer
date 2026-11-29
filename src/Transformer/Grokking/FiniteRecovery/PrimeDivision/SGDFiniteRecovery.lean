module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDLogLaw
import Mathlib.Probability.BorelCantelli
import Transformer.GRH

/-!
# Finite-time recovery at batch size 96

A single hit in a batch sets the quotient multiplier to zero. Each
class with probability strictly between zero and one sees such a batch
almost surely, by the second Borel–Cantelli lemma.
-/

@[expose] public section

open Finset Filter MeasureTheory ProbabilityTheory Set
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97

private theorem ae_exists_uniformPrimeSGD97_hits_one {x : ℝ} (hx : 2 ≤ x) (b q : Units97)
    (hq : primeDivisionFrequency97 b q x ∈ Set.Ioo (0 : ℝ) 1) :
    ∀ᵐ a ∂(primeDivisionSGDMeasure97 96 x),
      ∃ n : ℕ, primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q = 1 := by
  let ν := primeDivisionBatchMeasure97 96 x
  have : IsProbabilityMeasure ν := isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  let μ := primeDivisionSGDMeasure97 96 x
  have : IsProbabilityMeasure μ :=
    inferInstanceAs (IsProbabilityMeasure (Measure.infinitePi fun _ : ℕ => ν))
  let p : Set.Icc (0 : ℝ) 1 := ⟨primeDivisionFrequency97 b q x, primeDivisionFrequency97_mem_Icc b q hx⟩
  let K (n : ℕ) (a : ℕ → Fin 96 → primeUnitNumerators97 x) :=
    primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q
  let S (n : ℕ) := K n ⁻¹' {1}
  have hLaw (n : ℕ) : HasLaw (K n) (ProbabilityTheory.binomial 96 p) μ :=
    hasLaw_uniformPrimeSGD97_hits hx b q n
  have hM (n : ℕ) : MeasurableSet (S n) := by
    apply (measurableSet_singleton (1 : ℕ)).preimage
    exact (measurable_of_countable
      (fun a : Fin 96 → primeUnitNumerators97 x => primeBatchHits97 (fun i => primeUnitQuotient97 b (a i)) q)).comp
        (measurable_pi_apply n)
  have hInd : iIndepSet S μ := by
    apply (iIndepSet_iff_meas_biInter hM).mpr
    intro t
    exact (iIndepFun_uniformPrimeSGD97_hits hx b q).measure_inter_preimage_eq_mul t
      (fun _ _ => measurableSet_singleton (1 : ℕ))
  have hMass (n : ℕ) : μ (S n) = (ProbabilityTheory.binomial 96 p) {1} := by
    rw [← (hLaw n).map_eq, Measure.map_apply_of_aemeasurable (hLaw n).aemeasurable (measurableSet_singleton _)]
  have hNe : (ProbabilityTheory.binomial 96 p) {1} ≠ 0 := by
    rw [ProbabilityTheory.binomial_singleton, ne_eq, ENNReal.ofReal_eq_zero]
    have hp : 0 < (p : ℝ) := hq.1
    have hp' : (p : ℝ) < 1 := hq.2
    norm_num
    positivity
  have hTop : (∑' n, μ (S n)) = ⊤ := by
    simp_rw [hMass]
    exact ENNReal.tsum_const_eq_top_of_ne_zero hNe
  have hAE : limsup S atTop ∈ ae μ :=
    (mem_ae_iff_prob_eq_one (MeasurableSet.measurableSet_limsup hM)).mpr
      (measure_limsup_eq_one hM hInd hTop)
  filter_upwards [hAE] with a ha
  have he : a ∈ ⋃ n, S n := (limsup_le_iSup (f := atTop) (u := S)) ha
  obtain ⟨n, hn⟩ := Set.mem_iUnion.mp he
  exact ⟨n, hn⟩

/-- If each class has a one-hit batch before step t, the error at step t is zero. -/
theorem primeDivisionSGD97_eq_of_hits_one {batches : ℕ → Fin 96 → Units97} {t : ℕ}
    (h : ∀ q : Units97, ∃ n ∈ Finset.range t, primeBatchHits97 (batches n) q = 1)
    (wStar w₀ : Weights97) :
    primeDivisionSGD97 batches wStar w₀ t = wStar := by
  classical
  apply sub_eq_zero.mp
  apply primeDivisionValueEquiv97.injective
  ext q
  rw [map_zero, PiLp.zero_apply]
  apply norm_eq_zero.mp
  apply sq_eq_zero_iff.mp
  rw [sq_norm_primeDivisionSGD97_value_sub]
  obtain ⟨n, hn, hq⟩ := h q
  have hprod : (∏ i ∈ Finset.range t, (1 - 96 * primeDivisionBatchFrequency97
      (batches i) q) ^ 2) = 0 := by
    apply Finset.prod_eq_zero hn
    rw [primeDivisionBatchFrequency97_eq_hits, hq]
    norm_num
  rw [hprod, zero_mul]

example (e : Fin 96 ≃ Units97) : primeDivisionSGD97 (fun _ => e) 0 0 1 = 0 := by
  apply primeDivisionSGD97_eq_of_hits_one
  intro q
  refine ⟨0, by simp, ?_⟩
  unfold primeBatchHits97
  have h : (Finset.univ.filter fun i => e i = q) = {e.symm q} := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · intro hi
      apply e.injective
      simpa using hi
    · rintro rfl
      simp
  rw [h, Finset.card_singleton]

/-- With a fresh batch of size 96 at each step, one almost-sure event gives
finite exact recovery for all target and initial coefficients. -/
theorem ae_uniformPrimeSGD97_finite_exact {x : ℝ} (hx : 2 ≤ x) (b : Units97)
    (hp : ∀ q : Units97, primeDivisionFrequency97 b q x ∈ Set.Ioo (0 : ℝ) 1) :
    ∀ᵐ a ∂(primeDivisionSGDMeasure97 96 x), ∃ T : ℕ, ∀ t ≥ T,
      ∀ wStar w₀ : Weights97,
        primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀ t = wStar := by
  classical
  have he := ae_all_iff.mpr (fun q : Units97 => ae_exists_uniformPrimeSGD97_hits_one hx b q (hp q))
  filter_upwards [he] with a ha
  choose n hn using ha
  obtain ⟨U, hU⟩ := (Set.finite_range n).bddAbove
  refine ⟨U + 1, fun t ht wStar w₀ => ?_⟩
  apply primeDivisionSGD97_eq_of_hits_one _ wStar w₀
  intro q
  have hsum : n q ≤ U := hU (Set.mem_range_self q)
  exact ⟨n q, Finset.mem_range.mpr (by omega), hn q⟩

/-- GRH eventually gives finite exact recovery at batch size 96. -/
theorem eventually_ae_uniformPrimeSGD97_finite_exact_of_grh (grh : DirichletLZerosOnLine) :
    ∀ᶠ x : ℝ in atTop, ∀ b : Units97,
      ∀ᵐ a ∂(primeDivisionSGDMeasure97 96 x), ∃ T : ℕ, ∀ t ≥ T,
        ∀ wStar w₀ : Weights97,
          primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀ t = wStar := by
  have he : ∀ᶠ x in atTop, ∀ b q : Units97, primeDivisionFrequency97 b q x ∈ Set.Ioo (0 : ℝ) 1 := by
    refine Filter.eventually_all.mpr fun b => Filter.eventually_all.mpr fun q => ?_
    exact (tendsto_primeDivisionFrequency97_of_grh grh b q).eventually (Ioo_mem_nhds (show (0 : ℝ) < 1 / 96 by norm_num) (by norm_num))
  filter_upwards [he, eventually_ge_atTop (2 : ℝ)] with x hx hx₂ b
  exact ae_uniformPrimeSGD97_finite_exact hx₂ b (hx b)

example := eventually_ae_uniformPrimeSGD97_finite_exact_of_grh Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
