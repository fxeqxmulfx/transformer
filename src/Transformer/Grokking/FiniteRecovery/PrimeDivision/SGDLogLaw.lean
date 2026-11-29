module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BinomialHits
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.LogDrift
import Mathlib.Probability.StrongLaw
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Strong law for the logarithms of the SGD multipliers

Independent epochs reduce each quotient to a scalar random product.
Below 96 examples per batch no multiplier vanishes. Its log therefore
has a finite binomial expectation and obeys the strong law.
-/

@[expose] public section

open Finset Filter MeasureTheory ProbabilityTheory Set
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97
local instance instMeasurableSingletonClassUnits97LogLaw : MeasurableSingletonClass Units97 :=
  ⟨fun _ => trivial⟩

/-- The population probability is in the unit interval. -/
theorem primeDivisionFrequency97_mem_Icc (b q : Units97) {x : ℝ} (hx : 2 ≤ x) :
    primeDivisionFrequency97 b q x ∈ Set.Icc (0 : ℝ) 1 := by
  have := isProbabilityMeasure_primeDivisionBatchMeasure97 (m := 1) hx
  rw [← measureReal_primeDivisionBatchQuotient97 hx b q (0 : Fin 1)]
  exact ⟨measureReal_nonneg, measureReal_le_one⟩

/-- In the countable product of fresh batches the hit counts are independent. -/
theorem iIndepFun_uniformPrimeSGD97_hits {m : ℕ} {x : ℝ} (hx : 2 ≤ x) (b q : Units97) :
    iIndepFun (fun n (a : ℕ → Fin m → primeUnitNumerators97 x) =>
      primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q)
      (primeDivisionSGDMeasure97 m x) := by
  have := isProbabilityMeasure_primeDivisionBatchMeasure97 (m := m) hx
  exact iIndepFun_infinitePi (P := fun _ : ℕ => primeDivisionBatchMeasure97 m x)
    (X := fun _ a => primeBatchHits97 (fun i => primeUnitQuotient97 b (a i)) q)
    (fun _ => measurable_of_countable _)

/-- Every epoch has the binomial law with the population probability of the class. -/
theorem hasLaw_uniformPrimeSGD97_hits {m : ℕ} {x : ℝ} (hx : 2 ≤ x) (b q : Units97) (n : ℕ) :
    HasLaw (fun a : ℕ → Fin m → primeUnitNumerators97 x =>
      primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q)
      (ProbabilityTheory.binomial m ⟨primeDivisionFrequency97 b q x,
        primeDivisionFrequency97_mem_Icc b q hx⟩) (primeDivisionSGDMeasure97 m x) := by
  let ν := primeDivisionBatchMeasure97 m x
  have : IsProbabilityMeasure ν := isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  let K (a : Fin m → primeUnitNumerators97 x) :=
    primeBatchHits97 (fun i => primeUnitQuotient97 b (a i)) q
  have hK : Measurable K := measurable_of_countable _
  have hKlaw := hasLaw_primeBatchHits97 (m := m) _ (iIndepFun_primeDivisionBatchQuotient97 hx b)
    (measurable_primeDivisionBatchQuotient97 b) q
    ⟨primeDivisionFrequency97 b q x, primeDivisionFrequency97_mem_Icc b q hx⟩
    (fun i => measureReal_primeDivisionBatchQuotient97 hx b q i)
  have hp := measurePreserving_eval_infinitePi (fun _ : ℕ => ν) n
  refine ⟨(hK.comp hp.measurable).aemeasurable, ?_⟩
  change (Measure.infinitePi (fun _ : ℕ => ν)).map (K ∘ Function.eval n) = _
  rw [← Measure.map_map hK hp.measurable, hp.map_eq]
  exact hKlaw.map_eq

/-- The empirical average logarithmic multiplier converges to the binomial drift. -/
theorem ae_tendsto_uniformPrimeSGD97_log_average {m : ℕ} {x : ℝ} (hx : 2 ≤ x)
    (b q : Units97) :
    ∀ᵐ a ∂(primeDivisionSGDMeasure97 m x),
      Tendsto (fun t : ℕ => (∑ n ∈ Finset.range t,
        Real.log (primeBatchMultiplierAbs97 m
          (primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q))) / t)
        atTop (𝓝 (primeBatchLogDrift97 m (primeDivisionFrequency97 b q x))) := by
  let ν := primeDivisionSGDMeasure97 m x
  let p : Set.Icc (0 : ℝ) 1 := ⟨primeDivisionFrequency97 b q x, primeDivisionFrequency97_mem_Icc b q hx⟩
  let K (n : ℕ) (a : ℕ → Fin m → primeUnitNumerators97 x) :=
    primeBatchHits97 (fun i => primeUnitQuotient97 b (a n i)) q
  let f (k : ℕ) := Real.log (primeBatchMultiplierAbs97 m k)
  let Y (n : ℕ) := f ∘ K n
  have hf : Measurable f := measurable_of_countable _
  have hK (n : ℕ) : HasLaw (K n) (ProbabilityTheory.binomial m p) ν :=
    hasLaw_uniformPrimeSGD97_hits hx b q n
  have hInt : Integrable f (ProbabilityTheory.binomial m p) :=
    ProbabilityTheory.integrable_binomial f
  have hInd : iIndepFun Y ν := (iIndepFun_uniformPrimeSGD97_hits hx b q).comp (fun _ => f) (fun _ => hf)
  have hmean : (∫ a, Y 0 a ∂ν) = primeBatchLogDrift97 m (primeDivisionFrequency97 b q x) := by
    rw [show Y 0 = f ∘ K 0 by rfl, (hK 0).integral_comp hInt.aestronglyMeasurable,
      ProbabilityTheory.integral_binomial, primeBatchLogDrift97]
    rw [show Finset.Iic m = Finset.range (m + 1) by ext k; simp]
    rfl
  rw [← hmean]
  exact strong_law_ae_real Y ((hK 0).integrable_comp hInt) (fun i j hij => hInd.indepFun hij)
    (fun n => ((hK n).identDistrib (hK 0)).comp hf)

theorem sq_norm_primeDivisionSGD97_value_sub_eq_exp {m : ℕ} (hm : 0 < m) (hm' : m < 96)
    (batches : ℕ → Fin m → Units97) (wStar w₀ : Weights97) (q : Units97) (t : ℕ) :
    ‖primeDivisionValueEquiv97 (primeDivisionSGD97 batches wStar w₀ t - wStar) q‖ ^ 2 =
      Real.exp (2 * ∑ n ∈ Finset.range t,
        Real.log (primeBatchMultiplierAbs97 m (primeBatchHits97 (batches n) q))) *
      ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2 := by
  rw [sq_norm_primeDivisionSGD97_value_sub, Finset.mul_sum, Real.exp_sum]
  congr 1
  refine Finset.prod_congr rfl fun n _ => ?_
  let k := primeBatchHits97 (batches n) q
  have hp := primeBatchMultiplierAbs97_pos hm hm' k
  rw [primeDivisionBatchFrequency97_eq_hits, two_mul, Real.exp_add, Real.exp_log hp,
    ← pow_two, primeBatchMultiplierAbs97, sq_abs]
  ring

example := primeDivisionFrequency97_mem_Icc 1 1 (x := 100) (by norm_num)
example := iIndepFun_uniformPrimeSGD97_hits (m := 57) (x := 100) (by norm_num) 1 1
example := hasLaw_uniformPrimeSGD97_hits (m := 57) (x := 100) (by norm_num) 1 1 0
example := ae_tendsto_uniformPrimeSGD97_log_average (m := 57) (x := 100) (by norm_num) 1 1
example := sq_norm_primeDivisionSGD97_value_sub_eq_exp (m := 57) (by decide) (by decide)
  (fun _ _ => 1) 0 (EuclideanSpace.single 1 1) 1 10

end Transformer.Grokking.FiniteRecovery
