module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDMoments
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.UniformBatch
public import Mathlib.Probability.Independence.InfinitePi
import Transformer.GRH

/-!
# SGD with independently regenerated prime batches

The training law is a countable product of uniform finite batch laws.
GRH places the expected squared multipliers uniformly below one when
each iteration averages at least 96 independent examples.
-/

public section

open Filter Finset MeasureTheory ProbabilityTheory
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97
local instance : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

/-- The probability law of an infinite sequence of independently sampled prime batches. -/
@[expose] noncomputable def primeDivisionSGDMeasure97 (m : ℕ) (x : ℝ) :
    Measure (ℕ → Fin m → primeUnitNumerators97 x) :=
  Measure.infinitePi fun _ => primeDivisionBatchMeasure97 m x

/-- Under the prime batch law each quotient coordinate has the exact
second moment of a scaled binomial frequency. -/
theorem integral_sq_uniformPrimeBatchMultiplier97_eq {m : ℕ} (hm : 0 < m)
    {x : ℝ} (hx : 2 ≤ x) (b q : Units97) :
    (∫ a, (1 - 96 * primeDivisionBatchFrequency97 (fun i => primeUnitQuotient97 b (a i)) q) ^ 2
        ∂(primeDivisionBatchMeasure97 m x)) =
      primeDivisionBatchSecondMoment97 m (primeDivisionFrequency97 b q x) := by
  have := isProbabilityMeasure_primeDivisionBatchMeasure97 (m := m) hx
  exact integral_sq_primeDivisionBatchMultiplier97_eq hm _
    (iIndepFun_primeDivisionBatchQuotient97 hx b) (measurable_primeDivisionBatchQuotient97 b)
    q _ (fun i => measureReal_primeDivisionBatchQuotient97 hx b q i)

private theorem integral_sq_uniformPrimeSGDMultiplier97_eq {m : ℕ} (hm : 0 < m)
    {x : ℝ} (hx : 2 ≤ x) (b q : Units97) (k : ℕ) :
    (∫ a, (1 - 96 * primeDivisionBatchFrequency97 (fun i => primeUnitQuotient97 b (a k i)) q) ^ 2
        ∂(primeDivisionSGDMeasure97 m x)) =
      primeDivisionBatchSecondMoment97 m (primeDivisionFrequency97 b q x) := by
  let ν := primeDivisionBatchMeasure97 m x
  have : IsProbabilityMeasure ν := isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  let F (a : Fin m → primeUnitNumerators97 x) :=
    (1 - 96 * primeDivisionBatchFrequency97 (fun i => primeUnitQuotient97 b (a i)) q) ^ 2
  have hF : Measurable F := measurable_of_countable _
  have hp := measurePreserving_eval_infinitePi (fun _ : ℕ => ν) k
  change (∫ a, F (Function.eval k a) ∂(Measure.infinitePi fun _ : ℕ => ν)) = _
  rw [← integral_map hp.measurable.aemeasurable, hp.map_eq]
  · exact integral_sq_uniformPrimeBatchMultiplier97_eq hm hx b q
  · exact hF.aestronglyMeasurable

/-- Fresh prime batches of size at least 96 give geometric mean-square
and almost-sure convergence of the coefficients. -/
theorem eventually_uniformPrimeSGD97_secondMoment_and_ae_converges_of_grh
    (grh : DirichletLZerosOnLine) {m : ℕ} (hm : 96 ≤ m) :
    ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (wStar w₀ : Weights97),
      (∀ t, (∫ a, ‖(primeDivisionSGD97
          (fun k i => primeUnitQuotient97 b (a k i)) wStar w₀ t - wStar)‖ ^ 2
          ∂(primeDivisionSGDMeasure97 m x)) ≤
        (999 / 1000 : ℝ) ^ t * ‖w₀ - wStar‖ ^ 2) ∧
      ∀ᵐ a ∂(primeDivisionSGDMeasure97 m x),
        Tendsto (primeDivisionSGD97 (fun k i => primeUnitQuotient97 b (a k i)) wStar w₀)
          atTop (𝓝 wStar) := by
  filter_upwards [eventually_ge_atTop (2 : ℝ), eventually_primeDivisionBatchSecondMoment97_le_of_grh grh hm]
    with x hx hbound b wStar w₀
  let ν := primeDivisionBatchMeasure97 m x
  have : IsProbabilityMeasure ν := isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  have : IsProbabilityMeasure (primeDivisionSGDMeasure97 m x) :=
    inferInstanceAs (IsProbabilityMeasure (Measure.infinitePi fun _ : ℕ => ν))
  let Q (a : Fin m → primeUnitNumerators97 x) (i : Fin m) := primeUnitQuotient97 b (a i)
  have hQ : Measurable Q := Measurable.of_eval (measurable_primeDivisionBatchQuotient97 b)
  have hInd : iIndepFun (fun k a => Q (a k)) (primeDivisionSGDMeasure97 m x) :=
    iIndepFun_infinitePi (P := fun _ : ℕ => ν) (fun _ => hQ)
  refine primeDivisionSGD97_secondMoment_and_ae_converges _ hInd
    (fun k => hQ.comp (measurable_pi_apply k)) wStar w₀ _ (by norm_num) (fun q => ⟨?_, hbound b q⟩)
    (fun k q => integral_sq_uniformPrimeSGDMultiplier97_eq (by omega) hx b q k)
  rw [← integral_sq_uniformPrimeBatchMultiplier97_eq (by omega) hx b q]
  exact integral_nonneg fun _ => sq_nonneg _

example := integral_sq_uniformPrimeBatchMultiplier97_eq (m := 96) (by decide)
  (x := 100) (by norm_num) 1 1
example := eventually_uniformPrimeSGD97_secondMoment_and_ae_converges_of_grh
  Transformer.GRH.LFunction_eq_zero_re (m := 96) (by decide)

end Transformer.Grokking.FiniteRecovery
