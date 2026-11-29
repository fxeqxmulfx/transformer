module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchConcentration
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchReadout
public import Mathlib.Probability.Distributions.Uniform
import Transformer.GRH

/-!
# Uniformly drawn prime batches

Each coordinate independently draws one prime numerator with a unit residue.
The pushforward at each coordinate has mass equal to the quotient count
divided by the number of available primes.
-/

public section

open Filter Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)

attribute [local instance] unitQuotientMeasurableSpace97
local instance : MeasurableSingletonClass Units97 := ⟨fun _ => trivial⟩

/-- The finite type of available primes carries the discrete measurable space. -/
@[expose, instance_reducible] def primeNumeratorMeasurableSpace97 (x : ℝ) :
    MeasurableSpace (primeUnitNumerators97 x) := ⊤

attribute [local instance] primeNumeratorMeasurableSpace97

local instance (x : ℝ) : MeasurableSingletonClass (primeUnitNumerators97 x) := ⟨fun _ => trivial⟩

private theorem isProbabilityMeasure_uniformPrime97 {x : ℝ} (hx : 2 ≤ x) :
    IsProbabilityMeasure (Measure.uniformOfFinset (Finset.univ : Finset (primeUnitNumerators97 x))) := by
  constructor
  rw [Measure.uniformOfFinset_apply]
  simp only [Set.mem_univ, Finset.filter_true, Finset.card_univ, Fintype.card_coe]
  have h : ((primeUnitNumerators97 x).card : ℝ≥0∞) ≠ 0 :=
    Nat.cast_ne_zero.mpr (primeUnitNumerators97_card_pos hx).ne'
  exact ENNReal.div_self h (ENNReal.natCast_ne_top _)

/-- The finite product of uniform laws on prime numerators, sampling with replacement. -/
@[expose] noncomputable def primeDivisionBatchMeasure97 (m : ℕ) (x : ℝ) :
    Measure (Fin m → primeUnitNumerators97 x) :=
  Measure.pi fun _ => Measure.uniformOfFinset Finset.univ

/-- Sampling with replacement from a nonempty prime set gives a probability measure. -/
theorem isProbabilityMeasure_primeDivisionBatchMeasure97 {m : ℕ} {x : ℝ} (hx : 2 ≤ x) :
    IsProbabilityMeasure (primeDivisionBatchMeasure97 m x) := by
  let ν : Measure (primeUnitNumerators97 x) := Measure.uniformOfFinset Finset.univ
  have : IsProbabilityMeasure ν := isProbabilityMeasure_uniformPrime97 hx
  exact (inferInstance : IsProbabilityMeasure (Measure.pi fun _ : Fin m => ν))

/-- Each draw has exactly the empirical prime-quotient law. -/
theorem measureReal_primeDivisionBatchQuotient97 {m : ℕ} {x : ℝ} (hx : 2 ≤ x)
    (b q : Units97) (i : Fin m) :
    (primeDivisionBatchMeasure97 m x).real {a | primeUnitQuotient97 b (a i) = q} =
      primeDivisionFrequency97 b q x := by
  classical
  let ν : Measure (primeUnitNumerators97 x) := Measure.uniformOfFinset Finset.univ
  have : IsProbabilityMeasure ν := isProbabilityMeasure_uniformPrime97 hx
  let B : Set (primeUnitNumerators97 x) := {a | primeUnitQuotient97 b a = q}
  change (Measure.pi (fun _ : Fin m => ν)).real (Function.eval i ⁻¹' B) = _
  rw [(measurePreserving_eval (fun _ : Fin m => ν) i).measureReal_preimage
    ((Set.to_countable B).measurableSet.nullMeasurableSet)]
  have hcard : (Finset.univ.filter (fun a : primeUnitNumerators97 x => a ∈ B)).card =
      primeDivisionCount b q x :=
    (Fintype.card_subtype (fun a => a ∈ B)).symm.trans (card_primeUnitQuotient97_fiber b q x)
  simp only [ν, measureReal_def, Measure.uniformOfFinset_apply, Finset.card_univ,
    Fintype.card_coe, ENNReal.toReal_div, ENNReal.toReal_natCast, primeDivisionFrequency97]
  congr 2
  exact (congrArg Finset.card (Finset.filter_congr_decidable _ _ _)).trans hcard

/-- The quotient of an indexed draw is measurable on the finite product. -/
theorem measurable_primeDivisionBatchQuotient97 {m : ℕ} {x : ℝ} (b : Units97) (i : Fin m) :
    Measurable (fun a : Fin m → primeUnitNumerators97 x => primeUnitQuotient97 b (a i)) :=
  (measurable_of_countable _).comp (measurable_pi_apply i)

/-- Quotients of independently drawn prime numerators remain independent. -/
theorem iIndepFun_primeDivisionBatchQuotient97 {m : ℕ} {x : ℝ} (hx : 2 ≤ x) (b : Units97) :
    iIndepFun (fun i (a : Fin m → primeUnitNumerators97 x) => primeUnitQuotient97 b (a i))
      (primeDivisionBatchMeasure97 m x) := by
  let ν : Measure (primeUnitNumerators97 x) := Measure.uniformOfFinset Finset.univ
  have : IsProbabilityMeasure ν := isProbabilityMeasure_uniformPrime97 hx
  exact iIndepFun_pi (μ := fun _ : Fin m => ν) (fun _ =>
    (measurable_of_countable (primeUnitQuotient97 b (x := x))).aemeasurable)

/-- Uniform independent prime draws give the stated spectral interval with
probability at least one minus the prescribed failure probability. -/
theorem one_sub_le_uniformPrimeBatch97_spectrum (b : Units97) {x : ℝ} (hx : 2 ≤ x)
    {m : ℕ} (hm : 0 < m) {δ η : ℝ} (hδ : 0 < δ) (hη : 0 < η)
    (hsize : (96 : ℝ) ^ 2 / (2 * δ ^ 2) * Real.log (192 / η) ≤ m) :
    1 - η ≤ (primeDivisionBatchMeasure97 m x).real {a |
      ∀ z ∈ spectrum ℂ (primeDivisionBatchGram97 (fun i => primeUnitQuotient97 b (a i))),
        z.im = 0 ∧ |z.re - 1| ≤ primeDivisionRelativeError97 b x + δ} := by
  have : IsProbabilityMeasure (primeDivisionBatchMeasure97 m x) :=
    isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  exact one_sub_le_measureReal_primeDivisionBatchSpectrum b x hm _
    (iIndepFun_primeDivisionBatchQuotient97 hx b)
    (measurable_primeDivisionBatchQuotient97 b)
    (fun i q => measureReal_primeDivisionBatchQuotient97 hx b q i) hδ hη hsize

/-- Under GRH, for every sufficiently large cutoff, the size threshold gives
convergence from all initializations on a set of prime batches of probability at least one minus η. -/
theorem eventually_one_sub_le_uniformPrimeBatch97_converges_of_grh (grh : DirichletLZerosOnLine)
    {m : ℕ} (hm : 0 < m) {δ η : ℝ} (hδ : 0 < δ) (hδ₁ : δ < 1) (hη : 0 < η)
    (hsize : (96 : ℝ) ^ 2 / (2 * δ ^ 2) * Real.log (192 / η) ≤ m) :
    ∀ᶠ x : ℝ in atTop, ∀ b : Units97,
      1 - η ≤ (primeDivisionBatchMeasure97 m x).real {a | ∀ wStar w₀ : Weights97,
        Tendsto (fun t : ℕ => (primeDivisionBatchStep97
          (fun i => primeUnitQuotient97 b (a i)) wStar)^[t] w₀) atTop (𝓝 wStar)} := by
  filter_upwards [eventually_ge_atTop (2 : ℝ),
    eventually_primeDivisionRelativeError97_lt_of_grh grh (sub_pos.mpr hδ₁)] with x hx hε b
  have : IsProbabilityMeasure (primeDivisionBatchMeasure97 m x) :=
    isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  refine (one_sub_le_uniformPrimeBatch97_spectrum b hx hm hδ hη hsize).trans
    (measureReal_mono ?_ (measure_ne_top _ _))
  intro a ha wStar w₀
  exact tendsto_primeDivisionBatchStep97 _ ha (by linarith [hε b]) wStar w₀

private theorem sampleSize_example :
    (96 : ℝ) ^ 2 / (2 * (1 / 2) ^ 2) * Real.log (192 / (1 / 2)) ≤ 10_000_000 := by
  have h := Real.log_le_sub_one_of_pos (show 0 < (192 : ℝ) / (1 / 2) by norm_num)
  norm_num at h ⊢
  linarith

example := one_sub_le_uniformPrimeBatch97_spectrum (m := 10_000_000) 1
  (x := 2) (by norm_num) (by decide) (δ := 1 / 2) (η := 1 / 2)
  (by norm_num) (by norm_num) (by exact sampleSize_example)

example := eventually_one_sub_le_uniformPrimeBatch97_converges_of_grh
  Transformer.GRH.LFunction_eq_zero_re (m := 10_000_000) (by decide) (δ := 1 / 2) (η := 1 / 2)
  (by norm_num) (by norm_num) (by norm_num) (by exact sampleSize_example)

end Transformer.Grokking.FiniteRecovery
