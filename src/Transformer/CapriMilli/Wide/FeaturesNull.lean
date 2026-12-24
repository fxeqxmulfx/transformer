module

public import Mathlib.Analysis.Analytic.Order
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.MeasureTheory.Integral.Marginal
public import Mathlib.MeasureTheory.Measure.Haar.OfBasis
public import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
public import Mathlib.MeasureTheory.Topology
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# The zeros of an analytic function are null under the law of a start

Part of target T9a: a statement that fails only where some real-analytic function of the weights
vanishes holds for almost every start, once one choice of weights satisfies it.

The law of the start is a product over the coordinates: a Gaussian on each decayed one and a fixed
number on each other one (`initialLaw`). So the theorem is about a product of laws on the line, each
of which gives points the probability zero or is concentrated in one point. If an analytic function
is not zero at some place that has the right value in the concentrated coordinates, it is not zero
almost everywhere (`ae_ne_zero_of_analyticAt`). The proof moves one coordinate at a time from the
known place to the random one: on each line the zeros are isolated, so countable, and Tonelli's
theorem puts the lines together. It needs no change of variables and no density.

The cases used later are the law of the start (`initialLaw_ae_ne_zero`), Lebesgue measure on the
functions of finitely many coordinates (`volume_ae_ne_zero`) and Lebesgue measure on Euclidean space
(`euclidean_ae_ne_zero`).
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory ProbabilityTheory
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

variable {coordinate : Type*} [Fintype coordinate]

/-- On the line a law without atoms gives the zeros of an analytic function that is not zero
everywhere the probability zero: they are isolated, so there are countably many. -/
theorem line_ae_ne_zero {law : Measure ℝ} [NullSingletonClass law] {value : ℝ → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ value point) {witness : ℝ} (nonzero : value witness ≠ 0) :
    ∀ᵐ point ∂law, value point ≠ 0 := by
  have isolated := AnalyticOnNhd.preimage_zero_mem_codiscrete
    (fun point _ => analytic point) nonzero
  have small := ae_restrict_le_codiscreteWithin (μ := law) MeasurableSet.univ isolated
  rw [Measure.restrict_univ] at small
  exact small

/-- **The zeros of an analytic function are null under a product of laws.** Each law gives points
the probability zero or is concentrated in one point, and in the second case the place where the
function is known not to vanish has that point as its coordinate. -/
theorem ae_ne_zero_of_analyticAt {law : coordinate → Measure ℝ} [∀ index, SigmaFinite (law index)]
    {value : (coordinate → ℝ) → ℝ} (analytic : ∀ point, AnalyticAt ℝ value point)
    {witness : coordinate → ℝ}
    (each : ∀ index, NullSingletonClass (law index) ∨ law index = Measure.dirac (witness index))
    (nonzero : value witness ≠ 0) : ∀ᵐ point ∂Measure.pi law, value point ≠ 0 := by
  classical
  have continuous : Continuous value :=
    continuous_iff_continuousAt.2 fun point => (analytic point).continuousAt
  have closed : MeasurableSet {point | value point = 0} :=
    (isClosed_eq continuous continuous_const).measurableSet
  set bad : (coordinate → ℝ) → ENNReal := {point | value point = 0}.indicator 1
  have bad_measurable : Measurable bad := measurable_one.indicator closed
  have marginal (moved : Finset coordinate) : ∀ place : coordinate → ℝ, value place ≠ 0 →
      (∀ index, NullSingletonClass (law index) ∨ law index = Measure.dirac (place index)) →
      lmarginal law moved bad place = 0 := by
    induction moved using Finset.induction_on with
    | empty =>
      intro place apart _
      rw [lmarginal_empty]
      exact Set.indicator_of_notMem apart _
    | insert index moved fresh inductive_step =>
      intro place apart each
      rw [lmarginal_insert bad bad_measurable fresh]
      refine lintegral_eq_zero_of_ae_eq_zero ?_
      have line (number : ℝ) : AnalyticAt ℝ
          (fun number => value (Function.update place index number)) number := by
        refine (analytic _).comp (analyticAt_pi_iff.2 fun other => ?_)
        rcases eq_or_ne other index with rfl | different
        · simp only [Function.update_self]
          exact analyticAt_id
        · simpa [different] using analyticAt_const
      have start : value (Function.update place index (place index)) ≠ 0 := by
        rwa [Function.update_eq_self]
      rcases each index with continuous_law | concentrated
      · filter_upwards [line_ae_ne_zero line start] with number number_apart
        refine inductive_step _ number_apart fun other => ?_
        rcases eq_or_ne other index with rfl | different
        · exact .inl continuous_law
        · simpa [different] using each other
      · rw [concentrated]
        refine (ae_dirac_eq (place index)).symm ▸ ?_
        change lmarginal law moved bad (Function.update place index (place index)) = 0
        rw [Function.update_eq_self]
        exact inductive_step place apart each
  rw [ae_iff]
  simp only [not_not]
  rw [← lintegral_indicator_one closed, lintegral_eq_lmarginal_univ witness]
  exact marginal Finset.univ witness nonzero each

/-- **The zeros of an analytic function of the weights are null under the law of the start**, once
the function is not zero at some weights with the fixed values on the undecayed coordinates. -/
theorem initialLaw_ae_ne_zero {decays : coordinate → Bool} {variance : coordinate → NNReal}
    (variance_pos : ∀ index, decays index → 0 < variance index) {fixed witness : coordinate → ℝ}
    (agrees : ∀ index, ¬ decays index → witness index = fixed index)
    {value : (coordinate → ℝ) → ℝ} (analytic : ∀ point, AnalyticAt ℝ value point)
    (nonzero : value witness ≠ 0) :
    ∀ᵐ start ∂initialLaw decays variance fixed, value start ≠ 0 := by
  have finite (index : coordinate) : SigmaFinite (if decays index then
      gaussianReal 0 (variance index) else Measure.dirac (fixed index)) := by
    split_ifs <;> infer_instance
  refine ae_ne_zero_of_analyticAt analytic (fun index => ?_) nonzero
  split_ifs with decayed
  · exact .inl (nullSingletonClass_gaussianReal (variance_pos index decayed).ne')
  · exact .inr (by rw [agrees index decayed])

/-- The zeros of an analytic function are a Lebesgue null set, unless it is zero everywhere. -/
theorem volume_ae_ne_zero {value : (coordinate → ℝ) → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ value point) {witness : coordinate → ℝ}
    (nonzero : value witness ≠ 0) : ∀ᵐ point, value point ≠ 0 :=
  ae_ne_zero_of_analyticAt analytic (fun _ => .inl inferInstance) nonzero

/-- The same on Euclidean space. -/
theorem euclidean_ae_ne_zero {value : EuclideanSpace ℝ coordinate → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ value point) {witness : EuclideanSpace ℝ coordinate}
    (nonzero : value witness ≠ 0) : ∀ᵐ point, value point ≠ 0 := by
  have moved := volume_ae_ne_zero (value := fun point => value (WithLp.toLp 2 point))
    (fun point => (analytic _).comp
      ((PiLp.continuousLinearEquiv 2 ℝ fun _ : coordinate => ℝ).symm.analyticAt point))
    (witness := WithLp.ofLp witness) nonzero
  exact (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp
    coordinate).quasiMeasurePreserving.ae moved

/-! The witnesses: the first of two coordinates, a function that vanishes on a line. -/

private theorem first_analytic (point : Fin 2 → ℝ) :
    AnalyticAt ℝ (fun point : Fin 2 → ℝ => point 0) point :=
  (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 2 => ℝ) 0).analyticAt point

example := line_ae_ne_zero (law := volume) (fun _ => analyticAt_id) (witness := 1) one_ne_zero

example := ae_ne_zero_of_analyticAt (law := fun _ : Fin 2 => Measure.dirac 3) first_analytic
  (witness := fun _ => 3) (fun _ => .inr rfl) three_ne_zero

example := initialLaw_ae_ne_zero (decays := ![true, false]) (variance := 1) (fun _ _ => one_pos)
  (fixed := ![0, 3]) (witness := ![1, 3]) (fun index undecayed => by fin_cases index <;> simp_all)
  first_analytic one_ne_zero

example := volume_ae_ne_zero first_analytic (witness := 1) one_ne_zero

example := euclidean_ae_ne_zero (value := fun point : EuclideanSpace ℝ (Fin 2) => point 0)
  (fun point => (PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).analyticAt point)
  (witness := WithLp.toLp 2 1) one_ne_zero

end Transformer.CapriMilli.Wide
