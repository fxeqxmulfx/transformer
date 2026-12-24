module

import Mathlib.Dynamics.FixedPoints.Topology
public import Transformer.TwoBases.SelfFound.DescentMass
public import Transformer.TwoBases.SelfFound.TrainingScale

/-!
# A unit at rest on the data has its best scale

Source: the question whether product units find the two bases of `a / b + c` by themselves, for
`dataDescend` of `DescentData`. The features here are any features.

* `critical_of_tendsto`: a run of gradient descent on the data that converges ends where the
  gradient of the squared error on the data is zero.
* `scaled_eq_self`: a unit at such a point that adds something to the scores has its best scale: no
  other multiple of it leaves less of the residual. So the rescaling `scaled` of `TrainingDefs`,
  which the training by whole rounds needs, does nothing after gradient descent on the data, and
  the training of `DescentLayer` has none.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
  {features : D → A → ℂ} {residual : D → B → C → ℂ} {unit : ProductUnit A B C}

/-- **A run that converges ends at rest**: the gradient of the error on the data is zero there. -/
theorem critical_of_tendsto {rate : ℝ} (rate_ne : rate ≠ 0) {start : ProductUnit A B C}
    (tends : Tendsto (fun round => (dataDescend rate features residual)^[round] start) atTop
      (𝓝 unit)) : dataGradient features residual unit = 0 := by
  have step : Continuous (dataDescend rate features residual (B := B) (C := C)) :=
    (continuous_dataDescend rate).comp (Continuous.prodMk_right features |>.comp
      (Continuous.prodMk_right residual))
  have rest : dataDescend rate features residual unit = unit :=
    isFixedPt_of_tendsto_iterate tends step.continuousAt
  rw [dataDescend, sub_eq_self] at rest
  exact (smul_eq_zero.mp rest).resolve_left rate_ne

/-- The unit without weights stays where it is. -/
example := critical_of_tendsto (features := fun (_ : Fin 8) (_ : Fin 1) => 1)
  (residual := fun _ (_ _ : Fin 1) => 1) (rate := 1) one_ne_zero (start := 0) (unit := 0)
  (tendsto_const_nhds.congr fun round => (Function.iterate_fixed (by
    simp [dataDescend, dataGradient, unitGradient, gather, readThrough, pullLeft, pullRight,
      pullAnswer, funext_iff, Prod.ext_iff]) round).symm)

private lemma size_sq_eq_sum_conj (function : A → ℂ) :
    ((size function ^ 2 : ℝ) : ℂ) = ∑ x, conj (function x) * function x := by
  rw [← star_dotProduct_self]
  rfl

/-- **Where the gradient on the data is zero, a unit has its best scale**, for any features. -/
theorem bestScale_of_critical (critical : dataGradient features residual unit = 0)
    (writes : Writes features unit) : bestScale features residual unit = 1 := by
  have answer : ((size (readThrough features unit.1) ^ 2 * size unit.2.1 ^ 2 : ℝ) : ℂ) • unit.2.2 =
      pullAnswer residual (readThrough features unit.1) unit.2.1 :=
    sub_eq_zero.mp (congrArg (fun other => other.2.2) critical)
  have same : ∑ d, ∑ b, ∑ c, conj (contribution features unit d b c) * residual d b c =
      ∑ d, ∑ b, ∑ c,
        conj (contribution features unit d b c) * contribution features unit d b c := by
    calc _ = ∑ c, conj (unit.2.2 c) *
          pullAnswer residual (readThrough features unit.1) unit.2.1 c := by
          simp only [contribution_eq, pullAnswer, map_mul, mul_sum]
          refine (sum_congr rfl fun d _ => sum_comm).trans (sum_comm.trans ?_)
          exact sum_congr rfl fun c _ => sum_congr rfl fun d _ => sum_congr rfl fun b _ => by ring
      _ = ∑ c, conj (unit.2.2 c) * (((size (readThrough features unit.1) ^ 2 *
            size unit.2.1 ^ 2 : ℝ) : ℂ) * unit.2.2 c) := by
          rw [← answer]
          rfl
      _ = _ := by
          simp only [Complex.ofReal_mul, size_sq_eq_sum_conj, contribution_eq, map_mul, mul_sum,
            sum_mul]
          refine Eq.trans ?_ ((sum_congr rfl fun d _ => sum_comm).trans sum_comm).symm
          exact sum_congr rfl fun c _ => sum_comm.trans
            (sum_congr rfl fun d _ => sum_congr rfl fun b _ => by ring)
  rw [bestScale, same, div_self writes]

/-- **A unit at rest on the data needs no rescaling.** By `scaled_leaves_least_squares` no other
scale of it leaves a smaller squared error on the data. -/
theorem scaled_eq_self (critical : dataGradient features residual unit = 0)
    (writes : Writes features unit) : scaled features residual unit = unit := by
  rw [scaled, bestScale_of_critical critical writes, one_smul]

/-- A unit that reproduces eight equal labels, whose data share one channel, is at rest. -/
private lemma rest_shared : dataGradient (fun (_ : Fin 8) (_ : Fin 1) => 1)
    (fun _ (_ _ : Fin 1) => 1) (1, 1, 1) = 0 := by
  simp [dataGradient, unitGradient, gather, readThrough, pullLeft, pullRight, pullAnswer, size,
    funext_iff, Prod.ext_iff]

example := bestScale_of_critical rest_shared (by simp [Writes, contribution])

example := scaled_eq_self rest_shared (by simp [Writes, contribution])

end Transformer.TwoBases.SelfFound
