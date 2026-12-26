module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Transformer.Landscape.SaddleAvoidance.Defs
public import Transformer.TwoBases.TableAtRest.Descent

/-!
# The weights of a layer as one vector

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The theorems of
`Landscape/SaddleAvoidance` on gradient flow are about functions on a Euclidean space. Here the three
tables of weights of a layer are one vector of such a space, and rest and descent mean the same in
both forms.

* `asWeights`: the layer of a vector. `inner_eq_pairing`: the inner product is `weightsPairing`.
* `flatObjective`: loss plus decay of the vector, and `inner_gradient` its gradient.
* `isRestPoint_iff`, `isDescent_iff`: at rest is a zero of the gradient, and a descent is a solution
  of its flow.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology
open scoped RealInnerProductSpace

/-- All weights of a layer in one vector: three functions for each unit. -/
abbrev FlatWeights (k G : Type*) := EuclideanSpace ℝ (Fin 3 × k × G)

variable {k G : Type*} [Fintype k] [Fintype G]

/-- **The layer of a vector of weights.** -/
noncomputable def asWeights : FlatWeights k G ≃L[ℝ] Weights k G :=
  LinearEquiv.toContinuousLinearEquiv
    { toFun := fun vector => (fun j x => vector (0, j, x), fun j x => vector (1, j, x),
        fun j x => vector (2, j, x))
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl
      invFun := fun weights => WithLp.toLp 2 fun place =>
        ![weights.1, weights.2.1, weights.2.2] place.1 place.2.1 place.2.2
      left_inv := fun vector => by
        ext ⟨role, j, x⟩
        fin_cases role <;> rfl
      right_inv := fun _ => rfl }

lemma asWeights_apply (vector : FlatWeights k G) : asWeights vector =
    (fun j x => vector (0, j, x), fun j x => vector (1, j, x), fun j x => vector (2, j, x)) := rfl

/-- **The inner product of two vectors is the pairing of their layers.** -/
lemma inner_eq_pairing (first second : FlatWeights k G) :
    ⟪first, second⟫ = weightsPairing (asWeights first) (asWeights second) := by
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial, Fintype.sum_prod_type,
    Fin.sum_univ_three, weightsPairing, asWeights_apply, sum_add_distrib]
  congr 1
  · congr 1 <;> exact sum_congr rfl fun j _ => sum_congr rfl fun x _ => mul_comm _ _
  · exact sum_congr rfl fun j _ => sum_congr rfl fun x _ => mul_comm _ _

/-- The square of the length is the sum of the squares of the weights. -/
lemma norm_sq_eq_squares (vector : FlatWeights k G) :
    ‖vector‖ ^ 2 = layerSquares (asWeights vector) := by
  rw [← real_inner_self_eq_norm_sq, inner_eq_pairing]
  exact sum_congr rfl fun j _ => sum_congr rfl fun x _ => by ring

/-- Loss plus decay of a vector of weights. -/
noncomputable def flatObjective (loss : Scores G → ℝ) (decay : ℝ) (vector : FlatWeights k G) : ℝ :=
  objective loss decay (asWeights vector)

lemma contDiff_flatObjective {loss : Scores G → ℝ} (smooth : ContDiff ℝ 2 loss) (decay : ℝ) :
    ContDiff ℝ 2 (flatObjective (k := k) loss decay) := by
  have entry : ∀ place : Fin 3 × k × G, ContDiff ℝ 2 fun vector : FlatWeights k G =>
      vector place := fun place =>
    (EuclideanSpace.proj (𝕜 := ℝ) place : FlatWeights k G →L[ℝ] ℝ).contDiff
  have scores : ContDiff ℝ 2 fun vector : FlatWeights k G => layerScores (asWeights vector) :=
    contDiff_pi.mpr fun x => contDiff_pi.mpr fun c => contDiff_pi.mpr fun q =>
      ContDiff.sum fun j _ => ((entry _).mul (entry _)).mul (entry _)
  have squares : ContDiff ℝ 2 fun vector : FlatWeights k G => layerSquares (asWeights vector) :=
    ContDiff.sum fun j _ => ContDiff.sum fun x _ =>
      (((entry _).pow 2).add ((entry _).pow 2)).add ((entry _).pow 2)
  exact (smooth.comp scores).add (contDiff_const.mul squares)

lemma analyticOnNhd_flatObjective {loss : Scores G → ℝ} (analytic : AnalyticOnNhd ℝ loss Set.univ)
    (decay : ℝ) : AnalyticOnNhd ℝ (flatObjective (k := k) loss decay) Set.univ := by
  have entry : ∀ place : Fin 3 × k × G, AnalyticOnNhd ℝ
      (fun vector : FlatWeights k G => vector place) Set.univ := fun place =>
    (EuclideanSpace.proj (𝕜 := ℝ) place : FlatWeights k G →L[ℝ] ℝ).analyticOnNhd _
  have scores : AnalyticOnNhd ℝ (fun vector : FlatWeights k G => layerScores (asWeights vector))
      Set.univ := by
    refine AnalyticOnNhd.pi fun x => AnalyticOnNhd.pi fun c => AnalyticOnNhd.pi fun q => ?_
    simp only [asWeights_apply, layerScores, unitProduct]
    exact Finset.analyticOnNhd_fun_sum _ fun j _ => ((entry _).mul (entry _)).mul (entry _)
  have squares : AnalyticOnNhd ℝ (fun vector : FlatWeights k G => layerSquares (asWeights vector))
      Set.univ := by
    simp only [asWeights_apply, layerSquares, unitSquares]
    exact Finset.analyticOnNhd_fun_sum _ fun j _ => Finset.analyticOnNhd_fun_sum _ fun x _ =>
      (((entry _).pow 2).add ((entry _).pow 2)).add ((entry _).pow 2)
  exact (analytic.comp scores (Set.mapsTo_univ _ _)).add (analyticOnNhd_const.mul squares)

variable {loss : Scores G → ℝ} {decay : ℝ}

/-- **The gradient of loss plus decay**, paired with a direction. -/
lemma inner_gradient (smooth : ContDiff ℝ 2 loss) (vector direction : FlatWeights k G) :
    ⟪gradient (flatObjective loss decay) vector, direction⟫ =
      fderiv ℝ loss (layerScores (asWeights vector))
          (movedScores (asWeights vector) (asWeights direction)) +
        decay * weightsPairing (asWeights vector) (asWeights direction) := by
  have whole := ((contDiff_flatObjective (k := k) smooth decay).differentiable (by norm_num)
    vector).hasGradientAt
  have line : HasDerivAt (fun height : ℝ => vector + height • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add vector
  have one : HasDerivAt (fun height : ℝ => flatObjective loss decay (vector + height • direction))
      ⟪gradient (flatObjective loss decay) vector, direction⟫ 0 := by
    have h := HasFDerivAt.comp_hasDerivAt (0 : ℝ) (by simpa using whole.hasFDerivAt) line
    simpa [Function.comp_def] using h
  refine one.unique ?_
  have two := hasDerivAt_objective (decay := decay) (weights := asWeights vector)
    (smooth.differentiable (by norm_num) _) (asWeights direction)
  simpa only [flatObjective, map_add, map_smul] using two

/-- **A layer is at rest exactly where the gradient is zero.** -/
lemma isRestPoint_iff (smooth : ContDiff ℝ 2 loss) (vector : FlatWeights k G) :
    IsRestPoint loss decay (asWeights vector) ↔ gradient (flatObjective loss decay) vector = 0 := by
  constructor
  · intro rest
    refine ext_inner_right ℝ fun direction => ?_
    rw [inner_gradient smooth, inner_zero_left]
    exact rest _
  · intro zero direction
    have h := inner_gradient (decay := decay) smooth vector (asWeights.symm direction)
    rw [zero, inner_zero_left, asWeights.apply_symm_apply] at h
    exact h.symm

/-- **A descent of the layer is a solution of the gradient flow of the vector.** -/
lemma isDescent_iff (smooth : ContDiff ℝ 2 loss) (flow : ℝ → FlatWeights k G) :
    IsDescent loss decay (fun t => asWeights (flow t)) ↔ ∀ t, 0 ≤ t →
      HasDerivAt flow (-gradient (flatObjective loss decay) (flow t)) t := by
  constructor
  · intro descent t after
    obtain ⟨velocity, moves, law⟩ := descent t after
    have back : HasDerivAt flow (asWeights.symm velocity) t := by
      have h := (asWeights.symm : Weights k G ≃L[ℝ] FlatWeights k G).hasFDerivAt.comp_hasDerivAt t
        moves
      simpa [Function.comp_def] using h
    refine back.congr_deriv (ext_inner_right ℝ fun direction => ?_)
    rw [inner_neg_left, inner_gradient smooth, inner_eq_pairing, asWeights.apply_symm_apply]
    exact law _
  · intro solves t after
    have moves := (asWeights : FlatWeights k G ≃L[ℝ] Weights k G).hasFDerivAt.comp_hasDerivAt t
      (solves t after)
    refine ⟨asWeights (-gradient (flatObjective loss decay) (flow t)),
      by simpa [Function.comp_def] using moves, fun direction => ?_⟩
    have h := inner_gradient (decay := decay) smooth (flow t) (asWeights.symm direction)
    rw [asWeights.apply_symm_apply] at h
    rw [← h, ← inner_neg_left, inner_eq_pairing, asWeights.apply_symm_apply]

end Transformer.TwoBases.TableAtRest
