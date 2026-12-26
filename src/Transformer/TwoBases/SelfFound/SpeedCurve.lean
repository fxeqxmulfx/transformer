module

public import Transformer.TwoBases.SelfFound.SpeedClose
public import Transformer.TwoBases.SelfFound.SpeedKeeps
public import Transformer.TwoBases.SelfFound.SpeedNear

/-!
# The second derivative of the loss of a unit against a table, with a number

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the rule `descend` of `TrainingDescent`.

* `norm_fderiv_gradient_le`: where the three functions are at most `reach` in size, the second
  derivative of the loss is at most `bend` at a reach one twentieth larger.
* `tableLoss_step_le`: there a step with a rate up to `1 / bend` lowers the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate RealInnerProductSpace NNReal
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] [DecidableEq A]

/-- One channel for each first input, which reads it. -/
def ownFeatures (datum channel : A) : ℂ := if channel = datum then 1 else 0

lemma readThrough_own (left : A → ℂ) : readThrough ownFeatures left = left := by
  funext d
  simp [readThrough, ownFeatures]

lemma dataGradient_own (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    dataGradient ownFeatures table unit = unitGradient table unit := by
  rw [dataGradient, readThrough_own]
  refine Prod.ext (funext fun i => ?_) rfl
  simp [gather, ownFeatures, apply_ite]

lemma isTriple_own : IsTriple (formOf (ownFeatures (A := A)) (B := B) (C := C)) 1 :=
  isTriple_formOf zero_le_one fun left => by rw [readThrough_own, one_mul]

lemma inner_tensorOf_own (table : A → B → C → ℂ) (first : EuclideanSpace ℂ A)
    (second : EuclideanSpace ℂ B) (third : EuclideanSpace ℂ C) :
    ⟪tensorOf table, formOf ownFeatures first second third⟫ =
      correlation table (first.ofLp, second.ofLp, third.ofLp) := by
  rw [formOf, inner_tensorOf, correlation]
  simp only [contribution_eq, readThrough_own]

/-- The table has at most `strength` times the product of the three sizes in common with a unit. -/
def TableStrength (table : A → B → C → ℂ) (strength : ℝ) : Prop :=
  ∀ unit, |correlation table unit| ≤ strength * (size unit.1 * size unit.2.1 * size unit.2.2)

lemma TableStrength.hasStrength {table : A → B → C → ℂ} {strength : ℝ}
    (strong : TableStrength table strength) :
    HasStrength (formOf ownFeatures) (tensorOf table) strength := fun first second third => by
  rw [inner_tensorOf_own]
  have h := strong (first.ofLp, second.ofLp, third.ofLp)
  rwa [← norm_toLp first.ofLp, ← norm_toLp second.ofLp, ← norm_toLp third.ofLp] at h

lemma isSlope_table (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    IsSlope (formOf ownFeatures) (tensorOf table) (vectorsOf unit)
      (vectorsOf (unitGradient table unit)) := by
  rw [← dataGradient_own]
  exact isSlope_vectorsOf ownFeatures table unit

lemma tableLoss_eq (table : A → B → C → ℂ) (weights : UnitWeights A B C) :
    tableLoss table weights =
      tripleError (formOf ownFeatures) (tensorOf table) (vectorsOf (unitOf weights)) := by
  rw [tripleError_vectorsOf, dataError_eq, readThrough_own]
  rfl

omit [DecidableEq A] in
lemma norm_sq_eq_lengthSq (weights : UnitWeights A B C) :
    ‖weights‖ ^ 2 = lengthSq (vectorsOf (unitOf weights)) := by
  rw [norm_sq_unitOf]
  simp only [lengthSq, vectorsOf, norm_toLp]

omit [DecidableEq A] [Fintype A] [Fintype B] [Fintype C] in
lemma vectorsOf_sub (first second : ProductUnit A B C) :
    vectorsOf (first - second) = vectorsOf first - vectorsOf second := rfl

omit [DecidableEq A] [Fintype A] [Fintype B] [Fintype C] in
lemma vectorsOf_smul (scale : ℝ) (unit : ProductUnit A B C) :
    vectorsOf (scale • unit) = scale • vectorsOf unit := rfl

variable {table : A → B → C → ℂ} {strength reach : ℝ}

/-- **The second derivative of the loss**, with a number. -/
lemma norm_fderiv_gradient_le (strength_nonneg : 0 ≤ strength)
    (strong : TableStrength table strength) (reach_pos : 0 < reach) {weights : UnitWeights A B C}
    (inside : Within reach (vectorsOf (unitOf weights))) :
    ‖fderiv ℝ (gradient (tableLoss table)) weights‖ ≤ bend 1 strength (21 / 20 * reach) := by
  have bend_nonneg : 0 ≤ bend 1 strength (21 / 20 * reach) := by
    unfold bend
    positivity
  set region : Set (UnitWeights A B C) :=
    {other | Within (21 / 20 * reach) (vectorsOf (unitOf other))} with region_def
  have near : region ∈ 𝓝 weights := by
    have continuous (role : Fin 3) : Continuous fun other : UnitWeights A B C =>
        lengths (vectorsOf (unitOf other)) role := by
      simp only [lengths_vectorsOf]
      exact (continuous_roleSize role).comp unitOf.continuous
    have below (role : Fin 3) : ∀ᶠ other in 𝓝 weights,
        lengths (vectorsOf (unitOf other)) role < (21 / 20 * reach) ^ 2 := by
      refine (continuous role).continuousAt.eventually (gt_mem_nhds ?_)
      have := (within_iff_lengths reach_pos.le).mp inside role
      nlinarith [pow_pos reach_pos 2]
    filter_upwards [eventually_all.mpr below] with other all
    exact (within_iff_lengths (by positivity)).mpr fun role => (all role).le
  have lipschitz : LipschitzOnWith ⟨_, bend_nonneg⟩ (gradient (tableLoss table)) region := by
    refine LipschitzOnWith.of_dist_le_mul fun first first_mem second second_mem => ?_
    rw [dist_eq_norm, dist_eq_norm]
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (mul_nonneg bend_nonneg (norm_nonneg _)))
    rw [mul_pow, norm_sq_eq_lengthSq, norm_sq_eq_lengthSq, map_sub, map_sub, vectorsOf_sub,
      vectorsOf_sub, unitOf_gradient, unitOf_gradient]
    exact lengthSq_slope_sub_le isTriple_own strength_nonneg strong.hasStrength
      (isSlope_table table _) (isSlope_table table _) first_mem second_mem
  exact norm_fderiv_le_of_lipschitzOn ℝ near lipschitz

/-- **A step with a small rate lowers the loss**, with a number. -/
lemma tableLoss_step_le (strength_nonneg : 0 ≤ strength) (strong : TableStrength table strength)
    {weights : UnitWeights A B C} (inside : Within reach (vectorsOf (unitOf weights))) {rate : ℝ}
    (rate_pos : 0 < rate) (small : rate * bend 1 strength reach ≤ 1) :
    tableLoss table (gradientStep (tableLoss table) rate weights) ≤
      tableLoss table weights - rate / 2 * ‖gradient (tableLoss table) weights‖ ^ 2 := by
  have h := tripleError_step_le (isSlope_table table (unitOf weights)) isTriple_own strength_nonneg
    strong.hasStrength inside rate_pos small
  rw [tableLoss_eq, tableLoss_eq, unitOf_gradientStep, norm_sq_eq_lengthSq, unitOf_gradient]
  exact h

end Transformer.TwoBases.SelfFound
