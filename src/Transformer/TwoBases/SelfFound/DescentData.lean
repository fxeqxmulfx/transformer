module

public import Transformer.TwoBases.SelfFound.DescentWeights

/-!
# Gradient descent on the squared error of a unit on the data

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
units of `TrainingDefs`.

A unit reads its first input through the features of the data, and the residual gives one number for
every datum, second input and answer. `dataError` is half the squared error of the unit on all of
them, and `dataDescend` moves the three functions of the unit against the gradient of this error.

* `dataGradient` writes the gradient out: the gradient of `squaredError` for the function
  `readThrough` that the unit has on the data, with its first function gathered back into the
  channels of the features.
* `unitOf_dataGradient`: this is the gradient of `dataError` in the real and imaginary parts of all
  weights.
* `iterate_dataDescend`: a run of `dataDescend` is a run of `gradientStep` on `dataError`.

`descend` of `TrainingDescent` is the gradient step for another error, that against the table
gathered in the channels. When many data share a channel the two differ. `DescentMass` compares
them for features that are orthogonal and of one size.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

/-- The first factor of a unit on the data: its function of the first input, read through the
features. -/
def readThrough (features : D → A → ℂ) (left : A → ℂ) (datum : D) : ℂ :=
  ∑ i, left i * features datum i

/-- Numbers on the data, gathered in the channels of the first input. -/
def gather (features : D → A → ℂ) (values : D → ℂ) (channel : A) : ℂ :=
  ∑ datum, conj (features datum channel) * values datum

/-- **Half the squared error of one unit on the data**: over all data, second inputs and answers,
the squared distance between the residual and what the unit adds to the scores. -/
noncomputable def dataError (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : ℝ :=
  1 / 2 * ∑ d, ∑ b, ∑ c, ‖residual d b c - contribution features unit d b c‖ ^ 2

/-- The gradient of `dataError` in the three functions of the unit (`unitOf_dataGradient`). -/
noncomputable def dataGradient (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : ProductUnit A B C :=
  let onData := unitGradient residual (readThrough features unit.1, unit.2)
  (gather features onData.1, onData.2)

/-- **One step of gradient descent on the squared error on the data**, in all three functions of the
unit at once. -/
noncomputable def dataDescend (rate : ℝ) (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : ProductUnit A B C :=
  unit - rate • dataGradient features residual unit

omit [Fintype B] [Fintype C] [Fintype D] in
/-- The unit on the data is a unit whose first input is the datum itself. -/
lemma contribution_eq (features : D → A → ℂ) (unit : ProductUnit A B C) (datum : D) (second : B)
    (answer : C) : contribution features unit datum second answer =
      readThrough features unit.1 datum * unit.2.1 second * unit.2.2 answer := rfl

/-- The error on the data is the error of the unit on the data against the residual itself. -/
lemma dataError_eq (features : D → A → ℂ) (residual : D → B → C → ℂ) (unit : ProductUnit A B C) :
    dataError features residual unit =
      squaredError residual (readThrough features unit.1, unit.2) := by
  simp only [dataError, squaredError, contribution_eq, norm_sub_rev]

/-- The weights of a unit, turned into those of the unit on the data. -/
noncomputable def onData (features : D → A → ℂ) : UnitWeights A B C →L[ℝ] UnitWeights D B C :=
  (unitOf (A := D) (B := B) (C := C)).symm.toContinuousLinearMap ∘L
    LinearMap.toContinuousLinearMap
      { toFun := fun weights : UnitWeights A B C =>
          (readThrough features (unitOf weights).1, (unitOf weights).2)
        map_add' := fun first second => by
          refine Prod.ext (funext fun d => ?_) (by simp)
          simp [readThrough, add_mul, sum_add_distrib]
        map_smul' := fun scale weights => by
          refine Prod.ext (funext fun d => ?_) (by simp)
          simp [readThrough, mul_sum, mul_assoc] }

lemma unitOf_onData (features : D → A → ℂ) (weights : UnitWeights A B C) :
    unitOf (onData features weights) =
      (readThrough features (unitOf weights).1, (unitOf weights).2) :=
  (unitOf (A := D) (B := B) (C := C)).apply_symm_apply _

/-- Gathering is the adjoint of reading through the features. -/
lemma sum_conj_mul_readThrough (features : D → A → ℂ) (values : D → ℂ) (left : A → ℂ) :
    ∑ d, conj (values d) * readThrough features left d =
      ∑ i, conj (gather features values i) * left i := by
  simp only [readThrough, gather, mul_sum, map_sum, map_mul, Complex.conj_conj, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun d _ => by ring

/-- **The gradient of the squared error on the data**, function by function. -/
theorem unitOf_dataGradient (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (weights : UnitWeights A B C) :
    unitOf (gradient (fun other => dataError features residual (unitOf other)) weights) =
      dataGradient features residual (unitOf weights) := by
  have loss : (fun other : UnitWeights A B C => dataError features residual (unitOf other)) =
      tableLoss residual ∘ onData features := by
    funext other
    rw [Function.comp_apply, tableLoss, unitOf_onData, dataError_eq]
  have smooth : DifferentiableAt ℝ (tableLoss residual) (onData features weights) :=
    ((analyticOnNhd_tableLoss residual).contDiff (n := 1)).differentiable one_ne_zero _
  have value := unitOf_gradient residual (onData features weights)
  rw [unitOf_onData] at value
  rw [loss, ← (unitOf (A := A) (B := B) (C := C)).apply_symm_apply
    (dataGradient features residual (unitOf weights))]
  refine congrArg _ (HasGradientAt.gradient ?_)
  rw [hasGradientAt_iff_hasFDerivAt]
  refine (smooth.hasGradientAt.hasFDerivAt.comp weights
    (onData features).hasFDerivAt).congr_fderiv (ContinuousLinearMap.ext fun direction => ?_)
  rw [ContinuousLinearMap.comp_apply, toDual_apply_apply, toDual_apply_apply, inner_unitOf,
    inner_unitOf, value, unitOf_onData, ContinuousLinearEquiv.apply_symm_apply,
    sum_conj_mul_readThrough]
  rfl

/-- A step of `dataDescend` is a step of gradient descent. -/
lemma unitOf_gradientStep_data (features : D → A → ℂ) (residual : D → B → C → ℂ) (rate : ℝ)
    (weights : UnitWeights A B C) :
    unitOf (gradientStep (fun other => dataError features residual (unitOf other)) rate weights) =
      dataDescend rate features residual (unitOf weights) := by
  rw [gradientStep, map_sub, map_smul, unitOf_dataGradient, dataDescend]

/-- **A run of `dataDescend` is a run of gradient descent on the squared error on the data.** -/
theorem iterate_dataDescend (features : D → A → ℂ) (residual : D → B → C → ℂ) (rate : ℝ)
    (round : ℕ) (weights : UnitWeights A B C) :
    unitOf ((gradientStep (fun other => dataError features residual (unitOf other)) rate)^[round]
      weights) = (dataDescend rate features residual)^[round] (unitOf weights) :=
  Function.Semiconj.iterate_right (f := unitOf)
    (unitOf_gradientStep_data features residual rate) round weights

/-- A step on the data is continuous in the features, the residual and the unit together. -/
lemma continuous_dataDescend (rate : ℝ) :
    Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      dataDescend rate input.1 input.2.1 input.2.2 := by
  unfold dataDescend dataGradient unitGradient gather readThrough pullLeft pullRight pullAnswer size
  fun_prop

/-- **A run of a fixed length is continuous in the features and the residual.** -/
lemma continuous_iterate_dataDescend (rate : ℝ) (start : ProductUnit A B C) (round : ℕ) :
    Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) =>
      (dataDescend rate input.1 input.2)^[round] start := by
  induction round with
  | zero => exact continuous_const
  | succ round ih =>
    simp only [Function.iterate_succ_apply']
    exact (continuous_dataDescend rate).comp
      (continuous_fst.prodMk (continuous_snd.prodMk ih))

end Transformer.TwoBases.SelfFound
