module

public import Transformer.CapriMilli.Wide.StageCost

/-!
# A stage of the much wider Capri-Milli: the loss and its gradient

Target T9b, the part that holds for any features. The loss of a stage is a real-analytic function
of the matrix `down` (`analyticOnNhd_stageLoss`), as `eps > 0` keeps the divisor of RMSNorm away
from `0`. The cross-entropy is not negative, so with a weight decay the loss is at least
`decay / 2 ‖down‖²` and its sublevel sets are compact (`isCompact_stageLoss_le`). The convergence of
the training is in `StageRate`.

The gradient pairs with a change of the matrix through the products of the features with the change
(`inner_gradient_stageLoss`): each question contributes the pairing of its `costSlope` with the
change of its normalized write.
-/

@[expose] public section

open Set
open Transformer.Landscape.Neural (analyticAt_dense analyticAt_meanCrossEntropy analyticAt_parameter
  analyticAt_rmsNorm crossEntropy dense meanCrossEntropy meanCrossEntropy_nonneg rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- The product of the features of a question with the matrix, before RMSNorm. -/
noncomputable def product (features : question → unit → ℝ)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) : channel → ℝ :=
  dense (fun input output => down (input, output)) (features item)

variable (features : question → unit → ℝ) (down change : EuclideanSpace ℝ (unit × channel))

omit [Fintype question] [Fintype channel] in
theorem product_add_smul (time : ℝ) (item : question) :
    product features (down + time • change) item =
      product features down item + time • product features change item := by
  funext index
  simp only [product, dense, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, Pi.add_apply,
    Pi.smul_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun input _ => by ring

variable {eps : ℝ} (scale decay : ℝ) (base : question → channel → ℝ)
  (rows : category → channel → ℝ) (target : question → category)

omit [Fintype question] [Fintype category] in
/-- The scores of a question after the write of the stage are analytic in the matrix. -/
theorem analyticAt_scoresAfter_written (eps_pos : 0 < eps) (item : question) (answer : category) :
    AnalyticAt ℝ (fun other => scoresAfter scale rows (base item) (written eps features other item)
      answer) down := by
  have writes (index : channel) :
      AnalyticAt ℝ (fun other => written eps features other item index) down :=
    analyticAt_rmsNorm eps_pos (analyticAt_dense (v := fun _ => features item)
      (fun input output => analyticAt_parameter (input, output) down)
        fun _ => analyticAt_const) index
  exact Finset.analyticAt_fun_sum _ fun index _ => (analyticAt_const.fun_add
    (analyticAt_const.fun_mul (writes index))).fun_mul analyticAt_const

/-- **The loss of a stage is analytic** at every matrix. -/
theorem analyticOnNhd_stageLoss (eps_pos : 0 < eps) :
    AnalyticOnNhd ℝ (stageLoss eps scale decay features base rows target :
      EuclideanSpace ℝ (unit × channel) → ℝ) univ := fun down _ =>
  (analyticAt_meanCrossEntropy _ (fun item _ => analyticAt_scoresAfter_written features down scale
    base rows eps_pos item) target).fun_add
      (analyticAt_const.fun_mul (contDiff_norm_sq ℝ).contDiffAt.analyticAt)

/-- The weight decay bounds the matrix by the loss. -/
theorem decay_mul_le_stageLoss :
    decay / 2 * ‖down‖ ^ 2 ≤ stageLoss eps scale decay features base rows target down :=
  le_add_of_nonneg_left (meanCrossEntropy_nonneg _ _ _)

/-- **The sublevel sets of the loss are compact** for every positive weight decay. -/
theorem isCompact_stageLoss_le (eps_pos : 0 < eps) {decay : ℝ} (decay_pos : 0 < decay) (level : ℝ) :
    IsCompact {down : EuclideanSpace ℝ (unit × channel) |
      stageLoss eps scale decay features base rows target down ≤ level} := by
  refine (isCompact_closedBall (0 : EuclideanSpace ℝ (unit × channel))
    √(2 * level / decay)).of_isClosed_subset (isClosed_le
      (continuousOn_univ.1 (analyticOnNhd_stageLoss features scale decay base rows target
        eps_pos).continuousOn) continuous_const) fun down below => ?_
  rw [mem_closedBall_zero_iff]
  refine Real.le_sqrt_of_sq_le ((le_div_iff₀ decay_pos).2 ?_)
  have :=
    (decay_mul_le_stageLoss (eps := eps) features down scale decay base rows target).trans below
  linarith

/-- **The gradient of the loss of a stage**: its pairing with any change of the matrix. -/
theorem inner_gradient_stageLoss (eps_pos : 0 < eps) :
    inner ℝ (gradient (stageLoss eps scale decay features base rows target) down) change =
      (∑ item, costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
        normalizedChange eps (product features down item) (product features change item)) /
          Fintype.card question + decay * inner ℝ down change := by
  have line : HasDerivAt (fun time : ℝ => down + time • change) change 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const change).const_add down
  have differentiable := (analyticOnNhd_stageLoss features scale decay base rows target eps_pos
    down (mem_univ down)).differentiableAt.hasGradientAt
  have start : down + (0 : ℝ) • change = down := by rw [zero_smul, add_zero]
  have through := (hasGradientAt_iff_hasFDerivAt.1 (start.symm ▸ differentiable)).comp_hasDerivAt
    (0 : ℝ) line
  rw [InnerProductSpace.toDual_apply_apply, start] at through
  refine through.unique ?_
  have costs (item : question) := hasDerivAt_cost scale rows (base item) (target item)
    (path := fun time => written eps features (down + time • change) item) (time := 0)
    (velocity := normalizedChange eps (product features down item) (product features change item))
    fun index => by
      have moves := hasDerivAt_rmsNorm (product features down item) (product features change item)
        eps_pos index
      simp only [← product_add_smul] at moves
      exact moves
  have squares : HasDerivAt (fun time : ℝ => ‖down + time • change‖ ^ 2)
      (2 * inner ℝ down change) 0 := by
    simpa [start] using line.norm_sq
  refine ((HasDerivAt.fun_sum fun item (_ : item ∈ Finset.univ) => costs item).div_const _).fun_add
    (squares.const_mul (decay / 2)) |>.congr_deriv ?_
  simp only [start, Finset.card_univ]
  ring

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)`, three channels, two
classes with the rows `(1, 0, 0)` and `(0, 1, 0)`, the `eps` of the recorded program and its weight
decay. -/

section

variable (down change : EuclideanSpace ℝ (Fin 2 × Fin 3)) (level : ℝ)

example (item answer : Fin 2) := analyticAt_scoresAfter_written ![![1, 0], ![0, 1]] down 1
  (0 : Fin 2 → Fin 3 → ℝ) ![![1, 0, 0], ![0, 1, 0]] (eps := 1e-5) (by norm_num) item answer

example := analyticOnNhd_stageLoss (unit := Fin 2) ![![1, 0], ![0, 1]] 1 0.01 0
  ![![1, 0, 0], ![0, 1, 0]] (id : Fin 2 → Fin 2) (eps := 1e-5) (by norm_num) down

example := isCompact_stageLoss_le (unit := Fin 2) ![![1, 0], ![0, 1]] 1 0 ![![1, 0, 0], ![0, 1, 0]]
  (id : Fin 2 → Fin 2) (eps := 1e-5) (by norm_num) (decay := 0.01) (by norm_num) level

example := inner_gradient_stageLoss ![![1, 0], ![0, 1]] down change 1 0.01 0
  ![![1, 0, 0], ![0, 1, 0]] (id : Fin 2 → Fin 2) (eps := 1e-5) (by norm_num)

end

end Transformer.CapriMilli.Wide
