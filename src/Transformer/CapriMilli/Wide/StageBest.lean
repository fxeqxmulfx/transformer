module

public import Transformer.CapriMilli.Wide.StageResting

/-!
# A stage of the much wider Capri-Milli: at every resting point each write is nearly the best

Target T9b, the landscape. A critical point of the loss of a stage that is no strict saddle has
three properties, each with an error that is small with the weight decay:

* each question nearly rests by itself (`abs_costSlope_normalizedChange_le`), with the first-order
  error `decay ‖down‖ root`;
* its slope hardly points along its write (`costSlope_dotProduct_written_le`), with the second-order
  error `decay root²`;
* `decay ‖down‖²` is at most `√(constant · decay)` (`decay_mul_sq_square_le`), so both errors vanish
  with the decay.

By the condition of Karush, Kuhn and Tucker with errors (`dotProduct_sub_le_of_nearly_critical`) and
the convexity of the cross-entropy in the write (`cost_sub_le`), the write of every question has the
least cross-entropy of all writes of mean square at most `1`, up to `restingError`
(`cost_written_le`). The error is an explicit function of the weight decay that vanishes at `0`, for
matrices of any size and with no level of the loss. Its constants depend on the features, the class
rows, the scale and `eps` only, so one bound of the weight decay serves every row of the stream and
every target (`exists_decayBound`). For small weight decay it is of the order `decay ^ (1 / 2)`
(`restingError_sq`), which is what this argument gives, not a measured order.
-/

@[expose] public section

open Filter Topology
open Transformer.Landscape.Neural (crossEntropy meanSquare)
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle)

namespace Transformer.CapriMilli.Wide

/-- What a critical point of weight decay `decay` can lose against the best write. The numbers of
questions and channels, the bounds of the squared dual rows and features and the `constant` of
`restConstant` do not depend on the decay. -/
noncomputable def restingError (questions channels dualBound featureBound eps constant decay : ℝ) :
    ℝ :=
  3 * √channels * √(questions ^ 2 * dualBound * √(constant * decay) *
      (decay * eps + featureBound * √(constant * decay))) +
    2 * (questions * channels * dualBound * (decay * eps + featureBound * √(constant * decay)))

/-- **The error is `√decay` times a factor that stays bounded** as the weight decay, here written as
the square of its `root`, tends to `0`. -/
theorem restingError_sq (questions channels dualBound featureBound eps : ℝ) {constant root : ℝ}
    (constant_nonneg : 0 ≤ constant) (root_nonneg : 0 ≤ root) :
    restingError questions channels dualBound featureBound eps constant (root ^ 2) =
      root * (3 * √channels * √(questions ^ 2 * dualBound * √constant *
          (root * eps + featureBound * √constant)) +
        2 * (questions * channels * dualBound * (root * eps + featureBound * √constant))) := by
  have inner_root : √(constant * root ^ 2) = √constant * root := by
    rw [Real.sqrt_mul constant_nonneg, Real.sqrt_sq root_nonneg]
  have outer_root : √(questions ^ 2 * dualBound * (√constant * root) *
      (root ^ 2 * eps + featureBound * (√constant * root))) =
        root * √(questions ^ 2 * dualBound * √constant *
          (root * eps + featureBound * √constant)) := by
    rw [← Real.sqrt_sq root_nonneg, ← Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq root_nonneg]
    congr 1
    ring
  rw [restingError, inner_root, outer_root]
  ring

/-- The loss against the best write vanishes with the weight decay. -/
theorem tendsto_restingError (questions channels dualBound featureBound eps constant : ℝ) :
    Tendsto (restingError questions channels dualBound featureBound eps constant) (𝓝 0) (𝓝 0) := by
  have continuous : Continuous
      (restingError questions channels dualBound featureBound eps constant) := by
    unfold restingError
    fun_prop
  simpa [restingError] using continuous.tendsto 0

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]
  {features : question → unit → ℝ} {eps scale decay : ℝ} {base : question → channel → ℝ}
  {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)}

/-- **At every critical point that is no strict saddle each write is nearly the best.** -/
theorem cost_written_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (room : Fintype.card category < Fintype.card channel)
    {dual : question → unit → ℝ} (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0)
    {dualBound featureBound : ℝ} (dual_le : ∀ item, dual item ⬝ᵥ dual item ≤ dualBound)
    (feature_le : ∀ item, features item ⬝ᵥ features item ≤ featureBound)
    (rests : gradient (stageLoss eps scale decay features base rows target) down = 0)
    (regular : ¬IsStrictSaddle (stageLoss eps scale decay features base rows target) down)
    (item : question) {write : channel → ℝ} (bounded : meanSquare write ≤ 1) :
    crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
        (target item) ≤
      crossEntropy (scoresAfter scale rows (base item) write) (target item) +
        restingError (Fintype.card question) (Fintype.card channel) dualBound featureBound eps
          (restConstant (Fintype.card question) (Fintype.card channel) dualBound eps
            (slopeBound scale rows)) decay := by
  have : Nonempty question := ⟨item⟩
  have : Nonempty channel := Fintype.card_pos_iff.1 ((Nat.zero_le _).trans_lt room)
  have channels : (1 : ℝ) ≤ Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have dual_nonneg := dotProduct_self_nonneg (dual item)
  have dualBound_nonneg := dual_nonneg.trans (dual_le item)
  have featureBound_nonneg := (dotProduct_self_nonneg (features item)).trans (feature_le item)
  have energy_le := Real.le_sqrt_of_sq_le
    (decay_mul_sq_square_le (scale := scale) (base := base) (rows := rows) (target := target)
      eps_pos decay_pos dual_eq dual_le rests)
  have aligned := costSlope_dotProduct_written_le eps_pos dual_eq room rests regular item
  have small := abs_costSlope_normalizedChange_le eps_pos decay_pos dual_eq rests item
  have root_pos := rootSize_pos (product features down item) eps_pos
  have root_square := sq_rootSize (product features down item) eps_pos
  have mean_le : meanSquare (product features down item) ≤ featureBound * ‖down‖ ^ 2 := by
    rw [meanSquare_eq_dotProduct]
    refine (div_le_self (dotProduct_self_nonneg _) channels).trans
      ((product_square_le features down item).trans ?_)
    gcongr
    exact feature_le item
  set constant := restConstant (Fintype.card question) (Fintype.card channel) dualBound eps
    (slopeBound scale rows)
  have radius_le : decay * rootSize eps (product features down item) ^ 2 ≤
      decay * eps + featureBound * √(constant * decay) := by
    calc _ ≤ decay * (eps + featureBound * ‖down‖ ^ 2) := by rw [root_square]; gcongr
      _ = decay * eps + featureBound * (decay * ‖down‖ ^ 2) := by ring
      _ ≤ _ := by gcongr
  have nearly := dotProduct_sub_le_of_nearly_critical (other := write) eps_pos (by positivity)
    (by positivity) small aligned bounded
  refine sub_le_iff_le_add'.1 ((cost_sub_le scale rows (base item) (target item) _ write).trans
    (nearly.trans (add_le_add ?_ ?_)))
  · refine mul_le_mul_of_nonneg_left (Real.le_sqrt_of_sq_le ?_) (by positivity)
    calc _ = (Fintype.card question : ℝ) ^ 2 * √(dual item ⬝ᵥ dual item) ^ 2 *
          (decay * ‖down‖ ^ 2) * (decay * rootSize eps (product features down item) ^ 2) := by ring
      _ ≤ _ := by
        rw [Real.sq_sqrt dual_nonneg]
        gcongr
        exact dual_le item
  · gcongr
    exact dual_le item

/-- **One bound of the weight decay for all rows of the stream and all targets.** For independent
features and more channels than classes, below some weight decay every critical point of the loss of
a stage that is no strict saddle gives every question a write that is the best up to `tolerance`. -/
theorem exists_decayBound (independent : LinearIndependent ℝ features)
    (room : Fintype.card category < Fintype.card channel) (rows : category → channel → ℝ)
    (scale : ℝ) (eps_pos : 0 < eps) {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (base : question → channel → ℝ) (target : question → category)
        (down : EuclideanSpace ℝ (unit × channel)),
      gradient (stageLoss eps scale decay features base rows target) down = 0 →
      ¬IsStrictSaddle (stageLoss eps scale decay features base rows target) down →
      ∀ item, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
        crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
            (target item) ≤
          crossEntropy (scoresAfter scale rows (base item) write) (target item) + tolerance := by
  obtain ⟨dual, dual_eq⟩ := exists_dual independent
  have sum_bound (family : question → unit → ℝ) (item : question) :
      family item ⬝ᵥ family item ≤ ∑ other, family other ⬝ᵥ family other :=
    Finset.single_le_sum (f := fun other => family other ⬝ᵥ family other)
      (fun _ _ => dotProduct_self_nonneg _) (Finset.mem_univ item)
  obtain ⟨decayBound, bound_pos, small⟩ := Metric.eventually_nhds_iff.1
    ((tendsto_restingError (Fintype.card question) (Fintype.card channel)
      (∑ other, dual other ⬝ᵥ dual other) (∑ other, features other ⬝ᵥ features other) eps
      (restConstant (Fintype.card question) (Fintype.card channel)
        (∑ other, dual other ⬝ᵥ dual other) eps (slopeBound scale rows))).eventually_lt_const
          tolerance_pos)
  refine ⟨decayBound, bound_pos, fun decay decay_pos decay_lt base target down rests regular item
    write bounded => ?_⟩
  refine (cost_written_le eps_pos decay_pos room dual_eq (sum_bound dual) (sum_bound features) rests
    regular item bounded).trans ?_
  gcongr
  exact (small (by rwa [Real.dist_0_eq_abs, abs_of_pos decay_pos])).le

/-! The witnesses: the critical point `0` of the loss with equal class rows, for the parts of the
argument, and different class rows for the bound of the weight decay. -/

example := restingError_sq 2 3 1 1 1e-5 (constant := 1) (root := 1e-2) (by norm_num) (by norm_num)

example (item : Fin 2) := cost_written_le (by norm_num) (by norm_num) (by simp) witness_dual
  witness_dual_le witness_dual_le witness_rests witness_regular item (write := 0)
  (by simp [meanSquare])

example := exists_decayBound witness_independent (by simp) ![![1, 0, 0], ![0, 1, 0]] 1 (eps := 1e-5)
  (by norm_num) (tolerance := 1e-3) (by norm_num)

end Transformer.CapriMilli.Wide
