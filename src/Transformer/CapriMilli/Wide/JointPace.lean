module

public import Transformer.CapriMilli.Wide.JointGuard
public import Mathlib.Analysis.Calculus.LineDeriv.Basic

/-!
# A much wider Capri-Milli, all weights trained together: each weight at its own pace

A step of gradient descent in which every weight has its own learning rate: `rate` times its `pace`
(`pacedStep`). With all paces `1` it is plain gradient descent (`pacedStep_one`). With small paces
for some weights these weights train too, but more slowly.

For a `C²` loss with a compact set below a level there is one bound of the rate for all paces
between `0` and `1`: below it no step from this set raises the loss (`exists_rate_pacedStep_le`).
Runs of many steps are in `JointPaceSchedule.lean`.

Learning rates of their own for groups of weights are common in training. The program of
`experiments/capri_milli_v3` has one rate for all weights.
-/

@[expose] public section

open Filter Topology Set Metric
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}

/-- A step of gradient descent in which each weight moves at `rate` times its `pace`. -/
noncomputable def pacedStep (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) (pace : index → ℝ)
    (point : EuclideanSpace ℝ index) : EuclideanSpace ℝ index :=
  WithLp.toLp 2 fun coordinate =>
    point coordinate - rate * pace coordinate * gradient loss point coordinate

/-- With all paces `1` the step is plain gradient descent. -/
theorem pacedStep_one (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) :
    pacedStep loss rate 1 = gradientStep loss rate := by
  funext point
  ext coordinate
  simp [pacedStep, gradientStep]

/-- A number of the gradient is the slope along its coordinate. -/
theorem hasLineDerivAt_gradient_apply [DecidableEq index] {point : EuclideanSpace ℝ index}
    (differentiable : DifferentiableAt ℝ loss point) (coordinate : index) :
    HasLineDerivAt ℝ loss (gradient loss point coordinate) point
      (EuclideanSpace.single coordinate 1) := by
  have derivative := (hasGradientAt_iff_hasFDerivAt.1 differentiable.hasGradientAt).hasLineDerivAt
    (EuclideanSpace.single coordinate 1)
  rw [InnerProductSpace.toDual_apply_apply, EuclideanSpace.inner_single_right] at derivative
  simpa only [conj_trivial, one_mul] using derivative

/-- **Every step below the bound of the rate lowers the loss** by half the rate times the squares of
the slope, each times the pace of its weight: for all paces between `0` and `1` at once, from a
compact set below a level. -/
theorem exists_rate_pacedStep_add_le (smooth : ContDiff ℝ 2 loss) {level : ℝ}
    (compact : IsCompact {point | loss point ≤ level}) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ pace : index → ℝ,
      (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) → ∀ point, loss point ≤ level →
        loss (pacedStep loss rate pace point) +
          rate / 2 * ∑ coordinate, pace coordinate * gradient loss point coordinate ^ 2 ≤
            loss point := by
  obtain ⟨cut, cut_smooth, ⟨slope, lipschitz⟩, region, region_open, covers, agrees⟩ :=
    exists_lipschitzWith_gradient_eqOn smooth compact
  obtain ⟨room, room_pos, inside⟩ := compact.exists_cthickening_subset_open region_open covers
  obtain ⟨size, size_le⟩ := compact.exists_bound_of_continuousOn
    (contDiff_gradient smooth).continuous.continuousOn
  refine ⟨min (1 / (2 * (slope + 1))) (room / (|size| + 1)), lt_min (by positivity) (by positivity),
    fun rate rate_nonneg rate_lt pace pace_mem point below => ?_⟩
  have small_slope : rate * slope ≤ 1 / 2 := by
    have := rate_lt.trans_le (min_le_left _ _)
    rw [lt_div_iff₀ (by positivity)] at this
    nlinarith
  have small_room : rate * |size| ≤ room := by
    have := rate_lt.trans_le (min_le_right _ _)
    rw [lt_div_iff₀ (by positivity)] at this
    nlinarith
  set next := pacedStep loss rate pace point with next_eq
  have move (coordinate : index) : (next - point) coordinate =
      -(rate * pace coordinate * gradient loss point coordinate) := by
    simp [next_eq, pacedStep]
  have slower (coordinate : index) : pace coordinate ^ 2 ≤ pace coordinate := by
    nlinarith [pace_mem coordinate]
  have length : ‖next - point‖ ^ 2 ≤
      rate ^ 2 * ∑ coordinate, pace coordinate * gradient loss point coordinate ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq, Finset.mul_sum]
    refine Finset.sum_le_sum fun coordinate _ => ?_
    rw [move, neg_sq, mul_pow, mul_pow, mul_assoc]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right (slower coordinate) (sq_nonneg _)) (sq_nonneg _)
  have total : ∑ coordinate, pace coordinate * gradient loss point coordinate ^ 2 ≤
      ‖gradient loss point‖ ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    exact Finset.sum_le_sum fun coordinate _ =>
      mul_le_of_le_one_left (sq_nonneg _) (pace_mem coordinate).2
  have near : ‖next - point‖ ≤ room := by
    refine (le_of_sq_le_sq ?_ (by positivity)).trans small_room
    calc ‖next - point‖ ^ 2 ≤ rate ^ 2 * ‖gradient loss point‖ ^ 2 :=
          length.trans (mul_le_mul_of_nonneg_left total (sq_nonneg _))
      _ ≤ rate ^ 2 * |size| ^ 2 := by
          gcongr
          exact (size_le point below).trans (le_abs_self _)
      _ = (rate * |size|) ^ 2 := by ring
  have next_mem : next ∈ region := inside (mem_cthickening_of_dist_le next point room _ below
    (by rwa [dist_eq_norm]))
  have same_slope : gradient cut point = gradient loss point :=
    (eventuallyEq_of_mem (region_open.mem_nhds (covers below)) agrees).gradient_eq
  have descent := le_add_inner_add_mul_norm_sq (cut_smooth.differentiable two_ne_zero) lipschitz
    point next
  have pairing : inner ℝ (gradient loss point) (next - point) =
      -(rate * ∑ coordinate, pace coordinate * gradient loss point coordinate ^ 2) := by
    rw [PiLp.inner_apply, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun coordinate _ => ?_
    rw [move]
    simp only [RCLike.inner_apply, conj_trivial]
    ring
  rw [agrees next_mem, agrees (covers below), same_slope, pairing] at descent
  have sum_nonneg : 0 ≤ ∑ coordinate, pace coordinate * gradient loss point coordinate ^ 2 :=
    Finset.sum_nonneg fun coordinate _ => mul_nonneg (pace_mem coordinate).1 (sq_nonneg _)
  have curved := mul_le_mul_of_nonneg_left length slope.coe_nonneg
  have spare := mul_nonneg (mul_nonneg rate_nonneg (sub_nonneg.2 small_slope)) sum_nonneg
  linarith

/-- **No step below the bound of the rate raises the loss**, for all paces between `0` and `1` at
once, from a compact set below a level. -/
theorem exists_rate_pacedStep_le (smooth : ContDiff ℝ 2 loss) {level : ℝ}
    (compact : IsCompact {point | loss point ≤ level}) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ pace : index → ℝ,
      (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) → ∀ point, loss point ≤ level →
        loss (pacedStep loss rate pace point) ≤ loss point := by
  obtain ⟨rateBound, rateBound_pos, lowers⟩ := exists_rate_pacedStep_add_le smooth compact
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_lt pace pace_mem point below =>
    le_trans (le_add_of_nonneg_right (mul_nonneg (by positivity) (Finset.sum_nonneg
      fun coordinate _ => mul_nonneg (pace_mem coordinate).1 (sq_nonneg _))))
        (lowers rate rate_nonneg rate_lt pace pace_mem point below)⟩

/-! The witness: two weights and the loss `‖x‖²`. -/

private theorem compact_square :
    IsCompact {point : EuclideanSpace ℝ (Fin 2) | ‖point‖ ^ 2 ≤ 1} := by
  refine (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin 2)) 1).of_isClosed_subset
    (isClosed_le (by fun_prop) continuous_const) fun point below => ?_
  rw [mem_closedBall_zero_iff]
  exact (sq_le_one_iff₀ (norm_nonneg _)).1 below

example := exists_rate_pacedStep_add_le (contDiff_norm_sq ℝ) compact_square

example := exists_rate_pacedStep_le (contDiff_norm_sq ℝ) compact_square

end Transformer.CapriMilli.Wide
