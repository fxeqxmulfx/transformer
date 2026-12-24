module

public import Transformer.CapriMilli.Wide.JointGuard

/-!
# A much wider Capri-Milli, all weights trained together: each weight at its own pace

A step of gradient descent in which every weight has its own learning rate: `rate` times its `pace`
(`pacedStep`). With all paces `1` it is plain gradient descent (`pacedStep_one`). With small paces
for some weights these weights train too, but more slowly.

* The run depends continuously on the paces and on the start (`continuous_iterate_pacedStep`), so
  what a run with some paces `0` has reached after a fixed number of steps, up to a strict
  inequality, is also reached with all paces positive and small.
* For a `C²` loss with a compact set below a level there is one bound of the rate for all paces
  between `0` and `1`: below it no step from this set raises the loss (`exists_rate_pacedStep_le`).
* If the weight decay bounds only some of the weights, the same holds for as long as the others stay
  below a bound (`exists_rate_paced_le_or_escapes`).

Learning rates of their own for groups of weights are common in training. The program of
`experiments/capri_milli_v3` has one rate for all weights.
-/

@[expose] public section

open Filter Topology Set Metric
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool}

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

/-- **The run is continuous in the paces and the start together**, after any number of steps. -/
theorem continuous_iterate_pacedStep (smooth : ContDiff ℝ 2 loss) (rate : ℝ) (step : ℕ) :
    Continuous fun pair : (index → ℝ) × EuclideanSpace ℝ index =>
      (pacedStep loss rate pair.1)^[step] pair.2 := by
  have slope : Continuous (gradient loss) := (contDiff_gradient smooth).continuous
  induction step with
  | zero => exact continuous_snd
  | succ step previous =>
    simp only [Function.iterate_succ_apply']
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun coordinate => ?_)
    refine ((PiLp.continuous_apply 2 (fun _ : index => ℝ) coordinate).comp previous).sub ?_
    exact (continuous_const.mul ((continuous_apply coordinate).comp continuous_fst)).mul
      ((PiLp.continuous_apply 2 (fun _ : index => ℝ) coordinate).comp (slope.comp previous))

/-- **No step below the bound of the rate raises the loss**, for all paces between `0` and `1` at
once, from a compact set below a level. -/
theorem exists_rate_pacedStep_le (smooth : ContDiff ℝ 2 loss) {level : ℝ}
    (compact : IsCompact {point | loss point ≤ level}) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ pace : index → ℝ,
      (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) → ∀ point, loss point ≤ level →
        loss (pacedStep loss rate pace point) ≤ loss point := by
  obtain ⟨cut, cut_smooth, ⟨slope, lipschitz⟩, region, region_open, covers, agrees⟩ :=
    exists_lipschitzWith_gradient_eqOn smooth compact
  obtain ⟨room, room_pos, inside⟩ := compact.exists_cthickening_subset_open region_open covers
  obtain ⟨size, size_le⟩ := compact.exists_bound_of_continuousOn
    (contDiff_gradient smooth).continuous.continuousOn
  refine ⟨min (1 / (slope + 1)) (room / (|size| + 1)), lt_min (by positivity) (by positivity),
    fun rate rate_nonneg rate_lt pace pace_mem point below => ?_⟩
  have small_slope : rate * slope ≤ 1 := by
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

/-- **The loss does not rise until an undecayed weight escapes.** The loss is not negative and
bounds a multiple of the square of every decayed weight. For every level and every `bound` there is
a bound of the rate for all paces between `0` and `1`: along the run from a start with a loss at
most `level`, at every step the loss is at most that of the start, or some undecayed weight has
passed `bound` in size by then. -/
theorem exists_rate_paced_le_or_escapes (smooth : ContDiff ℝ 2 loss)
    (nonneg : ∀ point, 0 ≤ loss point) {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (level bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ pace : index → ℝ,
      (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) → ∀ start, loss start ≤ level →
      ∀ step, (∃ past ≤ step, ∃ coordinate, ¬ decayed coordinate ∧
          bound < |(pacedStep loss rate pace)^[past] start coordinate|) ∨
        loss ((pacedStep loss rate pace)^[step] start) ≤ loss start := by
  obtain ⟨rateBound, rateBound_pos, lowers⟩ := exists_rate_pacedStep_le
    (contDiff_guarded smooth decayed bound)
    (isCompact_guarded_le smooth nonneg pull_pos pulls bound level)
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_lt pace pace_mem start below step =>
    or_iff_not_imp_left.2 fun free => ?_⟩
  push Not at free
  have same (past : ℕ) (before : past ≤ step) :=
    guarded_eventuallyEq (loss := loss) (decayed := decayed) (bound := bound)
      fun coordinate decays => free past before coordinate decays
  have reached : ∀ past ≤ step, loss ((pacedStep loss rate pace)^[past] start) ≤ loss start := by
    intro past before
    induction past with
    | zero => exact le_rfl
    | succ past previous =>
      have earlier := previous (Nat.le_of_succ_le before)
      have here := same past (Nat.le_of_succ_le before)
      have next := same (past + 1) before
      set point := (pacedStep loss rate pace)^[past] start
      have step_eq : pacedStep (guarded loss decayed bound) rate pace point =
          pacedStep loss rate pace point := by
        simp only [pacedStep, here.gradient_eq]
      have lower := lowers rate rate_nonneg rate_lt pace pace_mem point
        (here.self_of_nhds.trans_le (earlier.trans below))
      rw [step_eq, here.self_of_nhds] at lower
      rw [Function.iterate_succ_apply'] at next ⊢
      exact (next.self_of_nhds.symm.trans_le lower).trans earlier
  exact reached step le_rfl

/-! The witnesses: two weights, of which the first is decayed, and the loss `x₀²`; for the compact
set below a level the loss `‖x‖²`. -/

private theorem contDiff_first : ContDiff ℝ 2 fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2 :=
  (PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).contDiff.pow 2

example := continuous_iterate_pacedStep contDiff_first (1 / 4) 3

example := exists_rate_pacedStep_le (loss := fun point : EuclideanSpace ℝ (Fin 2) => ‖point‖ ^ 2)
  (contDiff_norm_sq ℝ) (level := 1) (by
    refine (isCompact_closedBall (0 : EuclideanSpace ℝ (Fin 2)) 1).of_isClosed_subset
      (isClosed_le (by fun_prop) continuous_const) fun point below => ?_
    rw [mem_closedBall_zero_iff]
    exact (sq_le_one_iff₀ (norm_nonneg _)).1 below)

example := exists_rate_paced_le_or_escapes (decayed := fun coordinate => coordinate = 0)
  contDiff_first (fun point => sq_nonneg _) one_pos
  (fun point coordinate decays => by simp_all) 1 1

end Transformer.CapriMilli.Wide
